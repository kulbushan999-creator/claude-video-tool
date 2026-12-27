#!/usr/bin/env python3
"""
Claude Movie Engine — high-quality 2D / 2.5D / 3D animated movies from JSON.

No pip packages. Python 3.9+ stdlib + FFmpeg/ffprobe on PATH only.

Why chunked?  A long movie is split into small chunks (default 15s).
Each chunk is one small job: render it, it is cached with a fingerprint,
and it is NEVER rendered again unless its inputs change.  If a session
hits a daily/usage limit, a crash, or laptop sleep, you stop — tomorrow
you run `next` again and it continues from the first unfinished chunk.
This does not bypass any service limit; it makes sure limited sessions
are never wasted redoing finished work.

Workflow:
    python movie.py example                 # write a demo project + assets
    python movie.py plan    movie.json      # split into chunks, write jobs
    python movie.py next    movie.json      # render ONLY next chunk (1 task)
    python movie.py render  movie.json --budget-minutes 20
    python movie.py status  movie.json
    python movie.py assemble movie.json      # join chunks + mix audio
    python movie.py verify  movie.json      # ffprobe the final MP4

Scene types:
  "2d"  Layered 2D/2.5D: background + PNG sprite layers (alpha), each with
        keyframed x/y/scale/rotation, depth parallax against an animated
        camera (pan/zoom/shake), colour grade, grain, vignette, letterbox,
        burned subtitles, fade transitions. Rendered by FFmpeg filtergraph.
  "3d"  Real software 3D (pure Python rasteriser, no GPU): box / pyramid /
        prism / cylinder / cone / sphere / plane meshes, perspective
        camera with keyframed dolly/orbit, flat-shaded lighting + fog,
        keyframed object position/rotation/scale, spin and bob (walk
        bounce). Frames pipe straight into FFmpeg.

Quality presets: draft 720p CRF23 | high 1080p CRF16 slow |
cinema 1080p CRF14 slower | 4k 3840x2160 CRF16 slow.
Explicit width/height/fps/crf/preset in movie.json override the preset.
"""
import argparse, hashlib, json, math, os, shutil, struct, subprocess
import sys, time, zlib
from pathlib import Path

ENGINE_VERSION = "1.1.0"
QUALITY = {
    "draft":  dict(width=1280, height=720,  fps=24, crf=23, preset="veryfast"),
    "high":   dict(width=1920, height=1080, fps=24, crf=16, preset="medium"),
    "cinema": dict(width=1920, height=1080, fps=24, crf=14, preset="slow"),
    "4k":     dict(width=3840, height=2160, fps=24, crf=16, preset="slow"),
}
GRADES = {  # eq + curves presets, applied to every scene
    "none": "",
    "cinematic": "eq=contrast=1.08:saturation=1.12:brightness=0.01,"
                 "curves=r='0/0 0.5/0.52 1/0.98':b='0/0.03 0.5/0.5 1/1'",
    "warm": "eq=contrast=1.05:saturation=1.18,colorbalance=rs=0.08:bs=-0.08",
    "cool": "eq=contrast=1.06:saturation=1.05,colorbalance=rs=-0.06:bs=0.10",
    "vivid": "eq=contrast=1.10:saturation=1.35:brightness=0.02",
    "mono": "hue=s=0,eq=contrast=1.12",
}

def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr); sys.exit(1)

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()

def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format",
                        "-show_streams", "-of", "json", str(path)],
                       capture_output=True, text=True)
    if r.returncode: return None
    return json.loads(r.stdout)

def probe_duration(path):
    info = probe(path)
    try: return float(info["format"]["duration"])
    except Exception: return None

def run(cmd, what, stdin_data=None):
    r = subprocess.run(cmd, input=stdin_data, capture_output=True)
    if r.returncode:
        tail = r.stderr.decode("utf-8", "replace")[-3000:]
        fail(f"{what} failed:\n{tail}")
    return r

def atomic(partial, final):
    os.replace(partial, final)

def even(n): return max(2, int(round(n / 2)) * 2)

# ---------------------------------------------------------------- easing --
def ease(u, kind):
    u = min(1.0, max(0.0, u))
    if kind == "linear": return u
    if kind == "in": return u * u
    if kind == "out": return 1 - (1 - u) ** 2
    if kind == "inout": return u * u * (3 - 2 * u)
    return u

def interp_keys(keys, t, prop, default):
    """Python-side keyframe interpolation (3D + planning)."""
    pts = [(float(k.get("t", 0)), float(k[prop])) for k in keys if prop in k]
    if not pts: return default
    pts.sort()
    if t <= pts[0][0]: return pts[0][1]
    if t >= pts[-1][0]: return pts[-1][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            kind = next((k.get("ease", "inout") for k in keys
                         if float(k.get("t", 0)) == t1), "inout")
            u = 0 if t1 == t0 else (t - t0) / (t1 - t0)
            return v0 + (v1 - v0) * ease(u, kind)
    return pts[-1][1]

def expr_keys(keys, prop, default, tvar="T"):
    """FFmpeg expression for a keyframed property. tvar = scene time expr.
    Easing is smoothstep (inout) unless a key says linear/in/out."""
    pts = sorted((float(k.get("t", 0)), float(k[prop]),
                  k.get("ease", "inout")) for k in keys if prop in k)
    if not pts: return f"({default})"
    if len(pts) == 1: return f"({pts[0][1]})"
    expr = f"({pts[-1][1]})"
    for (t0, v0, _), (t1, v1, kind) in reversed(list(zip(pts, pts[1:]))):
        if t1 <= t0: continue
        u = f"(({tvar}-{t0})/{t1-t0})"
        if kind == "linear": s = u
        elif kind == "in": s = f"({u}*{u})"
        elif kind == "out": s = f"(1-(1-{u})*(1-{u}))"
        else: s = f"({u}*{u}*(3-2*{u}))"
        expr = f"if(lt({tvar},{t1}),({v0}+({v1}-{v0})*{s}),{expr})"
    return f"if(lt({tvar},{pts[0][0]}),({pts[0][1]}),{expr})"

def esc_path(p):
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")

def find_font():
    for c in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
              "C:/Windows/Fonts/arialbd.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]:
        if os.path.exists(c): return c
    return None

# ------------------------------------------------------------- project ----
class Project:
    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.exists(): fail(f"project not found: {path}")
        self.base = self.path.parent
        self.cfg = json.loads(self.path.read_text(encoding="utf-8"))
        q = QUALITY.get(self.cfg.get("quality", "high"))
        if q is None: fail(f"unknown quality {self.cfg.get('quality')!r} "
                           f"(use {', '.join(QUALITY)})")
        self.width = even(self.cfg.get("width", q["width"]))
        self.height = even(self.cfg.get("height", q["height"]))
        self.fps = int(self.cfg.get("fps", q["fps"]))
        self.crf = int(self.cfg.get("crf", q["crf"]))
        self.preset = self.cfg.get("preset", q["preset"])
        self.chunk_seconds = float(self.cfg.get("chunk_seconds", 15))
        self.output = self.base / self.cfg.get("output", "movie.mp4")
        self.work = Path(str(self.output) + ".movie-work")
        self.scenes = self.cfg.get("scenes") or fail("movie.json has no scenes")
        for i, s in enumerate(self.scenes):
            s.setdefault("name", f"scene{i+1}")
            s.setdefault("type", "2d")
            if float(s.get("duration", 0)) <= 0:
                fail(f"scene {s['name']}: duration must be > 0")
        self.total = sum(float(s["duration"]) for s in self.scenes)

    def resolve(self, rel):
        p = (self.base / rel).resolve()
        if not p.exists(): fail(f"asset not found: {rel} (looked in {self.base})")
        return p

    def scene_assets(self, scene):
        out = []
        if scene.get("background"): out.append(scene["background"])
        for lay in scene.get("layers", []):
            if lay.get("image"): out.append(lay["image"])
        return out

    def chunks(self):
        """Split scenes into <=chunk_seconds jobs. Chunk = one small task."""
        jobs, start = [], 0.0
        for si, scene in enumerate(self.scenes):
            dur, done = float(scene["duration"]), 0.0
            while done < dur - 1e-9:
                take = min(self.chunk_seconds, dur - done)
                jobs.append(dict(index=len(jobs), scene_index=si,
                                 scene=scene["name"], scene_type=scene["type"],
                                 scene_start=round(start, 3),
                                 offset=round(done, 3), duration=round(take, 3),
                                 start=round(start + done, 3)))
                done += take
            start += dur
        return jobs

    def fingerprint(self, job):
        scene = self.scenes[job["scene_index"]]
        assets = {a: sha256_file(self.resolve(a))
                  for a in self.scene_assets(scene)}
        payload = dict(engine=ENGINE_VERSION, job=job, scene=scene,
                       assets=assets, width=self.width, height=self.height,
                       fps=self.fps, crf=self.crf, preset=self.preset,
                       grade=self.cfg.get("grade", "cinematic"),
                       grain=self.cfg.get("grain", 0),
                       letterbox=self.cfg.get("letterbox", False),
                       transition=self.cfg.get("transition", "fade"))
        return sha256_bytes(json.dumps(payload, sort_keys=True).encode())

    # state ---------------------------------------------------------------
    @property
    def state_path(self): return self.work / "state.json"
    def load_state(self):
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"chunks": {}}
    def save_state(self, state):
        self.work.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, self.state_path)
    def chunk_path(self, job):
        return self.work / "chunks" / f"chunk_{job['index']:03d}.mp4"
    def chunk_done(self, job, state):
        rec = state["chunks"].get(str(job["index"]))
        p = self.chunk_path(job)
        if not rec or not p.exists(): return False
        if rec.get("fingerprint") != self.fingerprint(job): return False
        d = probe_duration(p)
        return d is not None and abs(d - job["duration"]) < 0.6

# ---------------------------------------------------------- 2D / 2.5D -----
def render_2d_chunk(proj, job, out_partial):
    scene = proj.scenes[job["scene_index"]]
    W, H, fps = proj.width, proj.height, proj.fps
    dur, off = job["duration"], job["offset"]
    scene_dur = float(scene["duration"])
    CW, CH = even(W * 1.25), even(H * 1.25)   # overscan canvas for camera
    T = f"(t+{off})"                          # scene-time in expressions
    cam = scene.get("camera", [])
    cam_x = expr_keys(cam, "x", 0, T)
    cam_y = expr_keys(cam, "y", 0, T)
    if cam and all(abs(float(k.get("x", 0))) <= 2 for k in cam):
        cam_x = f"({cam_x})*{W}"
    if cam and all(abs(float(k.get("y", 0))) <= 2 for k in cam):
        cam_y = f"({cam_y})*{H}"
    cam_z = expr_keys(cam, "zoom", 1, T)
    shake = float(scene.get("shake", 0))
    if shake:
        cam_x = f"({cam_x}+{shake}*sin(37*{T})*sin(23*{T}))"
        cam_y = f"({cam_y}+{shake}*cos(41*{T})*sin(29*{T}))"

    inputs, filters = [], []
    def add_input(path):
        inputs.extend(["-loop", "1", "-t", str(dur), "-i", str(path)])
        return len([i for i in inputs if i == "-i"]) - 1

    if scene.get("background"):
        bi = add_input(proj.resolve(scene["background"]))
        filters.append(f"[{bi}:v]scale={CW}:{CH}:force_original_aspect_ratio=increase,"
                       f"crop={CW}:{CH},setsar=1,fps={fps}[base]")
    else:
        col = scene.get("background_color", "0x101828")
        inputs += ["-f", "lavfi", "-t", str(dur),
                   "-i", f"color=c={col}:s={CW}x{CH}:r={fps}"]
        filters.append("[0:v]setsar=1[base]")
    cur = "base"

    layers = sorted(scene.get("layers", []),
                    key=lambda l: float(l.get("depth", 0.5)))
    for n, lay in enumerate(layers):
        if not lay.get("image"): continue
        li = add_input(proj.resolve(lay["image"]))
        keys = lay.get("keyframes", [])
        depth = float(lay.get("depth", 0.5))     # 0 far .. 1 near
        tw = lay.get("width", 0.4)
        tw_px = tw * W if float(tw) <= 2 else float(tw)
        s_expr = expr_keys(keys, "scale", lay.get("scale", 1), T)
        # eval=frame only when scale is actually keyframed (much faster)
        ev = ":eval=frame" if any("scale" in k for k in keys) else ""
        chain = [f"[{li}:v]format=rgba",
                 f"scale=w='trunc({tw_px}*({s_expr})/2)*2'"
                 f":h='trunc(ih/iw*{tw_px}*({s_expr})/2)*2'{ev}"]
        rot_keys = [k for k in keys if "rotation" in k]
        if rot_keys or float(lay.get("rotation", 0)):
            r_expr = expr_keys(keys, "rotation", lay.get("rotation", 0), T)
            chain.append(f"rotate=angle='({r_expr})*PI/180'"
                         f":ow='rotw(iw)':oh='roth(ih)':c=none")
        if float(lay.get("opacity", 1)) < 1:
            chain.append(f"colorchannelmixer=aa={float(lay['opacity'])}")
        fi, fo = float(lay.get("fade_in", 0)), float(lay.get("fade_out", 0))
        if fi: chain.append(f"fade=t=in:st={max(0,lay.get('start',0)-off)}:d={fi}:alpha=1")
        if fo: chain.append(f"fade=t=out:st={max(0,scene_dur-fo-off)}:d={fo}:alpha=1")
        chain.append(f"fps={fps}[lay{n}]")
        filters.append(",".join(chain))
        x_expr = expr_keys(keys, "x", lay.get("x", 0), T)
        y_expr = expr_keys(keys, "y", lay.get("y", 0), T)
        # |value| <= 2 = fraction of frame from centre (scales to any
        # resolution); larger values are raw pixels at output size.
        if all(abs(float(k.get("x", lay.get("x", 0)))) <= 2 for k in keys or [{}]):
            x_expr = f"({x_expr})*{W}"
        if all(abs(float(k.get("y", lay.get("y", 0)))) <= 2 for k in keys or [{}]):
            y_expr = f"({y_expr})*{H}"
        # x/y are centre-based in output coords; convert to canvas top-left,
        # then apply parallax: near layers move more against the camera.
        ox = (f"({CW}/2+({x_expr})-overlay_w/2-({cam_x})*{depth})")
        oy = (f"({CH}/2+({y_expr})-overlay_h/2-({cam_y})*{depth})")
        enable = ""
        if "start" in lay or "end" in lay:
            a = float(lay.get("start", 0)) - off
            b = float(lay.get("end", scene_dur)) - off
            enable = f":enable='between(t,{a},{b})'"
        filters.append(f"[{cur}][lay{n}]overlay=x='{ox}':y='{oy}':eval=frame"
                       f"{enable}[comp{n}]")
        cur = f"comp{n}"

    post = [f"crop=w='trunc({W}/({cam_z})/2)*2':h='trunc({H}/({cam_z})/2)*2'"
            f":x='(iw-ow)/2+({cam_x})':y='(ih-oh)/2+({cam_y})'",
            f"scale={W}:{H}:flags=lanczos", "setsar=1"]
    grade = GRADES.get(scene.get("grade", proj.cfg.get("grade", "cinematic")), "")
    if grade: post.append(grade)
    if proj.cfg.get("vignette", True): post.append("vignette=PI/5")
    grain = int(scene.get("grain", proj.cfg.get("grain", 0)))
    if grain: post.append(f"noise=alls={grain}:allf=t")
    if proj.cfg.get("letterbox"):
        bar = even(H * 0.11)
        post.append(f"drawbox=x=0:y=0:w=iw:h={bar}:color=black:t=fill,"
                    f"drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:color=black:t=fill")
    # subtitles (scene-time cues -> chunk-local enable)
    font = find_font()
    for si, sub in enumerate(scene.get("subtitles", [])):
        a, b = float(sub["start"]) - off, float(sub["end"]) - off
        if b <= 0 or a >= dur: continue
        tf = proj.work / f"sub_{job['index']}_{si}.txt"
        tf.parent.mkdir(parents=True, exist_ok=True)
        tf.write_text(str(sub["text"]), encoding="utf-8")
        fs = int(sub.get("size", max(28, H // 22)))
        post.append(
            f"drawtext=textfile='{esc_path(tf)}'"
            + (f":fontfile='{esc_path(font)}'" if font else "")
            + f":fontsize={fs}:fontcolor=white:borderw=3:bordercolor=black@0.8"
              f":box=1:boxcolor=black@0.45:boxborderw=14"
              f":x=(w-text_w)/2:y=h-text_h-{int(H*0.07)}"
              f":enable='between(t,{max(0,a)},{b})'")
    trans = proj.cfg.get("transition", "fade")
    td = float(proj.cfg.get("transition_duration", 0.4))
    if trans == "fade" and td > 0:
        if off == 0: post.append(f"fade=t=in:st=0:d={td}")
        if off + dur >= scene_dur - 1e-9:
            post.append(f"fade=t=out:st={max(0,dur-td)}:d={td}")
    post.append("format=yuv420p")
    filters.append(f"[{cur}]" + ",".join(post) + "[vout]")

    cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + [
        "-filter_complex", ";".join(filters), "-map", "[vout]",
        "-t", str(dur), "-r", str(fps), "-c:v", "libx264",
        "-crf", str(proj.crf), "-preset", proj.preset,
        "-movflags", "+faststart", str(out_partial)]
    run(cmd, f"2D chunk {job['index']} ({job['scene']})")

# ------------------------------------------------------------------ 3D ----
def vsub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def vdot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def vcross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
                          a[0]*b[1]-a[1]*b[0])
def vnorm(a):
    l = math.sqrt(vdot(a, a)) or 1.0
    return (a[0]/l, a[1]/l, a[2]/l)
def hexcol(c):
    c = str(c).lstrip("#")
    if len(c) == 3: c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i+2], 16) for i in (0, 2, 4))

def mesh(shape, size):
    """Return (vertices, faces) centred at origin. size=[x,y,z] or [r]."""
    s = [float(x) for x in (size if isinstance(size, list) else [size])]
    if shape == "box":
        x, y, z = (s + [s[0], s[0]])[:3]
        x, y, z = x/2, y/2, z/2
        v = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
             (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
        f = [(0,1,2,3),(5,4,7,6),(4,0,3,7),(1,5,6,2),(3,2,6,7),(4,5,1,0)]
        return v, f
    if shape == "pyramid":
        x, y, z = (s + [s[0], s[0]])[:3]; x, z = x/2, z/2
        v = [(-x,0,-z),(x,0,-z),(x,0,z),(-x,0,z),(0,y,0)]
        return v, [(0,1,4),(1,2,4),(2,3,4),(3,0,4),(3,2,1,0)]
    if shape == "prism":  # triangular prism, ridge along z
        x, y, z = (s + [s[0], s[0]])[:3]; x, z = x/2, z/2
        v = [(-x,0,-z),(x,0,-z),(0,y,-z),(-x,0,z),(x,0,z),(0,y,z)]
        return v, [(0,1,2),(5,4,3),(0,3,4,1),(1,4,5,2),(2,5,3,0)]
    if shape in ("cylinder", "cone"):
        r, h = s[0], (s[1] if len(s) > 1 else s[0] * 2)
        n = 14; v, f = [], []
        for i in range(n):
            a = 2 * math.pi * i / n
            v.append((r*math.cos(a), 0, r*math.sin(a)))
        if shape == "cone":
            v.append((0, h, 0))
            for i in range(n): f.append((i, (i+1) % n, n))
            f.append(tuple(reversed(range(n))))
        else:
            for i in range(n):
                a = 2 * math.pi * i / n
                v.append((r*math.cos(a), h, r*math.sin(a)))
            for i in range(n):
                j = (i + 1) % n; f.append((i, j, n+j, n+i))
            f.append(tuple(reversed(range(n))))
            f.append(tuple(range(n, 2*n)))
        return v, f
    if shape == "sphere":
        r = s[0]; lat, lon = 9, 14; v, f = [(0, r, 0)], []
        for i in range(1, lat):
            phi = math.pi * i / lat
            for j in range(lon):
                th = 2 * math.pi * j / lon
                v.append((r*math.sin(phi)*math.cos(th), r*math.cos(phi),
                          r*math.sin(phi)*math.sin(th)))
        v.append((0, -r, 0)); bot = len(v) - 1
        for j in range(lon): f.append((0, 1+(j+1) % lon, 1+j))
        for i in range(lat - 2):
            a0, b0 = 1 + i*lon, 1 + (i+1)*lon
            for j in range(lon):
                k = (j + 1) % lon; f.append((a0+j, a0+k, b0+k, b0+j))
        last = 1 + (lat - 2) * lon
        for j in range(lon): f.append((last+j, last+(j+1) % lon, bot))
        return v, f
    if shape == "plane":
        x, z = (s + [s[0]])[:2]; x, z = x/2, z/2
        return [(-x,0,-z),(x,0,-z),(x,0,z),(-x,0,z)], [(0,3,2,1)]
    fail(f"unknown 3D shape {shape!r} (box/pyramid/prism/cylinder/cone/sphere/plane)")

def rot_xyz(p, rx, ry, rz):
    x, y, z = p
    c, s = math.cos(rx), math.sin(rx); y, z = y*c - z*s, y*s + z*c
    c, s = math.cos(ry), math.sin(ry); x, z = x*c + z*s, -x*s + z*c
    c, s = math.cos(rz), math.sin(rz); x, y = x*c - y*s, x*s + y*c
    return (x, y, z)

def fill_poly(frame, W, H, pts, rgb):
    """Scanline polygon fill into an RGB bytearray (fast slice writes)."""
    ys = [p[1] for p in pts]
    y0, y1 = max(0, int(min(ys))), min(H - 1, int(max(ys)))
    row_bytes = bytes(rgb)
    for y in range(y0, y1 + 1):
        xs = []
        for (x1, yy1), (x2, yy2) in zip(pts, pts[1:] + pts[:1]):
            if yy1 == yy2: continue
            if (yy1 <= y < yy2) or (yy2 <= y < yy1):
                xs.append(x1 + (y - yy1) * (x2 - x1) / (yy2 - yy1))
        xs.sort()
        base = y * W * 3
        for a, b in zip(xs[::2], xs[1::2]):
            xa, xb = max(0, int(a)), min(W - 1, int(b))
            if xb >= xa:
                frame[base+xa*3:base+(xb+1)*3] = row_bytes * (xb - xa + 1)

def render_3d_frame(scene, t, W, H):
    sky = scene.get("sky", ["#87b5e5", "#e8f3ff"])
    top, bot = hexcol(sky[0]), hexcol(sky[1] if len(sky) > 1 else sky[0])
    frame = bytearray(W * H * 3)
    for y in range(H):
        u = y / max(1, H - 1)
        rgb = bytes(int(top[i] + (bot[i]-top[i]) * u) for i in range(3))
        frame[y*W*3:(y+1)*W*3] = rgb * W
    cam = scene.get("camera3d", {})
    keys = cam.get("keyframes", [])
    def cam_prop(prop, default, idx=None):
        if keys and any(prop in k for k in keys):
            return interp_keys(keys, t, prop, default)
        return default
    if keys:
        eye = tuple(cam_prop(p, d) for p, d in
                    zip(("x", "y", "z"), cam.get("from", [0, 3, 12])))
        look = tuple(cam_prop(p, d) for p, d in
                     zip(("look_x", "look_y", "look_z"),
                         cam.get("look", [0, 1, 0])))
    else:
        a = cam.get("from", [0, 3, 12]); b = cam.get("to", a)
        dur = max(0.01, float(scene["duration"]))
        u = ease(t / dur, cam.get("ease", "inout"))
        eye = tuple(a[i] + (b[i]-a[i]) * u for i in range(3))
        look = tuple(cam.get("look", [0, 1, 0]))
    fov = math.radians(float(cam.get("fov", 55)))
    focal = (H / 2) / math.tan(fov / 2)
    fwd = vnorm(vsub(look, eye))
    right = vnorm(vcross(fwd, (0, 1, 0))) if abs(fwd[1]) < 0.99 else (1, 0, 0)
    up = vcross(right, fwd)
    light = vnorm(tuple(scene.get("light", [-0.5, 1, 0.4])))
    fog_col, fog_d = hexcol(scene.get("fog_color", sky[-1])), \
        float(scene.get("fog", 60))

    objects = list(scene.get("objects", []))
    if scene.get("ground", True):
        # Tiled ground: each tile depth-sorts correctly against objects
        # (one huge plane would paint over things behind its centre).
        tiles = []
        for gx in range(-30, 31, 10):
            for gz in range(-40, 21, 10):
                tiles.append(dict(shape="plane", size=[10.2, 10.2],
                                  color=scene.get("ground_color", "#5d8a4a"),
                                  position=[gx, 0, gz]))
        objects = tiles + objects
    draw = []  # (depth, pts2d, rgb)
    for obj in objects:
        verts, faces = mesh(obj.get("shape", "box"), obj.get("size", 1))
        k = obj.get("keyframes", [])
        pos = [interp_keys(k, t, p, d) for p, d in
               zip(("x", "y", "z"), obj.get("position", [0, 0, 0]))]
        bob = obj.get("bob")
        if bob:
            pos[1] += float(bob.get("amp", 0.1)) * math.sin(
                2*math.pi*float(bob.get("freq", 2))*t + float(bob.get("phase", 0)))
        rot = [math.radians(interp_keys(k, t, p, d)) for p, d in
               zip(("rx", "ry", "rz"), obj.get("rotation", [0, 0, 0]))]
        if obj.get("spin"):
            rot[1] += math.radians(float(obj["spin"])) * t
        sc = interp_keys(k, t, "scale", obj.get("scale", 1))
        base_col = hexcol(obj.get("color", "#cccccc"))
        world = []
        for v in verts:
            p = rot_xyz((v[0]*sc, v[1]*sc, v[2]*sc), *rot)
            world.append((p[0]+pos[0], p[1]+pos[1], p[2]+pos[2]))
        for face in faces:
            pts3 = [world[i] for i in face]
            n = vnorm(vcross(vsub(pts3[1], pts3[0]), vsub(pts3[2], pts3[0])))
            centre = tuple(sum(p[i] for p in pts3)/len(pts3) for i in range(3))
            if vdot(n, vsub(eye, centre)) <= 0 and obj.get("shape") != "plane":
                continue  # back-face cull
            shade = 0.35 + 0.65 * max(0.0, vdot(n, light))
            dist = math.sqrt(vdot(vsub(centre, eye), vsub(centre, eye)))
            fog_u = min(0.85, dist / fog_d) if fog_d > 0 else 0
            rgb = tuple(int(min(255, base_col[i]*shade)*(1-fog_u)
                            + fog_col[i]*fog_u) for i in range(3))
            cam_pts = []
            for p in pts3:
                d = vsub(p, eye)
                cam_pts.append((vdot(d, right), vdot(d, up), vdot(d, fwd)))
            clipped = []  # Sutherland-Hodgman against z >= 0.15
            for a, b in zip(cam_pts, cam_pts[1:] + cam_pts[:1]):
                for cur, nxt in ((a, b),):
                    if cur[2] >= 0.15: clipped.append(cur)
                    if (cur[2] >= 0.15) != (nxt[2] >= 0.15):
                        u = (0.15 - cur[2]) / (nxt[2] - cur[2])
                        clipped.append(tuple(cur[i] + (nxt[i]-cur[i])*u
                                             for i in range(3)))
            if len(clipped) >= 3:
                pts2 = [(W/2 + focal*c[0]/c[2], H/2 - focal*c[1]/c[2])
                        for c in clipped]
                draw.append((dist, pts2, rgb))
    for _, pts, rgb in sorted(draw, key=lambda d: -d[0]):
        fill_poly(frame, W, H, pts, rgb)
    return bytes(frame)

def render_3d_chunk(proj, job, out_partial):
    scene = proj.scenes[job["scene_index"]]
    W, H, fps, dur, off = proj.width, proj.height, proj.fps, \
        job["duration"], job["offset"]
    frames = max(1, int(round(dur * fps)))
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-frames:v", str(frames), "-c:v", "libx264", "-crf", str(proj.crf),
           "-preset", proj.preset, "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out_partial)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    try:
        for i in range(frames):
            proc.stdin.write(render_3d_frame(scene, off + i / fps, W, H))
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait(): fail(f"3D chunk {job['index']} failed:\n{err[-2000:]}")

# --------------------------------------------------------- orchestration --
def plan(proj, quiet=False):
    jobs = proj.chunks()
    (proj.work / "chunks").mkdir(parents=True, exist_ok=True)
    (proj.work / "jobs").mkdir(parents=True, exist_ok=True)
    state = proj.load_state()
    for job in jobs:
        (proj.work / "jobs" / f"chunk_{job['index']:03d}.json").write_text(
            json.dumps(job, indent=1))
    done = sum(1 for j in jobs if proj.chunk_done(j, state))
    prompts = [
        f"# {proj.cfg.get('title','Movie')} — chunk jobs",
        "",
        f"Total {proj.total:.0f}s in {len(jobs)} chunks "
        f"(<= {proj.chunk_seconds:.0f}s each). Done: {done}/{len(jobs)}.",
        "",
        "## Prompt for Claude (paste in a fresh session, one chunk per task)",
        "",
        "```",
        "Use the claude-video-tool repo. In the movie project folder run:",
        "  python movie.py next movie.json",
        "Render ONLY that one chunk, then stop and report status with:",
        "  python movie.py status movie.json",
        "Do not re-render finished chunks. Do not start another chunk",
        "unless I say continue. When status shows all chunks done, run:",
        "  python movie.py assemble movie.json",
        "  python movie.py verify movie.json",
        "and attach the final MP4.",
        "```",
        "",
        "One chunk per session/task keeps each session small, so a daily",
        "limit can only delay the next chunk — finished chunks are cached",
        "and are never redone.",
    ]
    (proj.work / "PROMPTS.md").write_text("\n".join(prompts) + "\n")
    if not quiet:
        print(f"Plan: {proj.total:.1f}s, {len(jobs)} chunks "
              f"(<= {proj.chunk_seconds:.0f}s), {done} already done.")
        print(f"Jobs + PROMPTS.md in {proj.work}")
    return jobs

def render_chunk(proj, job, state):
    final = proj.chunk_path(job)
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_suffix(".partial.mp4")
    t0 = time.time()
    print(f"Rendering chunk {job['index']} [{job['scene']} "
          f"{job['offset']:.1f}s +{job['duration']:.1f}s, {job['scene_type']}] ...")
    if job["scene_type"] == "3d":
        render_3d_chunk(proj, job, partial)
    else:
        render_2d_chunk(proj, job, partial)
    atomic(partial, final)
    state["chunks"][str(job["index"])] = dict(
        fingerprint=proj.fingerprint(job), file=final.name,
        duration=job["duration"], rendered_at=int(time.time()))
    proj.save_state(state)
    print(f"  done in {time.time()-t0:.1f}s -> {final.name}")

def render(proj, only_next=False, chunk_index=None, budget_minutes=None):
    jobs = plan(proj, quiet=True)
    state = proj.load_state()
    todo = [j for j in jobs if not proj.chunk_done(j, state)]
    if chunk_index is not None:
        todo = [j for j in jobs if j["index"] == chunk_index]
        if not todo: fail(f"no chunk {chunk_index}")
        if proj.chunk_done(todo[0], state):
            print(f"Chunk {chunk_index} already done (cached). Nothing to do.")
            return
    if not todo:
        print(f"All {len(jobs)} chunks done. Run: assemble")
        return
    if only_next: todo = todo[:1]
    start = time.time(); rendered = 0
    for job in todo:
        if budget_minutes and rendered and \
                (time.time() - start) / 60 >= budget_minutes:
            print(f"Budget {budget_minutes} min reached — stopping cleanly. "
                  f"Run again to continue; finished chunks are cached.")
            break
        render_chunk(proj, job, state); rendered += 1
    status(proj)

def status(proj):
    jobs = proj.chunks(); state = proj.load_state()
    done = [j for j in jobs if proj.chunk_done(j, state)]
    secs_done = sum(j["duration"] for j in done)
    print(f"Status: {len(done)}/{len(jobs)} chunks, "
          f"{secs_done:.0f}s / {proj.total:.0f}s rendered.")
    nxt = next((j for j in jobs if j not in done), None)
    if nxt:
        print(f"Next: chunk {nxt['index']} [{nxt['scene']} "
              f"+{nxt['duration']:.0f}s] — python movie.py next <movie.json>")
    else:
        print("All chunks done — python movie.py assemble <movie.json>")
    return len(done), len(jobs)

def assemble(proj, overwrite=False):
    jobs = plan(proj, quiet=True); state = proj.load_state()
    missing = [j["index"] for j in jobs if not proj.chunk_done(j, state)]
    if missing:
        fail(f"chunks not rendered yet: {missing}. Run `next`/`render` first.")
    if proj.output.exists() and not overwrite \
            and not proj.cfg.get("overwrite"):
        fail(f"{proj.output} exists — pass --overwrite to replace it.")
    lst = proj.work / "concat.txt"
    lst.write_text("".join(f"file '{proj.chunk_path(j)}'\n" for j in jobs))
    # audio: narration + music + per-scene dialogue cues, all on one timeline
    audio = proj.cfg.get("audio", {})
    inputs = ["-f", "concat", "-safe", "0", "-i", str(lst)]
    tracks = []  # (input_index, delay_ms, volume, loop)
    def add_audio(rel, delay_s, volume, loop=False):
        if loop: inputs.extend(["-stream_loop", "-1"])
        inputs.extend(["-i", str(proj.resolve(rel))])
        tracks.append((len(tracks) + 1, int(delay_s * 1000), volume))
    if audio.get("narration"):
        add_audio(audio["narration"], 0, audio.get("narration_volume", 1.0))
    if audio.get("music"):
        add_audio(audio["music"], 0, audio.get("music_volume", 0.25), loop=True)
    start = 0.0
    for scene in proj.scenes:
        for cue in scene.get("dialogue", []):
            add_audio(cue["file"], start + float(cue.get("at", 0)),
                      cue.get("volume", 1.0))
        start += float(scene["duration"])
    partial = Path(str(proj.output) + ".partial.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error"] + inputs
    if tracks:
        fc = []
        for idx, delay, vol in tracks:
            fc.append(f"[{idx}:a]aresample=48000,volume={vol},"
                      f"adelay={delay}|{delay}[a{idx}]")
        mix = "".join(f"[a{i}]" for i, _, _ in tracks)
        loud = ",loudnorm=I=-16:TP=-1.5:LRA=11" if audio.get("loudnorm", True) else ""
        fc.append(f"{mix}amix=inputs={len(tracks)}:normalize=0,"
                  f"apad,atrim=0:{proj.total}{loud}[aout]")
        cmd += ["-filter_complex", ";".join(fc), "-map", "0:v", "-map", "[aout]"]
    else:
        cmd += ["-f", "lavfi", "-t", str(proj.total),
                "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v", "-map", "1:a"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-t", str(proj.total), "-movflags", "+faststart", str(partial)]
    run(cmd, "assemble")
    atomic(partial, proj.output)
    print(f"Assembled {proj.output} ({proj.total:.1f}s, "
          f"{proj.output.stat().st_size/1e6:.1f} MB)")
    verify(proj)

def verify(proj):
    if not proj.output.exists(): fail(f"no output yet: {proj.output}")
    info = probe(proj.output)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(info["format"]["duration"])
    fps = eval(v.get("avg_frame_rate", "0/1")) if "/" in str(v.get("avg_frame_rate")) else 0
    print(f"Verify {proj.output.name}: {dur:.2f}s (expected {proj.total:.2f}s), "
          f"{v['width']}x{v['height']}, {fps:.0f}fps, {v['codec_name']}"
          + (f", audio {a['codec_name']}" if a else ", NO AUDIO")
          + f", {proj.output.stat().st_size/1e6:.2f} MB")
    ok = abs(dur - proj.total) < 1.0 and v["width"] == proj.width \
        and v["height"] == proj.height and a is not None
    print("VERIFY:", "PASS" if ok else "CHECK ABOVE")
    return ok

# --------------------------------------------------------------- example --
def write_png(path, W, H, pixel):
    """Minimal RGBA PNG writer (no Pillow needed) for example assets."""
    raw = bytearray()
    for y in range(H):
        raw.append(0)
        for x in range(W):
            raw += bytes(pixel(x, y))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(
        ">IIBBBBB", W, H, 8, 6, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)

def example(folder):
    d = Path(folder); (d / "assets").mkdir(parents=True, exist_ok=True)
    def bg(x, y):
        u = y / 540
        r, g, b = int(70+120*u), int(140+60*u), int(220-90*u)
        if (x-760)**2 + (y-110)**2 < 55**2: return (255, 220, 90, 255)
        hill = 380 + 60 * math.sin(x / 140)
        if y > hill: return (60, 140, 70, 255)
        if y > hill + 70: return (45, 110, 55, 255)
        return (r, g, b, 255)
    write_png(d/"assets/background.png", 960, 540, bg)
    def hero(x, y):  # simple round character sprite with alpha
        if (x-100)**2 + (y-70)**2 < 48**2: return (255, 205, 150, 255)
        if 55 < x < 145 and 115 < y < 235: return (40, 110, 220, 255)
        if 55 < x < 90 and 235 < y < 290 or 110 < x < 145 and 235 < y < 290:
            return (50, 50, 90, 255)
        return (0, 0, 0, 0)
    write_png(d/"assets/hero.png", 200, 300, hero)
    def tree(x, y):
        if (x-80)**2 + (y-80)**2 < 70**2: return (35, 120, 50, 255)
        if 68 < x < 92 and 130 < y < 240: return (110, 75, 40, 255)
        return (0, 0, 0, 0)
    write_png(d/"assets/tree.png", 160, 240, tree)
    movie = {
        "title": "The Portal — demo", "output": "demo-movie.mp4",
        "quality": "high", "chunk_seconds": 15, "transition": "fade",
        "grade": "cinematic", "grain": 0,
        "scenes": [
            {"name": "forest-walk", "type": "2d", "duration": 6,
             "background": "assets/background.png",
             "camera": [{"t": 0, "x": -0.02, "zoom": 1.0},
                        {"t": 6, "x": 0.02, "zoom": 1.12}],
             "layers": [
                 {"image": "assets/tree.png", "x": -0.38, "y": 0.10,
                  "width": 0.22, "depth": 0.25},
                 {"image": "assets/tree.png", "x": 0.40, "y": 0.16,
                  "width": 0.34, "depth": 0.85},
                 {"image": "assets/hero.png", "width": 0.16, "depth": 0.6,
                  "keyframes": [{"t": 0, "x": -0.45, "y": 0.30, "rotation": -3},
                                {"t": 3, "x": 0, "y": 0.26, "rotation": 3},
                                {"t": 6, "x": 0.45, "y": 0.30, "rotation": -3}]}],
             "subtitles": [{"start": 0.5, "end": 3, "text": "Max, kya hua?"},
                           {"start": 3.2, "end": 5.8,
                            "text": "Wahan kuch chamak raha hai..."}]},
            {"name": "portal-3d", "type": "3d", "duration": 6,
             "sky": ["#1b2a6b", "#7fb2e5"], "ground_color": "#3d6b35",
             "camera3d": {"from": [-7, 3.2, 13], "to": [7, 2.2, 10],
                          "look": [0, 1.6, 0], "fov": 55},
             "objects": [
                 {"shape": "cylinder", "size": [2.2, 0.5], "color": "#5a4a8a",
                  "position": [0, 0, 0], "spin": 20},
                 {"shape": "sphere", "size": [1.3], "color": "#35c4ff",
                  "position": [0, 2.2, 0],
                  "bob": {"amp": 0.25, "freq": 0.8}},
                 {"shape": "pyramid", "size": [2.4, 3.2, 2.4],
                  "color": "#c9a86a", "position": [-4.5, 0, -2]},
                 {"shape": "box", "size": [1.6, 2.6, 1.6], "color": "#b0503c",
                  "position": [4.5, 1.3, -1], "spin": -30},
                 {"shape": "cone", "size": [0.9, 2.4], "color": "#2e7d4f",
                  "position": [3, 0, 2.5]},
                 {"shape": "cone", "size": [0.9, 2.4], "color": "#2e7d4f",
                  "position": [-3, 0, 2.5]}]}]}
    (d / "movie.json").write_text(json.dumps(movie, indent=1))
    print(f"Example written to {d}/movie.json")
    print("Try:  python movie.py plan  " + str(d / "movie.json"))
    print("      python movie.py next  " + str(d / "movie.json") + "   (repeat)")
    print("      python movie.py assemble " + str(d / "movie.json"))

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("example").add_argument("folder", nargs="?",
                                           default="example-movie")
    for name in ("plan", "next", "status", "assemble", "verify"):
        p = sub.add_parser(name); p.add_argument("project")
        if name == "assemble": p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("render"); p.add_argument("project")
    p.add_argument("--chunk", type=int)
    p.add_argument("--budget-minutes", type=float)
    args = ap.parse_args()
    if shutil.which("ffmpeg") is None: fail("ffmpeg not on PATH")
    if args.cmd == "example": return example(args.folder)
    proj = Project(args.project)
    if args.cmd == "plan": plan(proj)
    elif args.cmd == "next": render(proj, only_next=True)
    elif args.cmd == "render":
        render(proj, chunk_index=args.chunk,
               budget_minutes=args.budget_minutes)
    elif args.cmd == "status": status(proj)
    elif args.cmd == "assemble": assemble(proj, overwrite=args.overwrite)
    elif args.cmd == "verify": verify(proj)

if __name__ == "__main__":
    main()
