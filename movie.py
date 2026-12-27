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
        Anime shot vocabulary (Seedance-style): camera presets
        back_follow / front_tracking / front_inverted / feet_pov /
        side_tracking / side_fly / aerial_reveal / orbit / whip_pan /
        handheld with roll, bob and quintic-smooth easing; character
        "views" (back/front/side/feet) auto-picked per shot; procedural
        motion presets run/walk/fly/hover/fall/swim/idle (bob, sway,
        bank, squash); limb rig "parts" with pivot swing; foreground
        scroll_x/scroll_y, depth_of_field blur, speed_lines / particles /
        motion_blur effects, "anime" grade, whip transitions.
        Demo: python movie.py example-anime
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

ENGINE_VERSION = "1.2.0"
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
    # Anime look: punchy saturation, lifted shadows, clean highlights.
    "anime": "eq=contrast=1.07:saturation=1.38:brightness=0.02,"
             "curves=r='0/0.04 0.5/0.54 1/1':g='0/0.03 0.5/0.52 1/1'"
             ":b='0/0.06 0.5/0.52 1/1',unsharp=5:5:0.55:5:5:0",
    "sunset": "eq=contrast=1.06:saturation=1.28:brightness=0.01,"
              "colorbalance=rs=0.14:gs=0.03:bs=-0.14",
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
    # Quintic: zero velocity AND acceleration at both ends — the smooth
    # camera/character feel of AI-anime shots. Recommended default.
    if kind == "smoother": return u ** 3 * (u * (u * 6 - 15) + 10)
    if kind == "cubic_in": return u ** 3
    if kind == "cubic_out": return 1 - (1 - u) ** 3
    if kind == "cubic_inout":
        return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2
    if kind == "back_out":  # slight overshoot, settles — lively entrances
        c = 1.70158
        return 1 + (c + 1) * (u - 1) ** 3 + c * (u - 1) ** 2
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
        elif kind == "smoother": s = f"({u}*{u}*{u}*({u}*({u}*6-15)+10))"
        elif kind == "cubic_in": s = f"({u}*{u}*{u})"
        elif kind == "cubic_out": s = f"(1-(1-{u})*(1-{u})*(1-{u}))"
        elif kind == "cubic_inout":
            s = f"if(lt({u},0.5),4*{u}*{u}*{u},1-pow(-2*{u}+2,3)/2)"
        elif kind == "back_out":
            s = f"(1+2.70158*pow({u}-1,3)+1.70158*pow({u}-1,2))"
        else: s = f"({u}*{u}*(3-2*{u}))"
        expr = f"if(lt({tvar},{t1}),({v0}+({v1}-{v0})*{s}),{expr})"
    return f"if(lt({tvar},{pts[0][0]}),({pts[0][1]}),{expr})"

# ------------------------------------------------- anime shot presets ----
# Seedance/Higgsfield-style camera vocabulary. A scene says e.g.
#   "camera": {"preset": "back_follow"}
# and gets smooth (quintic-eased) keyframes + procedural bob/roll-sway.
# "amount" scales the move, "zoom_from"/"zoom_to" override the push,
# explicit "keyframes" replace the preset keys entirely.
# Character layers with "views": {back,front,side,feet} auto-pick the
# matching view for the shot (see SHOT_VIEW).
SHOT_VIEW = {
    "back_follow": "back", "front_tracking": "front",
    "front_inverted": "front", "feet_pov": "feet",
    "side_tracking": "side", "side_fly": "side",
    "aerial": "back", "aerial_reveal": "back", "orbit": "front",
    "dolly_in": "front", "dolly_out": "back",
}
def camera_preset(scene):
    """Return (keyframes, opts) for a scene's camera spec.
    opts: bob_amp (fraction of H), bob_freq, roll_sway (deg), shake."""
    cam = scene.get("camera", [])
    dur = float(scene["duration"])
    if isinstance(cam, list):
        return cam, {}
    if not isinstance(cam, dict):
        return [], {}
    opts = {k: cam[k] for k in ("bob_amp", "bob_freq", "roll_sway", "shake")
            if k in cam}
    if cam.get("keyframes"):
        return cam["keyframes"], opts
    name = cam.get("preset", "static")
    a = float(cam.get("amount", 1.0))
    z0 = cam.get("zoom_from"); z1 = cam.get("zoom_to")
    def K(t, x=0, y=0, zoom=1.0, roll=0):
        return dict(t=round(t, 3), x=round(x * a, 4), y=round(y * a, 4),
                    zoom=round(zoom, 4), roll=round(roll, 3),
                    ease="smoother")
    presets = {
        # Behind the character, slow push-in (opening chase shot).
        "back_follow": ([K(0, -0.012, 0.020, z0 or 1.00),
                         K(dur, 0.012, -0.010, z1 or 1.18)], {}),
        # Camera retreats in front of an approaching character.
        "front_tracking": ([K(0, 0.010, -0.008, z0 or 1.16),
                            K(dur, -0.010, 0.012, z1 or 1.00)],
                           {"bob_amp": 0.006, "bob_freq": 1.6}),
        # Upside-down front shot (roll 180, slowly settling).
        "front_inverted": ([K(0, 0, 0, z0 or 1.10, 180),
                            K(dur, 0, 0.010, z1 or 1.02, 171)],
                           {"bob_amp": 0.008, "bob_freq": 1.1}),
        # Looking down at running feet: fast bob + roll sway.
        "feet_pov": ([K(0, 0, 0.030, z0 or 1.04),
                      K(dur, 0, -0.010, z1 or 1.20)],
                     {"bob_amp": 0.014, "bob_freq": 2.3, "roll_sway": 3.0}),
        # Lateral tracking: world sweeps past (pair with scroll_x layers).
        "side_tracking": ([K(0, -0.055, 0, z0 or 1.06),
                           K(dur, 0.055, 0, z1 or 1.06)],
                          {"bob_amp": 0.005, "bob_freq": 1.8}),
        "side_fly": ([K(0, -0.065, 0.015, z0 or 1.10),
                      K(dur * 0.5, 0, -0.015, 1.04),
                      K(dur, 0.065, 0.010, z1 or 1.12)],
                     {"bob_amp": 0.010, "bob_freq": 0.9, "roll_sway": 2.0}),
        # High reveal: start tight, pull up/back to the whole village.
        "aerial": ([K(0, 0, -0.020, z0 or 1.32),
                    K(dur, 0, 0.025, z1 or 0.86)], {}),
        "aerial_reveal": ([K(0, -0.020, -0.030, z0 or 1.38),
                           K(dur, 0.020, 0.030, z1 or 0.84)], {}),
        "orbit": ([K(0, -0.050, 0, 1.08, -2), K(dur * 0.25, 0, -0.012, 1.14, 0),
                   K(dur * 0.5, 0.050, 0, 1.08, 2),
                   K(dur * 0.75, 0, 0.012, 1.02, 0),
                   K(dur, -0.050, 0, 1.08, -2)], {}),
        "dolly_in": ([K(0, 0, 0, z0 or 1.0), K(dur, 0, 0, z1 or 1.30)], {}),
        "dolly_out": ([K(0, 0, 0, z0 or 1.30), K(dur, 0, 0, z1 or 1.0)], {}),
        "pan_left": ([K(0, 0.05, 0, 1.08), K(dur, -0.05, 0, 1.08)], {}),
        "pan_right": ([K(0, -0.05, 0, 1.08), K(dur, 0.05, 0, 1.08)], {}),
        "tilt_up": ([K(0, 0, 0.045, 1.08), K(dur, 0, -0.045, 1.08)], {}),
        "tilt_down": ([K(0, 0, -0.045, 1.08), K(dur, 0, 0.045, 1.08)], {}),
        # Fast sweep through the middle (transition shot).
        "whip_pan": ([K(0, -0.09, 0, 1.10), K(dur * 0.42, -0.09, 0, 1.10),
                      K(dur * 0.58, 0.09, 0, 1.10),
                      K(dur, 0.09, 0, 1.10)], {}),
        "handheld": ([K(0, 0, 0, 1.06), K(dur, 0.008, -0.006, 1.10)],
                     {"bob_amp": 0.006, "bob_freq": 1.3,
                      "roll_sway": 1.2, "shake": 2.5}),
        "static": ([K(0), K(dur)], {}),
    }
    if name not in presets:
        fail(f"unknown camera preset {name!r} "
             f"(use {', '.join(sorted(presets))})")
    keys, preset_opts = presets[name]
    merged = dict(preset_opts); merged.update(opts)
    return keys, merged

# Procedural character motion: a still sprite that runs/flies/hovers with
# bob, sway, bank and squash-and-stretch instead of sliding frozen.
# layer "motion": "run" | {"preset":"fly","speed":1.2,"amp":1.5,"phase":0.5}
MOTION_PRESETS = {
    #          bob_amp(H) bob_freq sway_x(W) rot_deg squash
    "idle":  dict(bob=0.004, freq=0.35, sway=0.002, rot=0.6, squash=0.012),
    "walk":  dict(bob=0.012, freq=1.15, sway=0.004, rot=2.0, squash=0.020),
    "run":   dict(bob=0.026, freq=1.90, sway=0.006, rot=3.2, squash=0.045),
    "fly":   dict(bob=0.020, freq=0.65, sway=0.010, rot=4.5, squash=0.015),
    "hover": dict(bob=0.014, freq=0.55, sway=0.004, rot=1.8, squash=0.018),
    "fall":  dict(bob=0.010, freq=0.90, sway=0.012, rot=6.0, squash=0.010),
    "swim":  dict(bob=0.016, freq=0.80, sway=0.008, rot=3.0, squash=0.025),
}
def motion_offsets(motion, T, W, H):
    """Return (dx, dy, drot_deg, scale_factor) FFmpeg expr strings."""
    if not motion: return "0", "0", "0", "1"
    if isinstance(motion, str): motion = {"preset": motion}
    name = motion.get("preset", "idle")
    if name not in MOTION_PRESETS:
        fail(f"unknown motion preset {name!r} "
             f"(use {', '.join(sorted(MOTION_PRESETS))})")
    p = dict(MOTION_PRESETS[name])
    speed = float(motion.get("speed", 1.0)); amp = float(motion.get("amp", 1.0))
    phase = float(motion.get("phase", 0.0))
    f = p["freq"] * speed
    ph = f"(2*PI*{f}*{T}+{phase * 6.2831853})"
    if name in ("walk", "run"):  # bounce up on each step, never below ground
        dy = f"(-{p['bob'] * amp * H}*abs(sin(PI*{f}*{T}+{phase * 3.1415927})))"
    else:
        dy = f"({p['bob'] * amp * H}*sin({ph}))"
    dx = f"({p['sway'] * amp * W}*sin({ph}*0.5+1.3))"
    drot = f"({p['rot'] * amp}*sin({ph}))"
    scale = f"(1+{p['squash'] * amp}*sin({ph}*2))"
    return dx, dy, drot, scale

_IMG_SIZE = {}
def image_size(path):
    """(w,h) of an image: PNG header fast path, ffprobe fallback."""
    key = str(path)
    if key not in _IMG_SIZE:
        size = None
        try:
            with open(path, "rb") as f:
                head = f.read(24)
            if head[:8] == b"\x89PNG\r\n\x1a\n":
                size = struct.unpack(">II", head[16:24])
        except OSError:
            pass
        if not size:
            info = probe(path)
            s = next((s for s in (info or {}).get("streams", [])
                      if s.get("width")), None)
            size = (s["width"], s["height"]) if s else (100, 100)
        _IMG_SIZE[key] = size
    return _IMG_SIZE[key]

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
            out.extend((lay.get("views") or {}).values())
            for part in lay.get("parts", []):
                if part.get("image"): out.append(part["image"])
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
def effect_png(proj, kind):
    """Generate (once, cached in work dir) a transparent effect overlay:
    radiating speed lines, or drifting petals / snow / sparkles."""
    d = proj.work / "effects"; d.mkdir(parents=True, exist_ok=True)
    path = d / f"{kind}.png"
    if path.exists(): return path
    W, H = 1280, 720
    if kind == "speed_lines":
        def px(x, y):
            dx, dy = x - W / 2, y - H / 2
            r = math.hypot(dx, dy)
            if r < 190: return (0, 0, 0, 0)
            ang = math.atan2(dy, dx)
            line = abs(math.sin(ang * 46 + r * 0.004))
            if line > 0.925:
                a = int(235 * min(1.0, (r - 190) / 260))
                return (255, 255, 255, a)
            return (0, 0, 0, 0)
    else:
        palette = {"particles_petals": (255, 170, 205),
                   "particles_snow": (255, 255, 255),
                   "particles_sparkle": (255, 225, 130)}.get(
                       kind, (255, 170, 205))
        filled = set()
        seed = 12345
        for _ in range(150):  # deterministic scatter, stamped once
            seed = (seed * 1103515245 + 12345) % 2 ** 31
            cx = seed % W
            seed = (seed * 1103515245 + 12345) % 2 ** 31
            cy, r = seed % H, 3 + seed % 7
            for yy in range(cy - r, cy + r + 1):
                for xx in range(cx - r, cx + r + 1):
                    if (xx - cx) ** 2 + ((yy - cy) * 1.6) ** 2 < r * r:
                        filled.add((xx, yy))
        def px(x, y):
            return palette + (190,) if (x, y) in filled else (0, 0, 0, 0)
    write_png(path, W, H, px)
    return path

def render_2d_chunk(proj, job, out_partial):
    scene = proj.scenes[job["scene_index"]]
    W, H, fps = proj.width, proj.height, proj.fps
    dur, off = job["duration"], job["offset"]
    scene_dur = float(scene["duration"])
    T = f"(t+{off})"                          # scene-time in expressions
    cam, cam_opts = camera_preset(scene)
    zooms = [float(k["zoom"]) for k in cam if "zoom" in k] or [1.0]
    # Overscan canvas: enough for camera travel, roll, and aerial
    # zoom-out below 1.0 (crop window larger than the output frame).
    over = max(1.30, 1.0 / max(0.55, min(zooms)) + 0.18)
    CW, CH = even(W * over), even(H * over)
    cam_x = expr_keys(cam, "x", 0, T)
    cam_y = expr_keys(cam, "y", 0, T)
    if cam and all(abs(float(k.get("x", 0))) <= 2 for k in cam):
        cam_x = f"({cam_x})*{W}"
    if cam and all(abs(float(k.get("y", 0))) <= 2 for k in cam):
        cam_y = f"({cam_y})*{H}"
    cam_z = expr_keys(cam, "zoom", 1, T)
    cam_roll = expr_keys(cam, "roll", 0, T)
    # Procedural camera life: bob (footsteps / flight) + roll sway.
    if cam_opts.get("bob_amp"):
        bf = float(cam_opts.get("bob_freq", 1.5))
        cam_y = (f"({cam_y}+{float(cam_opts['bob_amp']) * H}"
                 f"*sin(2*PI*{bf}*{T}))")
        cam_x = (f"({cam_x}+{float(cam_opts['bob_amp']) * 0.45 * W}"
                 f"*sin(PI*{bf}*{T}+0.9))")
    if cam_opts.get("roll_sway"):
        rf = float(cam_opts.get("bob_freq", 1.0))
        cam_roll = (f"({cam_roll}+{float(cam_opts['roll_sway'])}"
                    f"*sin(2*PI*{rf}*{T}))")
    shake = float(scene.get("shake", cam_opts.get("shake", 0)))
    if shake:
        cam_x = f"({cam_x}+{shake}*sin(37*{T})*sin(23*{T}))"
        cam_y = f"({cam_y}+{shake}*cos(41*{T})*sin(29*{T}))"
    shot = (scene.get("camera") or {}).get("preset") \
        if isinstance(scene.get("camera"), dict) else None

    inputs, filters = [], []
    def add_input(path):
        inputs.extend(["-loop", "1", "-t", str(dur), "-i", str(path)])
        return len([i for i in inputs if i == "-i"]) - 1

    if scene.get("background"):
        bi = add_input(proj.resolve(scene["background"]))
        bg_depth = float(scene.get("background_depth", 0.12))
        bg_scroll = float(scene.get("background_scroll_x", 0))
        if bg_depth or bg_scroll:
            # Wider background that drifts against the camera / scrolls
            # past, so even the far plane has parallax depth.
            BW = even(CW * 1.35)
            bx = (f"(iw-ow)/2-({cam_x})*{bg_depth}"
                  f"-({bg_scroll}*{W}*{T})")
            filters.append(
                f"[{bi}:v]scale={BW}:{CH}:force_original_aspect_ratio=increase,"
                f"crop=w={CW}:h={CH}:x='{bx}':y=(ih-oh)/2,setsar=1,"
                f"fps={fps}[base]")
        else:
            filters.append(f"[{bi}:v]scale={CW}:{CH}:force_original_aspect_ratio=increase,"
                           f"crop={CW}:{CH},setsar=1,fps={fps}[base]")
    else:
        col = scene.get("background_color", "0x101828")
        inputs += ["-f", "lavfi", "-t", str(dur),
                   "-i", f"color=c={col}:s={CW}x{CH}:r={fps}"]
        filters.append("[0:v]setsar=1[base]")
    cur = "base"

    # Expand character layers: pick the sprite view matching the shot
    # (back/front/side/feet), and turn rig "parts" (arms, legs, hair,
    # cloth) into pseudo-layers that follow the parent + swing on pivots.
    expanded = []
    for lay in scene.get("layers", []):
        lay = dict(lay)
        views = lay.get("views") or {}
        if views and not lay.get("image"):
            want = lay.get("view") or SHOT_VIEW.get(shot or "", "front")
            lay["image"] = views.get(want) or next(iter(views.values()))
        if lay.get("image"):
            expanded.append(lay)
        for pi, part in enumerate(lay.get("parts", [])):
            p = dict(part)
            p.setdefault("depth", float(lay.get("depth", 0.5))
                         + 0.001 * (pi + 1))
            p.setdefault("motion", lay.get("motion"))
            for k in ("fade_in", "fade_out", "start", "end"):
                if k in lay: p.setdefault(k, lay[k])
            ox, oy = float(part.get("x", 0)), float(part.get("y", 0))
            keys = lay.get("keyframes", [])
            if keys:
                p["keyframes"] = [
                    dict(k, x=float(k.get("x", lay.get("x", 0))) + ox,
                         y=float(k.get("y", lay.get("y", 0))) + oy)
                    for k in keys]
            else:
                p["x"] = float(lay.get("x", 0)) + ox
                p["y"] = float(lay.get("y", 0)) + oy
            expanded.append(p)
    # Scene effects as front pseudo-layers (generated once, cached).
    fx = scene.get("effects", {})
    if fx.get("speed_lines"):
        expanded.append(dict(
            image=str(effect_png(proj, "speed_lines")),
            width=1.55, depth=0.97,
            opacity=min(1.0, float(fx["speed_lines"])),
            keyframes=[{"t": 0, "x": 0, "y": 0, "rotation": 0},
                       {"t": scene_dur, "x": 0, "y": 0, "rotation": 14}]))
    if fx.get("particles"):
        kind = fx["particles"] if isinstance(fx["particles"], str) \
            else "petals"
        expanded.append(dict(
            image=str(effect_png(proj, f"particles_{kind}")),
            width=1.30, depth=0.96, opacity=0.85,
            keyframes=[{"t": 0, "x": -0.04, "y": -0.22},
                       {"t": scene_dur, "x": 0.04, "y": 0.22}]))
    layers = sorted(expanded, key=lambda l: float(l.get("depth", 0.5)))
    for n, lay in enumerate(layers):
        if not lay.get("image"): continue
        lay_path = proj.resolve(lay["image"])
        li = add_input(lay_path)
        keys = lay.get("keyframes", [])
        depth = float(lay.get("depth", 0.5))     # 0 far .. 1 near
        tw = lay.get("width", 0.4)
        tw_px = tw * W if float(tw) <= 2 else float(tw)
        m_dx, m_dy, m_rot, m_scale = motion_offsets(
            lay.get("motion"), T, W, H)
        s_expr = f"({expr_keys(keys, 'scale', lay.get('scale', 1), T)})" \
                 f"*({m_scale})"
        # eval=frame only when scale actually changes (much faster)
        ev = ":eval=frame" if (any("scale" in k for k in keys)
                               or lay.get("motion")) else ""
        chain = [f"[{li}:v]format=rgba"]
        if lay.get("flip_x"): chain.append("hflip")
        if lay.get("flip_y"): chain.append("vflip")
        # Static size first: pad/rotate break if their input size changes
        # per frame, so animated scale goes LAST, just before overlay
        # (overlay accepts varying size). See scale append below.
        chain.append(f"scale=w={even(tw_px)}:h=-2")
        # Depth of field: far planes and near foreground soften, the
        # focus depth stays sharp — instant anime depth.
        blur = lay.get("blur")
        if blur is None and scene.get("depth_of_field"):
            focus = float(scene.get("focus_depth", 0.6))
            blur = min(7.0, abs(depth - focus) * 14) \
                if abs(depth - focus) > 0.22 else 0
        if blur and float(blur) > 0.3:
            chain.append(f"gblur=sigma={float(blur):.1f}")
        # Rig pivot: pad so rotation turns around shoulder/hip (top
        # centre, pivot [0.5,0]) or ankle/neck (bottom, [0.5,1]).
        pivot = lay.get("pivot") or [0.5, 0.5]
        if float(pivot[1]) == 0:
            chain.append("pad=iw:ih*2:0:0:color=black@0")
        elif float(pivot[1]) == 1:
            chain.append("pad=iw:ih*2:0:ih:color=black@0")
        swing = lay.get("swing") or {}
        rot_keys = [k for k in keys if "rotation" in k]
        if rot_keys or float(lay.get("rotation", 0)) \
                or lay.get("motion") or swing:
            r_expr = expr_keys(keys, "rotation", lay.get("rotation", 0), T)
            extra = f"+({m_rot})"
            if swing:  # limb swing: amp degrees at freq Hz, phase 0..1
                extra += (f"+{float(swing.get('amp', 18))}"
                          f"*sin(2*PI*{float(swing.get('freq', 1.9))}*{T}"
                          f"+{float(swing.get('phase', 0)) * 6.2831853})")
            # Fixed output size: animated scale changes the input size
            # every frame, and rotate with ow=rotw(iw) then breaks the
            # filter graph. Centre stays centre, so placement is exact.
            iw0, ih0 = image_size(lay_path)
            base_h = tw_px * ih0 / max(1, iw0)
            if float(pivot[1]) in (0, 1): base_h *= 2
            ow_f = even(tw_px * 1.55 + 8)
            oh_f = even(base_h * 1.55 + 8)
            chain.append(f"rotate=angle='(({r_expr}){extra})*PI/180'"
                         f":ow={ow_f}:oh={oh_f}:c=none")
        if float(lay.get("opacity", 1)) < 1:
            chain.append(f"colorchannelmixer=aa={float(lay['opacity'])}")
        fi, fo = float(lay.get("fade_in", 0)), float(lay.get("fade_out", 0))
        if fi: chain.append(f"fade=t=in:st={max(0,lay.get('start',0)-off)}:d={fi}:alpha=1")
        if fo: chain.append(f"fade=t=out:st={max(0,scene_dur-fo-off)}:d={fo}:alpha=1")
        # Animated scale (keyframed zoom + motion squash) last.
        chain.append(f"scale=w='trunc(iw*({s_expr})/2)*2'"
                     f":h='trunc(ih*({s_expr})/2)*2'{ev}")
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
        # scroll_x/y (fraction of frame per second) sweeps foreground
        # planes past for tracking/flying shots; motion adds bob/sway.
        parallax = float(lay.get("parallax", depth))
        scroll_x = float(lay.get("scroll_x", 0)) * W
        scroll_y = float(lay.get("scroll_y", 0)) * H
        ox = (f"({CW}/2+({x_expr})+({m_dx})+({scroll_x}*{T})"
              f"-overlay_w/2-({cam_x})*{parallax})")
        oy = (f"({CH}/2+({y_expr})+({m_dy})+({scroll_y}*{T})"
              f"-overlay_h/2-({cam_y})*{parallax})")
        enable = ""
        if "start" in lay or "end" in lay:
            a = float(lay.get("start", 0)) - off
            b = float(lay.get("end", scene_dur)) - off
            enable = f":enable='between(t,{a},{b})'"
        filters.append(f"[{cur}][lay{n}]overlay=x='{ox}':y='{oy}':eval=frame"
                       f"{enable}[comp{n}]")
        cur = f"comp{n}"

    post = []
    # Camera roll (dutch / inverted front shot): pre-scale so the crop
    # window never sees past the rotated canvas edges.
    if any("roll" in k for k in cam) or cam_opts.get("roll_sway"):
        post += ["scale=iw*1.22:ih*1.22:flags=lanczos",
                 f"rotate=angle='({cam_roll})*PI/180':ow=iw:oh=ih:c=black"]
    post += [f"crop=w='trunc({W}/({cam_z})/2)*2':h='trunc({H}/({cam_z})/2)*2'"
             f":x='(iw-ow)/2+({cam_x})':y='(ih-oh)/2+({cam_y})'",
             f"scale={W}:{H}:flags=lanczos", "setsar=1"]
    if fx.get("motion_blur"):  # frame-blend smear for fast action
        post.append("tmix=frames=3:weights='1 2 3'")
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
    trans = scene.get("transition", proj.cfg.get("transition", "fade"))
    td = float(proj.cfg.get("transition_duration", 0.4))
    if trans == "whip":  # near-hard cut, tiny dip — anime shot change
        trans, td = "fade", min(td, 0.12)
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
    if cam.get("preset"):
        # Anime shot vocabulary in 3D: camera placed around a target.
        tgt = cam.get("target", [0, 1, 0])
        dist = float(cam.get("distance", 11))
        dur = max(0.01, float(scene["duration"]))
        u = ease(t / dur, cam.get("ease", "smoother"))
        name = cam["preset"]
        if name == "back_follow":
            eye = (tgt[0], tgt[1] + 1.6, tgt[2] + dist * (1 - 0.25 * u))
        elif name == "front_tracking":
            eye = (tgt[0], tgt[1] + 0.8, tgt[2] - dist * (0.75 + 0.25 * u))
        elif name == "side_tracking":
            eye = (tgt[0] + dist, tgt[1] + 1.2,
                   tgt[2] + (0.5 - u) * dist * 0.9)
        elif name == "aerial":
            eye = (tgt[0], tgt[1] + dist * (0.35 + 1.15 * u),
                   tgt[2] + dist * (1.05 - 0.55 * u))
        elif name == "orbit":
            a0 = float(cam.get("angle_from", -50))
            a = math.radians(a0 + (float(cam.get("angle_to", 50)) - a0) * u)
            eye = (tgt[0] + dist * math.sin(a), tgt[1] + 1.8,
                   tgt[2] + dist * math.cos(a))
        elif name == "feet_pov":
            eye = (tgt[0], tgt[1] + 0.45
                   + 0.09 * abs(math.sin(math.pi * 2.2 * t)),
                   tgt[2] + dist * 0.32)
        else:
            fail(f"unknown camera3d preset {name!r} (back_follow/"
                 "front_tracking/side_tracking/aerial/orbit/feet_pov)")
        look = tuple(cam.get("look", tgt))
        cam = dict(cam, _eye=eye, _look=look)
    keys = cam.get("keyframes", [])
    def cam_prop(prop, default, idx=None):
        if keys and any(prop in k for k in keys):
            return interp_keys(keys, t, prop, default)
        return default
    if cam.get("_eye"):
        eye, look = cam["_eye"], cam["_look"]
    elif keys:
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

# ------------------------------------------------------- shape painter --
def _in_shape(shape, x, y):
    kind = shape[0]
    if kind == "ellipse":
        _, cx, cy, rx, ry, _c = shape
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
    if kind == "rect":
        _, x0, y0, x1, y1, _c = shape
        return x0 <= x <= x1 and y0 <= y <= y1
    if kind == "poly":
        pts = shape[1]; inside = False; j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]; xj, yj = pts[j]
            if (yi > y) != (yj > y) and \
                    x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return inside
    if kind == "capsule":  # thick line segment (limbs, hair strands)
        _, x1, y1, x2, y2, r, _c = shape
        dx, dy = x2 - x1, y2 - y1
        u = 0 if dx == dy == 0 else max(0, min(1,
            ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
        return math.hypot(x - (x1 + u * dx), y - (y1 + u * dy)) <= r
    return False

def _shape_bbox(shape, W, H):
    kind = shape[0]
    if kind == "ellipse":
        _, cx, cy, rx, ry, _c = shape
        box = (cx - rx, cy - ry, cx + rx, cy + ry)
    elif kind == "rect":
        box = shape[1:5]
    elif kind == "poly":
        xs = [p[0] for p in shape[1]]; ys = [p[1] for p in shape[1]]
        box = (min(xs), min(ys), max(xs), max(ys))
    elif kind == "capsule":
        _, x1, y1, x2, y2, r, _c = shape
        box = (min(x1, x2) - r, min(y1, y2) - r,
               max(x1, x2) + r, max(y1, y2) + r)
    else:
        box = (0, 0, W, H)
    return (max(0, int(box[0])), max(0, int(box[1])),
            min(W - 1, int(box[2]) + 1), min(H - 1, int(box[3]) + 1))

def paint(path, W, H, shapes, bg=None):
    """Paint shapes (later = on top) over bg(x,y) or transparency.
    Rasterises each shape only inside its bounding box (fast)."""
    frame = bytearray(W * H * 4)
    if bg:
        for y in range(H):
            row = b"".join(bytes(bg(x, y)) for x in range(0, W, 16))
            # bg gradients vary slowly; expand 16px blocks
            full = bytearray()
            for i in range(0, W, 16):
                full += row[i // 16 * 4:(i // 16 + 1) * 4] * min(16, W - i)
            frame[y * W * 4:(y + 1) * W * 4] = full
    for shape in shapes:
        col = bytes(shape[-1])
        x0, y0, x1, y1 = _shape_bbox(shape, W, H)
        for y in range(y0, y1 + 1):
            base = y * W * 4
            for x in range(x0, x1 + 1):
                if _in_shape(shape, x, y):
                    frame[base + x * 4:base + x * 4 + 4] = col
    raw = bytearray()
    for y in range(H):
        raw.append(0)
        raw += frame[y * W * 4:(y + 1) * W * 4]
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(
            ">IIBBBBB", W, H, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b""))

def example_anime(folder):
    """5-shot Seedance-style anime sequence: back follow -> inverted
    front -> feet POV -> side fly -> aerial village reveal. Original
    character (long dark hair, red ribbon, blue dress) kept consistent
    across back/front/side/feet views; shot 1 uses a limb rig."""
    d = Path(folder); (d / "assets").mkdir(parents=True, exist_ok=True)
    A = d / "assets"
    SKIN = (255, 214, 178, 255); HAIR = (52, 36, 48, 255)
    HAIR_L = (96, 66, 84, 255); DRESS = (58, 110, 220, 255)
    DRESS_L = (120, 170, 255, 255); WHITE = (250, 250, 255, 255)
    RED = (225, 45, 70, 255); SHOE = (120, 72, 44, 255)
    # ---- character views, 400x600 canvas, same proportions ----
    def legs(spread=42, bend=0):
        return [("capsule", 200 - spread, 430, 200 - spread - bend, 545,
                 17, SKIN), ("capsule", 200 + spread, 430,
                 200 + spread + bend, 545, 17, SKIN),
                ("ellipse", 200 - spread - bend, 560, 30, 15, SHOE),
                ("ellipse", 200 + spread + bend, 560, 30, 15, SHOE)]
    def dress(flare=95):
        return [("poly", [(155, 215), (245, 215), (200 + flare, 445),
                          (200 - flare, 445)], DRESS),
                ("poly", [(155, 215), (245, 215), (262, 320), (138, 320)],
                 DRESS_L),
                ("rect", 150, 205, 250, 232, WHITE)]
    def ribbon(cx=200, cy=52):
        return [("poly", [(cx, cy), (cx - 58, cy - 30), (cx - 52, cy + 26)],
                 RED), ("poly", [(cx, cy), (cx + 58, cy - 30),
                 (cx + 52, cy + 26)], RED),
                ("ellipse", cx, cy, 15, 15, (180, 30, 55, 255))]
    # Back view (body only — arms/legs are rig parts in the example)
    paint(A / "girl_back_body.png", 400, 600,
          dress() + [("ellipse", 200, 150, 78, 102, HAIR),
                     ("poly", [(138, 130), (262, 130), (272, 372),
                               (128, 372)], HAIR),
                     ("capsule", 165, 90, 150, 360, 13, HAIR_L),
                     ("capsule", 238, 90, 252, 360, 13, HAIR_L)] + ribbon())
    # Rig parts: shoulder/hip at top-centre of each sprite (pivot 0.5,0)
    paint(A / "arm.png", 90, 240,
          [("capsule", 45, 18, 45, 105, 27, DRESS_L),
           ("capsule", 45, 95, 45, 205, 16, SKIN),
           ("ellipse", 45, 218, 17, 19, SKIN)])
    paint(A / "leg.png", 90, 250,
          [("capsule", 45, 15, 45, 190, 18, SKIN),
           ("rect", 27, 168, 63, 198, WHITE),
           ("ellipse", 52, 222, 32, 16, SHOE)])
    # Front view
    paint(A / "girl_front.png", 400, 600,
          [("poly", [(118, 120), (282, 120), (300, 410), (100, 410)], HAIR)]
          + legs(40, 14) + dress()
          + [("capsule", 158, 235, 92, 350, 17, SKIN),
             ("capsule", 242, 235, 308, 350, 17, SKIN),
             ("ellipse", 200, 148, 72, 84, SKIN),
             ("poly", [(128, 140), (272, 140), (258, 62), (142, 62)], HAIR),
             ("poly", [(128, 140), (170, 96), (200, 140), (232, 96),
                       (272, 140), (272, 108), (128, 108)], HAIR),
             ("ellipse", 172, 160, 11, 17, (40, 28, 40, 255)),
             ("ellipse", 228, 160, 11, 17, (40, 28, 40, 255)),
             ("ellipse", 175, 154, 4, 6, WHITE),
             ("ellipse", 231, 154, 4, 6, WHITE),
             ("ellipse", 150, 188, 15, 8, (255, 165, 175, 200)),
             ("ellipse", 250, 188, 15, 8, (255, 165, 175, 200)),
             ("ellipse", 200, 196, 9, 6, (205, 90, 100, 255))] + ribbon())
    # Side view (flying/running profile, hair streaming back)
    paint(A / "girl_side.png", 520, 420,
          [("poly", [(300, 60), (120, 30), (40, 120), (150, 150),
                     (290, 165)], HAIR)]
          + [("capsule", 285, 255, 175, 330, 17, SKIN),
             ("capsule", 175, 330, 105, 315, 15, SKIN),
             ("ellipse", 92, 312, 30, 14, SHOE),
             ("capsule", 300, 260, 215, 360, 17, SKIN),
             ("ellipse", 205, 372, 30, 14, SHOE),
             ("poly", [(268, 150), (338, 165), (360, 300), (215, 320),
                       (238, 210)], DRESS),
             ("poly", [(268, 150), (338, 165), (348, 235), (252, 235)],
              DRESS_L),
             ("capsule", 330, 185, 445, 140, 16, SKIN),
             ("ellipse", 452, 138, 16, 15, SKIN),
             ("ellipse", 330, 105, 62, 72, SKIN),
             ("poly", [(272, 100), (392, 92), (378, 30), (292, 34)], HAIR),
             ("ellipse", 356, 112, 9, 14, (40, 28, 40, 255)),
             ("ellipse", 359, 107, 3, 5, WHITE),
             ("ellipse", 382, 138, 13, 7, (255, 165, 175, 200))]
          + ribbon(318, 42))
    # Feet POV shoe
    paint(A / "foot.png", 300, 340,
          [("rect", 118, 0, 182, 150, SKIN),
           ("rect", 112, 128, 188, 172, WHITE),
           ("poly", [(105, 165), (198, 165), (232, 300), (70, 300)], SHOE),
           ("ellipse", 150, 298, 84, 30, (90, 52, 32, 255)),
           ("capsule", 112, 215, 192, 215, 7, WHITE),
           ("capsule", 108, 248, 198, 248, 7, WHITE)])
    # ---- environment sprites ----
    paint(A / "tree.png", 220, 380,
          [("rect", 96, 240, 124, 380, (110, 75, 45, 255)),
           ("ellipse", 110, 140, 95, 120, (38, 130, 62, 255)),
           ("ellipse", 70, 100, 55, 70, (58, 160, 80, 255)),
           ("ellipse", 155, 105, 52, 66, (48, 148, 72, 255))])
    paint(A / "cloud.png", 420, 180,
          [("ellipse", 210, 105, 150, 52, (255, 255, 255, 235)),
           ("ellipse", 140, 82, 85, 46, (255, 255, 255, 235)),
           ("ellipse", 285, 78, 95, 50, (255, 255, 255, 235))])
    paint(A / "house.png", 300, 260,
          [("rect", 55, 120, 245, 260, (245, 228, 200, 255)),
           ("poly", [(30, 125), (150, 35), (270, 125)], (190, 80, 60, 255)),
           ("rect", 128, 185, 172, 260, (120, 80, 50, 255)),
           ("rect", 78, 150, 112, 188, (140, 200, 240, 255)),
           ("rect", 192, 150, 226, 188, (140, 200, 240, 255))])
    paint(A / "grass.png", 300, 160,
          [("capsule", 60, 160, 35, 40, 9, (46, 150, 70, 255)),
           ("capsule", 110, 160, 105, 25, 9, (62, 175, 85, 255)),
           ("capsule", 165, 160, 185, 45, 9, (46, 150, 70, 255)),
           ("capsule", 225, 160, 255, 60, 9, (72, 190, 95, 255)),
           ("ellipse", 105, 30, 13, 13, (255, 170, 205, 255)),
           ("ellipse", 255, 62, 11, 11, (255, 225, 130, 255))])
    # ---- backgrounds 960x540 ----
    def sky_bg(top, bot):
        def bg(x, y):
            u = y / 540
            return tuple(int(top[i] + (bot[i] - top[i]) * u)
                         for i in range(3)) + (255,)
        return bg
    clouds = [("ellipse", 180, 95, 130, 34, (255, 255, 255, 220)),
              ("ellipse", 720, 70, 160, 38, (255, 255, 255, 220)),
              ("ellipse", 520, 140, 105, 28, (255, 255, 255, 200)),
              ("ellipse", 845, 105, 52, 52, (255, 226, 120, 255))]
    paint(A / "bg_sky.png", 960, 540, clouds,
          sky_bg((70, 150, 240), (205, 238, 255)))
    forest = clouds + [
        ("poly", [(0, 400), (240, 215), (480, 400)], (90, 140, 165, 255)),
        ("poly", [(380, 400), (650, 190), (920, 400)], (75, 128, 155, 255)),
        ("rect", 0, 385, 960, 540, (74, 160, 84, 255)),
        ("poly", [(415, 540), (470, 400), (505, 400), (590, 540)],
         (232, 205, 160, 255))]
    for tx in (60, 180, 300, 660, 790, 895):
        forest += [("rect", tx - 7, 330, tx + 7, 430, (110, 75, 45, 255)),
                   ("ellipse", tx, 285, 62, 78, (40, 135, 66, 255))]
    paint(A / "bg_forest.png", 960, 540, forest,
          sky_bg((92, 168, 242), (214, 242, 255)))
    village = [("rect", 0, 0, 960, 540, (96, 175, 92, 255)),
               ("poly", [(0, 0), (430, 0), (300, 270), (0, 330)],
                (140, 205, 105, 255)),
               ("poly", [(560, 0), (960, 0), (960, 240), (640, 300)],
                (240, 215, 120, 255)),
               ("poly", [(0, 400), (960, 330), (960, 540), (0, 540)],
                (82, 168, 88, 255)),
               ("capsule", -20, 470, 980, 380, 26, (110, 195, 245, 255)),
               ("capsule", 120, -20, 520, 560, 20, (238, 222, 185, 255)),
               ("capsule", -20, 250, 980, 300, 16, (238, 222, 185, 255))]
    seed = 777
    for _ in range(26):
        seed = (seed * 1103515245 + 12345) % 2 ** 31; hx = 40 + seed % 880
        seed = (seed * 1103515245 + 12345) % 2 ** 31; hy = 60 + seed % 400
        village += [("rect", hx, hy, hx + 44, hy + 32, (248, 232, 205, 255)),
                    ("poly", [(hx - 5, hy), (hx + 22, hy - 20),
                              (hx + 49, hy)], (195, 85, 62, 255))]
    paint(A / "bg_village.png", 960, 540, village)
    ground = [("poly", [(330, 540), (455, 0), (540, 0), (700, 540)],
              (236, 210, 165, 255))]
    seed = 4242
    for _ in range(90):
        seed = (seed * 1103515245 + 12345) % 2 ** 31; gx = seed % 960
        seed = (seed * 1103515245 + 12345) % 2 ** 31; gy = seed % 540
        ground.append(("ellipse", gx, gy, 5, 4,
                       (255, 180, 210, 255) if seed % 3
                       else (255, 235, 150, 255)))
    paint(A / "bg_ground.png", 960, 540, ground,
          sky_bg((70, 165, 80), (46, 130, 62)))
    # ---- 5-shot movie ----
    girl_views = {"back": "assets/girl_back_body.png",
                  "front": "assets/girl_front.png",
                  "side": "assets/girl_side.png",
                  "feet": "assets/foot.png"}
    movie = {
        "title": "Anime flight — 5 shots", "output": "anime-movie.mp4",
        "quality": "high", "chunk_seconds": 15, "transition": "whip",
        "grade": "anime", "grain": 0,
        "scenes": [
            {"name": "1-back-follow", "type": "2d", "duration": 2.5,
             "background": "assets/bg_forest.png", "background_depth": 0.10,
             "depth_of_field": True, "focus_depth": 0.6,
             "camera": {"preset": "back_follow"},
             "effects": {"particles": "petals"},
             "layers": [
                 {"image": "assets/tree.png", "x": -0.42, "y": 0.12,
                  "width": 0.20, "depth": 0.30, "scroll_x": 0.05},
                 {"image": "assets/tree.png", "x": 0.44, "y": 0.18,
                  "width": 0.30, "depth": 0.92, "scroll_x": -0.10},
                 {"views": girl_views, "character": True, "width": 0.21,
                  "depth": 0.6, "motion": {"preset": "run", "speed": 1.15},
                  "keyframes": [
                      {"t": 0, "x": -0.05, "y": 0.16, "ease": "smoother"},
                      {"t": 2.5, "x": 0.05, "y": 0.10, "ease": "smoother"}],
                  "parts": [
                      {"image": "assets/leg.png", "x": -0.030, "y": 0.135,
                       "width": 0.056, "pivot": [0.5, 0],
                       "swing": {"amp": 26, "freq": 2.18, "phase": 0}},
                      {"image": "assets/leg.png", "x": 0.030, "y": 0.135,
                       "width": 0.056, "pivot": [0.5, 0],
                       "swing": {"amp": 26, "freq": 2.18, "phase": 0.5}},
                      {"image": "assets/arm.png", "x": -0.062, "y": -0.055,
                       "width": 0.056, "pivot": [0.5, 0],
                       "swing": {"amp": 20, "freq": 2.18, "phase": 0.5}},
                      {"image": "assets/arm.png", "x": 0.062, "y": -0.055,
                       "width": 0.056, "pivot": [0.5, 0], "flip_x": True,
                       "swing": {"amp": 20, "freq": 2.18, "phase": 0}}]}],
             "subtitles": [{"start": 0.3, "end": 2.3,
                            "text": "Ruko! Main aa rahi hu!"}]},
            {"name": "2-front-inverted", "type": "2d", "duration": 2.5,
             "background": "assets/bg_sky.png", "background_depth": 0.08,
             "camera": {"preset": "front_inverted"},
             "effects": {"speed_lines": 0.35, "particles": "sparkle"},
             "layers": [
                 {"image": "assets/cloud.png", "x": -0.35, "y": -0.25,
                  "width": 0.42, "depth": 0.35, "scroll_x": 0.14},
                 {"image": "assets/cloud.png", "x": 0.38, "y": 0.30,
                  "width": 0.52, "depth": 0.90, "scroll_x": -0.20},
                 {"views": girl_views, "character": True, "width": 0.24,
                  "depth": 0.6, "motion": {"preset": "fly"},
                  "keyframes": [
                      {"t": 0, "x": 0, "y": 0.05, "scale": 0.9,
                       "ease": "smoother"},
                      {"t": 2.5, "x": 0, "y": -0.02, "scale": 1.08,
                       "ease": "smoother"}]}]},
            {"name": "3-feet-pov", "type": "2d", "duration": 2.5,
             "background": "assets/bg_ground.png", "background_depth": 0.15,
             "background_scroll_x": 0.05,
             "camera": {"preset": "feet_pov"},
             "effects": {"motion_blur": True},
             "layers": [
                 {"image": "assets/grass.png", "x": -0.42, "y": -0.30,
                  "width": 0.30, "depth": 0.93, "scroll_y": 0.42},
                 {"image": "assets/grass.png", "x": 0.44, "y": -0.55,
                  "width": 0.26, "depth": 0.90, "scroll_y": 0.42},
                 {"image": "assets/grass.png", "x": -0.38, "y": -0.85,
                  "width": 0.34, "depth": 0.94, "scroll_y": 0.42},
                 {"views": girl_views, "character": True, "width": 0.27,
                  "depth": 0.65, "x": -0.17, "y": 0.30,
                  "motion": {"preset": "run", "speed": 1.3, "amp": 2.2,
                             "phase": 0}},
                 {"image": "assets/foot.png", "width": 0.27, "depth": 0.65,
                  "x": 0.17, "y": 0.30, "flip_x": True,
                  "motion": {"preset": "run", "speed": 1.3, "amp": 2.2,
                             "phase": 0.5}}]},
            {"name": "4-side-fly", "type": "2d", "duration": 2.5,
             "background": "assets/bg_sky.png", "background_depth": 0.10,
             "background_scroll_x": 0.06,
             "depth_of_field": True, "focus_depth": 0.6,
             "camera": {"preset": "side_fly"},
             "effects": {"speed_lines": 0.55, "motion_blur": True},
             "layers": [
                 {"image": "assets/cloud.png", "x": 0.30, "y": -0.28,
                  "width": 0.40, "depth": 0.30, "scroll_x": -0.22},
                 {"image": "assets/house.png", "x": 0.45, "y": 0.36,
                  "width": 0.30, "depth": 0.88, "scroll_x": -0.42},
                 {"image": "assets/tree.png", "x": -0.40, "y": 0.34,
                  "width": 0.22, "depth": 0.92, "scroll_x": -0.50},
                 {"image": "assets/house.png", "x": 1.05, "y": 0.38,
                  "width": 0.34, "depth": 0.90, "scroll_x": -0.46},
                 {"image": "assets/tree.png", "x": 0.85, "y": 0.32,
                  "width": 0.26, "depth": 0.93, "scroll_x": -0.52},
                 {"views": girl_views, "character": True, "width": 0.34,
                  "depth": 0.6, "motion": {"preset": "fly", "amp": 1.2},
                  "keyframes": [
                      {"t": 0, "x": -0.08, "y": 0.02, "ease": "smoother"},
                      {"t": 2.5, "x": 0.08, "y": -0.04,
                       "ease": "smoother"}]}]},
            {"name": "5-aerial-village", "type": "2d", "duration": 2.5,
             "background": "assets/bg_village.png",
             "background_depth": 0.06,
             "camera": {"preset": "aerial_reveal"},
             "effects": {"particles": "petals"},
             "layers": [
                 {"image": "assets/cloud.png", "x": -0.38, "y": -0.30,
                  "width": 0.55, "depth": 0.95, "blur": 6,
                  "scroll_x": 0.05},
                 {"image": "assets/cloud.png", "x": 0.42, "y": 0.34,
                  "width": 0.62, "depth": 0.97, "blur": 8,
                  "scroll_x": -0.04},
                 {"views": girl_views, "character": True, "width": 0.15,
                  "depth": 0.6, "motion": {"preset": "fly"},
                  "keyframes": [
                      {"t": 0, "x": 0, "y": 0.05, "scale": 1.15,
                       "ease": "smoother"},
                      {"t": 2.5, "x": 0.06, "y": -0.08, "scale": 0.72,
                       "ease": "smoother"}]}],
             "subtitles": [{"start": 0.8, "end": 2.4,
                            "text": "Poora gaon dikh raha hai!"}]}]}
    (d / "movie.json").write_text(json.dumps(movie, indent=1))
    print(f"Anime example written to {d}/movie.json "
          "(5 shots, 12.5s: back/front-inverted/feet-POV/side/aerial)")
    print("Try:  python movie.py render " + str(d / "movie.json"))
    print("      python movie.py assemble " + str(d / "movie.json"))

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
    sub.add_parser("example-anime").add_argument(
        "folder", nargs="?", default="example-anime")
    for name in ("plan", "next", "status", "assemble", "verify"):
        p = sub.add_parser(name); p.add_argument("project")
        if name == "assemble": p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("render"); p.add_argument("project")
    p.add_argument("--chunk", type=int)
    p.add_argument("--budget-minutes", type=float)
    args = ap.parse_args()
    if shutil.which("ffmpeg") is None: fail("ffmpeg not on PATH")
    if args.cmd == "example": return example(args.folder)
    if args.cmd == "example-anime": return example_anime(args.folder)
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
