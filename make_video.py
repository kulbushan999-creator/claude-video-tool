#!/usr/bin/env python3
"""
Claude Video Tool — turn images + narration into a finished MP4 with FFmpeg.

Built for long films (10 minutes and beyond): rendering is chunked and
resumable. Scenes are rendered into cached segments, segments are joined
into ~60-second chunks, and chunks are joined into the final film. Every
finished piece is kept in a work folder next to the output, so if the
render is interrupted (crash, Ctrl-C, laptop sleep), running the exact
same command again reuses everything already done and only renders what
is missing.

Modes:

1) Multi-scene project (recommended):
     python make_video.py --project project.json [--overwrite]

   project.json:
     {
       "title": "My Film",                 // optional, shown on first scene
       "narration": "narration.mp3",       // optional continuous audio
       "output": "output.mp4",
       "width": 1920, "height": 1080, "fps": 30,
       "transition": "fade",               // "fade" or "cut"
       "transition_duration": 0.5,
       "chunk_seconds": 60,                // optional, chunk size target
       "scenes": [
         {"image": "scenes/scene1.jpg", "duration": 15, "zoom": "in"},
         {"image": "scenes/scene2.jpg", "duration": 15, "zoom": "out"}
       ]
     }
   Paths in project.json are relative to the project file's folder.
   If scene durations don't add up to the narration length, the final
   scene is extended/shortened so narration is never cut. Scenes
   without a duration split the narration time equally.
   A 10-minute film is e.g. 40 scenes x 15s (or narration of 600s).

2) Legacy single-image mode:
     python make_video.py "My Title" image.jpg audio.mp3 output.mp4 [--overwrite]
   Also chunked/resumable: a long audio file is rendered in pieces.

Useful flags:
  --chunk-seconds N   target chunk length (default 60)
  --work-dir PATH     cache folder (default "<output>.work" beside output)
  --fresh             discard the cache and render everything from scratch
  --clean             delete the cache folder after a successful render
  --overwrite         replace the output file if it already exists
  --serve             after rendering, open a browser download page
                      (ready in under 5 seconds) with a Download button
  --serve-file VIDEO  skip rendering: just serve an existing video on
                      that download page (fastest way to get a download
                      option for a video that is already made)

The output file is written atomically (rendered to a .partial file, then
renamed), so an interrupted render never leaves a corrupt "finished" MP4.
Output is never overwritten unless --overwrite (or "overwrite": true in
project.json) is given.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

TOOL_MARKER = "claude-video-tool"
MAX_JOIN_INPUTS = 16   # max inputs in one FFmpeg join (xfade chain)
JOIN_GROUP = 8         # group size when a join must be done in levels


def fail(msg):
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)


def fmt_time(seconds):
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def probe_duration(path):
    """Return media duration in seconds via ffprobe, or None."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return float(out)
    except (subprocess.CalledProcessError, ValueError, OSError):
        return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def run_ffmpeg(args, what):
    """Run FFmpeg; on Ctrl-C, stop the child cleanly and re-raise."""
    print(f"  {what} ...", flush=True)
    proc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error"] + args,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        _, stderr = proc.communicate()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    if proc.returncode != 0:
        fail(f"FFmpeg failed while {what}:\n{(stderr or '').strip()[-2000:]}")


def partial_path(path):
    return Path(str(path) + ".partial.mp4")


def atomic_finish(partial, final):
    partial.replace(final)


# --------------------------------------------------------------------------
# Resume cache: a work folder with state.json recording every finished
# piece (scene segment, scene piece, chunk, intermediate join) together
# with a fingerprint of everything that determined its content. A piece
# is reused only if the fingerprint still matches AND the file on disk
# probes to the expected duration.
# --------------------------------------------------------------------------

class WorkCache:
    def __init__(self, work_dir):
        self.dir = Path(work_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = {"tool": TOOL_MARKER, "entries": {}}
        if self.state_path.is_file():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if loaded.get("tool") == TOOL_MARKER:
                    self.state = loaded
            except (OSError, json.JSONDecodeError):
                pass  # corrupt state: start fresh, pieces re-render

    def save(self):
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def lookup(self, key, fp, path, expected_duration, fps):
        entry = self.state["entries"].get(key)
        if not entry or entry.get("fingerprint") != fp:
            return False
        if not path.is_file() or path.stat().st_size == 0:
            return False
        dur = probe_duration(path)
        tolerance = max(0.3, 3.0 / fps)
        return dur is not None and abs(dur - expected_duration) <= tolerance

    def record(self, key, fp, path, duration):
        self.state["entries"][key] = {
            "fingerprint": fp,
            "file": path.name,
            "duration": duration,
            "size": path.stat().st_size if path.exists() else 0,
        }
        self.save()

    def forget(self, key):
        if self.state["entries"].pop(key, None) is not None:
            self.save()


def safe_clear_work(work_dir):
    """Delete a work folder, but only if it is recognisably ours."""
    work_dir = Path(work_dir)
    if not work_dir.exists():
        return
    state_path = work_dir / "state.json"
    ours = work_dir.name.endswith(".work")
    if state_path.is_file():
        try:
            ours = ours or json.loads(
                state_path.read_text(encoding="utf-8")).get("tool") == TOOL_MARKER
        except (OSError, json.JSONDecodeError):
            pass
    if not ours:
        fail(f"refusing to delete {work_dir}: it does not look like a "
             f"{TOOL_MARKER} work folder (no marker state.json).")
    shutil.rmtree(work_dir)


# --------------------------------------------------------------------------
# Scene rendering (with piece-splitting for very long scenes)
# --------------------------------------------------------------------------

def zoom_expression(zoom, frame_offset, total_frames):
    denom = max(total_frames - 1, 1)
    if zoom == "in":
        return f"1+0.15*(on+{frame_offset})/{denom}"
    if zoom == "out":
        return f"1.15-0.15*(on+{frame_offset})/{denom}"
    return "1.0"


def filter_escape_path(path):
    return (str(path).replace("\\", "/")
            .replace(":", "\\:").replace("'", "\\'"))


def render_piece(scene, piece_path, width, height, fps,
                 frame_offset, piece_frames, total_frames, title_text=None):
    """Render one piece of a scene (image + Ken Burns zoom), silent MP4."""
    # Upscale first so zoompan moves smoothly instead of jittering.
    vf = (
        f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase,"
        f"crop={width * 2}:{height * 2},"
        f"zoompan=z='{zoom_expression(scene['zoom'], frame_offset, total_frames)}'"
        f":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={piece_frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )
    if title_text:
        # textfile + expansion=none: apostrophes, % and colons in the
        # title are shown literally instead of breaking drawtext.
        title_file = piece_path.with_suffix(".title.txt")
        title_file.write_text(title_text, encoding="utf-8")
        # Fit the whole title across the frame, whatever the resolution.
        fit = int(width * 0.92 / (0.55 * max(len(title_text), 1)))
        fontsize = max(16, min(max(28, height // 17), fit))
        vf += (
            f",drawtext=textfile='{filter_escape_path(title_file)}'"
            f":expansion=none:fontsize={fontsize}"
            f":fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=18"
            f":x=(w-text_w)/2:y=h-text_h-{max(24, height // 18)}"
        )
    partial = partial_path(piece_path)
    run_ffmpeg(
        ["-y", "-i", str(scene["image"]), "-vf", vf,
         "-frames:v", str(piece_frames), "-r", str(fps),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-an", str(partial)],
        f"rendering scene {scene['index'] + 1}"
        + (f" piece at {fmt_time(frame_offset / fps)}"
           if total_frames > piece_frames else ""),
    )
    atomic_finish(partial, piece_path)


def concat_copy(files, out_path, what, total_duration=None, audio_path=None):
    """Join same-codec MP4s without re-encoding (hard cuts / pieces)."""
    list_file = out_path.with_suffix(".concat.txt")
    list_file.write_text(
        "".join("file '%s'\n" % str(f).replace("'", "'\\''") for f in files),
        encoding="utf-8")
    partial = partial_path(out_path)
    args = ["-y", "-f", "concat", "-safe", "0", "-i", str(list_file)]
    if audio_path:
        args += ["-i", str(audio_path),
                 "-map", "0:v", "-map", "1:a",
                 "-c:a", "aac", "-b:a", "192k"]
    else:
        args += ["-map", "0:v", "-an"]
    args += ["-c:v", "copy"]
    if total_duration:
        args += ["-t", f"{total_duration:.3f}"]
    args += ["-movflags", "+faststart", str(partial)]
    run_ffmpeg(args, what)
    atomic_finish(partial, out_path)
    list_file.unlink(missing_ok=True)


def render_scene_cached(scene, cache, width, height, fps, chunk_seconds,
                        title_text=None):
    """Render (or reuse) one scene segment. Long scenes are split into
    chunk-sized pieces, each cached separately, so even a single
    10-minute scene resumes instead of restarting."""
    seg = cache.dir / f"scene{scene['index']:04d}.mp4"
    fp = scene["fingerprint"]
    expected = scene["render_duration"]
    key = f"scene:{scene['index']}"
    if cache.lookup(key, fp, seg, expected, fps):
        print(f"  scene {scene['index'] + 1}: cached, skipping", flush=True)
        return seg

    total_frames = max(1, round(expected * fps))
    chunk_frames = max(fps, round(chunk_seconds * fps))
    piece_starts = list(range(0, total_frames, chunk_frames))
    if len(piece_starts) == 1:
        render_piece(scene, seg, width, height, fps, 0,
                     total_frames, total_frames, title_text)
    else:
        pieces = []
        for n, start in enumerate(piece_starts):
            frames = min(chunk_frames, total_frames - start)
            piece = cache.dir / f"scene{scene['index']:04d}_piece{n:03d}.mp4"
            pkey = f"piece:{scene['index']}:{n}"
            pfp = fingerprint([fp, start, frames])
            if cache.lookup(pkey, pfp, piece, frames / fps, fps):
                print(f"  scene {scene['index'] + 1} piece {n + 1}/"
                      f"{len(piece_starts)}: cached, skipping", flush=True)
            else:
                render_piece(scene, piece, width, height, fps, start,
                             frames, total_frames, title_text)
                cache.record(pkey, pfp, piece, frames / fps)
            pieces.append((piece, pkey))
        concat_copy([p for p, _ in pieces], seg,
                    f"joining pieces of scene {scene['index'] + 1}",
                    total_duration=expected)
        # Segment is complete; pieces are redundant now. Drop them to
        # keep the work folder small (resume granularity becomes the
        # finished segment/chunk from here on).
        for piece, pkey in pieces:
            piece.unlink(missing_ok=True)
            cache.forget(pkey)
    cache.record(key, fp, seg, expected)
    return seg


# --------------------------------------------------------------------------
# Joining items (segments -> chunk, chunks -> film) with fades or cuts.
# An "item" is {path, duration, fingerprint, tail}: duration is its
# effective timeline length; tail=True means the file actually contains
# transition_duration extra seconds at the end, which the cross-fade
# into the next item consumes. This keeps the total duration exact.
# --------------------------------------------------------------------------

def join_items(items, out_path, td, fps, what, audio_path=None):
    total = sum(it["duration"] for it in items)
    expected = total + (td if items[-1]["tail"] else 0.0)

    if len(items) == 1 and not audio_path:
        partial = partial_path(out_path)
        shutil.copyfile(items[0]["path"], partial)
        atomic_finish(partial, out_path)
        return expected

    if td <= 0 or len(items) == 1:
        concat_copy([it["path"] for it in items], out_path, what,
                    total_duration=expected, audio_path=audio_path)
        return expected

    inputs = []
    for it in items:
        inputs += ["-i", str(it["path"])]
    if audio_path:
        inputs += ["-i", str(audio_path)]
        audio_map = ["-map", f"{len(items)}:a", "-c:a", "aac", "-b:a", "192k"]
    else:
        audio_map = ["-an"]

    filters, label, offset = [], "0:v", 0.0
    for i in range(1, len(items)):
        offset += items[i - 1]["duration"]
        out_label = "vout" if i == len(items) - 1 else f"v{i}"
        filters.append(
            f"[{label}][{i}:v]xfade=transition=fade"
            f":duration={td}:offset={offset:.3f}[{out_label}]")
        label = out_label
    partial = partial_path(out_path)
    run_ffmpeg(
        inputs + ["-filter_complex", ";".join(filters),
                  "-map", "[vout]"] + audio_map + [
                  "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                  "-r", str(fps), "-t", f"{expected:.3f}",
                  "-movflags", "+faststart", "-y", str(partial)],
        what)
    atomic_finish(partial, out_path)
    return expected


def join_cached(items, cache, key, out_path, td, fps, what):
    """join_items with resume caching (used for chunks and join levels)."""
    fp = fingerprint([[it["fingerprint"], round(it["duration"], 3), it["tail"]]
                      for it in items] + [td, fps])
    expected = sum(it["duration"] for it in items) + \
        (td if items[-1]["tail"] else 0.0)
    if cache.lookup(key, fp, out_path, expected, fps):
        print(f"  {what}: cached, skipping", flush=True)
    else:
        join_items(items, out_path, td, fps, what)
        cache.record(key, fp, out_path, expected)
    return {"path": out_path,
            "duration": sum(it["duration"] for it in items),
            "fingerprint": fp,
            "tail": items[-1]["tail"]}


def join_tree(items, cache, td, fps, final_path, audio_path=None):
    """Join any number of items. With fades, a single xfade chain over
    hundreds of inputs would be one huge filter graph; instead join in
    cached levels of JOIN_GROUP, so a 10-minute (or 60-minute) film
    joins as a handful of small, resumable steps."""
    level = 0
    while td > 0 and len(items) > MAX_JOIN_INPUTS:
        grouped = []
        for g in range(0, len(items), JOIN_GROUP):
            group = items[g:g + JOIN_GROUP]
            out = cache.dir / f"join_L{level}_{g // JOIN_GROUP:03d}.mp4"
            grouped.append(join_cached(
                group, cache, f"join:{level}:{g // JOIN_GROUP}", out,
                td, fps,
                f"joining group {g // JOIN_GROUP + 1} (level {level + 1})"))
        items = grouped
        level += 1
    join_items(items, final_path, td, fps,
               "joining chunks" + (" + narration" if audio_path else ""),
               audio_path=audio_path)


# --------------------------------------------------------------------------
# Project planning
# --------------------------------------------------------------------------

def plan_scenes(project, base):
    scenes = project.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        fail("project.json needs a non-empty 'scenes' list.")

    narration = project.get("narration")
    narration_path = (base / narration) if narration else None
    if narration_path and not narration_path.is_file():
        fail(f"narration file not found: {narration_path}")
    narration_dur = probe_duration(narration_path) if narration_path else None
    if narration_path and not narration_dur:
        fail(f"could not read narration duration: {narration_path}")

    planned = []
    for i, scene in enumerate(scenes):
        if not isinstance(scene, dict) or "image" not in scene:
            fail(f"scene {i + 1} needs an 'image'.")
        image = base / scene["image"]
        if not image.is_file():
            fail(f"scene {i + 1} image not found: {image}")
        duration = scene.get("duration")
        if duration is not None:
            try:
                duration = float(duration)
            except (TypeError, ValueError):
                fail(f"scene {i + 1} duration is not a number: {scene['duration']!r}")
            if duration <= 0:
                fail(f"scene {i + 1} duration must be > 0, got {duration}.")
        zoom = str(scene.get("zoom", "in")).lower()
        if zoom not in ("in", "out", "none"):
            fail(f"scene {i + 1} zoom must be 'in', 'out' or 'none', got {zoom!r}.")
        planned.append({"index": i, "image": image,
                        "duration": duration, "zoom": zoom})

    # Fill missing durations: split narration time, else 5s each.
    missing = [s for s in planned if s["duration"] is None]
    if missing:
        known = sum(s["duration"] for s in planned if s["duration"] is not None)
        if narration_dur:
            share = (narration_dur - known) / len(missing)
            if share <= 0:
                fail("known scene durations already exceed the narration length; "
                     "give every scene a duration or shorten them.")
        else:
            share = 5.0
        for s in missing:
            s["duration"] = share

    # Sync to narration by adjusting only the final scene.
    if narration_dur:
        diff = narration_dur - sum(s["duration"] for s in planned)
        if abs(diff) > 0.05:
            planned[-1]["duration"] += diff
            if planned[-1]["duration"] <= 0.5:
                fail("scene durations exceed narration by too much to fix on the "
                     "final scene; shorten scene durations.")
            print(f"Adjusted final scene by {diff:+.2f}s to match narration "
                  f"({narration_dur:.2f}s).")
    return planned, narration_path


def group_chunks(scenes, chunk_seconds, max_scenes_per_chunk):
    """Group scenes into chunks of about chunk_seconds each."""
    chunks, current, current_dur = [], [], 0.0
    for scene in scenes:
        current.append(scene)
        current_dur += scene["duration"]
        if current_dur >= chunk_seconds or \
                len(current) >= max_scenes_per_chunk:
            chunks.append(current)
            current, current_dur = [], 0.0
    if current:
        chunks.append(current)
    return chunks


def render_project(project, base, opts):
    width = int(project.get("width", 1920))
    height = int(project.get("height", 1080))
    fps = int(project.get("fps", 30))
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        fail("width and height must be positive even numbers (H.264).")
    if fps <= 0:
        fail("fps must be > 0.")
    transition = str(project.get("transition", "fade")).lower()
    if transition not in ("fade", "cut"):
        fail(f"transition must be 'fade' or 'cut', got {transition!r}.")
    td = float(project.get("transition_duration", 0.5))
    if td < 0:
        fail("transition_duration must be >= 0.")
    if transition == "cut":
        td = 0.0
    chunk_seconds = float(opts.chunk_seconds
                          or project.get("chunk_seconds", 60))
    if chunk_seconds <= 0:
        fail("chunk_seconds must be > 0.")
    if td and chunk_seconds <= td:
        fail("chunk_seconds must be longer than transition_duration.")
    max_scenes = int(opts.max_scenes_per_chunk
                     or project.get("max_scenes_per_chunk", 12))
    if max_scenes < 1:
        fail("max_scenes_per_chunk must be >= 1.")
    keep_intermediates = bool(project.get("keep_intermediates", False))

    output = base / project.get("output", "output.mp4")
    if output.exists() and not (opts.overwrite or project.get("overwrite")):
        fail(f"output already exists: {output} (use --overwrite to replace it)")
    output.parent.mkdir(parents=True, exist_ok=True)

    work_dir = Path(opts.work_dir or project.get("work_dir")
                    or (str(output) + ".work"))
    if not work_dir.is_absolute():
        work_dir = base / work_dir
    if opts.fresh:
        safe_clear_work(work_dir)
        print(f"Fresh start: cleared cache {work_dir}")
    cache = WorkCache(work_dir)

    scenes, narration_path = plan_scenes(project, base)
    if td and len(scenes) > 1 and td >= min(s["duration"] for s in scenes):
        fail("transition_duration must be shorter than the shortest scene.")
    total = sum(s["duration"] for s in scenes)

    # Per-scene render length + content fingerprint (image bytes included,
    # so replacing an image re-renders exactly that scene on resume).
    for scene in scenes:
        extra = td if (td and scene["index"] < len(scenes) - 1) else 0.0
        scene["render_duration"] = scene["duration"] + extra
        scene["fingerprint"] = fingerprint([
            sha256_file(scene["image"]), round(scene["render_duration"], 3),
            scene["zoom"], width, height, fps,
            project.get("title") if scene["index"] == 0 else None,
        ])

    chunks = group_chunks(scenes, chunk_seconds, max_scenes)
    print(f"{len(scenes)} scene(s), {fmt_time(total)} total "
          f"({total:.1f}s), {width}x{height} @ {fps}fps, "
          f"transition={transition}" + (f" ({td}s)" if td else "")
          + f", {len(chunks)} chunk(s) of ~{chunk_seconds:g}s")
    print(f"Cache/resume folder: {work_dir}")
    print("Interrupted? Run the same command again — finished pieces "
          "are reused.", flush=True)

    started = time.time()
    chunk_items = []
    for c, chunk_scenes in enumerate(chunks):
        chunk_path = cache.dir / f"chunk{c:03d}.mp4"
        chunk_key = f"chunk:{c}"
        chunk_fp = fingerprint(
            [[s["fingerprint"], round(s["duration"], 3)] for s in chunk_scenes]
            + [td, fps, c == len(chunks) - 1])
        chunk_dur = sum(s["duration"] for s in chunk_scenes)
        chunk_expected = chunk_dur + (td if c < len(chunks) - 1 else 0.0)

        if cache.lookup(chunk_key, chunk_fp, chunk_path,
                        chunk_expected, fps):
            print(f"Chunk {c + 1}/{len(chunks)} "
                  f"({fmt_time(chunk_dur)}): cached, skipping", flush=True)
        else:
            print(f"Chunk {c + 1}/{len(chunks)} ({fmt_time(chunk_dur)}, "
                  f"scenes {chunk_scenes[0]['index'] + 1}-"
                  f"{chunk_scenes[-1]['index'] + 1}):", flush=True)
            items = []
            for scene in chunk_scenes:
                seg = render_scene_cached(
                    scene, cache, width, height, fps, chunk_seconds,
                    title_text=project.get("title")
                    if scene["index"] == 0 else None)
                items.append({
                    "path": seg, "duration": scene["duration"],
                    "fingerprint": scene["fingerprint"],
                    "tail": scene["index"] < len(scenes) - 1 and td > 0,
                })
            join_items(items, chunk_path, td, fps,
                       f"joining chunk {c + 1}/{len(chunks)}")
            cache.record(chunk_key, chunk_fp, chunk_path, chunk_expected)
            if not keep_intermediates:
                # Chunk is safe in cache; segments are redundant. Dropping
                # them keeps a 10-minute work folder at ~1 extra copy of
                # the film instead of 2-3.
                for scene in chunk_scenes:
                    (cache.dir / f"scene{scene['index']:04d}.mp4") \
                        .unlink(missing_ok=True)
                    cache.forget(f"scene:{scene['index']}")

        chunk_items.append({
            "path": chunk_path, "duration": chunk_dur,
            "fingerprint": chunk_fp,
            "tail": c < len(chunks) - 1 and td > 0,
        })
        done_dur = sum(it["duration"] for it in chunk_items)
        elapsed = time.time() - started
        eta = ""
        if 0 < done_dur < total and elapsed > 1:
            eta = f", ETA ~{fmt_time(elapsed / done_dur * (total - done_dur))}"
        print(f"  progress: {done_dur / total * 100:.0f}% of film in "
              f"chunks, elapsed {fmt_time(elapsed)}{eta}", flush=True)

    join_tree(chunk_items, cache, td, fps, output,
              audio_path=narration_path)

    final_dur = probe_duration(output)
    print(f"Done: {output} ({fmt_time(final_dur or total)}, "
          f"{output.stat().st_size / 1e6:.1f} MB, "
          f"rendered in {fmt_time(time.time() - started)})")
    if opts.clean or project.get("keep_work") is False:
        safe_clear_work(work_dir)
        print(f"Cache folder removed: {work_dir}")
    else:
        print(f"Cache kept at {work_dir} (delete it, or rerun with "
              f"--clean, when you no longer need resume).")
    return output


def render_legacy(title, image, audio, output, opts):
    for path, what in [(image, "image"), (audio, "audio")]:
        if not Path(path).is_file():
            fail(f"{what} file not found: {path}")
    project = {
        "title": title,
        "narration": str(Path(audio).resolve()),
        "output": str(Path(output).resolve()),
        "width": 1920, "height": 1080, "fps": 30,
        "transition": "cut",
        "scenes": [{"image": str(Path(image).resolve()), "zoom": "in"}],
    }
    return render_project(project, Path.cwd(), opts)


def main():
    parser = argparse.ArgumentParser(
        description="Images + narration -> MP4, chunked and resumable "
                    "(10-minute films and longer).")
    parser.add_argument("--project", help="path to project.json (multi-scene mode)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace output if it already exists")
    parser.add_argument("--chunk-seconds", type=float, default=None,
                        help="target chunk length in seconds (default 60)")
    parser.add_argument("--max-scenes-per-chunk", type=int, default=None,
                        help="max scenes per chunk (default 12)")
    parser.add_argument("--work-dir", default=None,
                        help="cache/resume folder (default <output>.work)")
    parser.add_argument("--fresh", action="store_true",
                        help="discard cached pieces and render from scratch")
    parser.add_argument("--clean", action="store_true",
                        help="delete the cache folder after a successful render")
    parser.add_argument("--serve", action="store_true",
                        help="after rendering, open a browser download "
                             "page (ready in under 5 seconds)")
    parser.add_argument("--serve-file", metavar="VIDEO", default=None,
                        help="do not render: serve this existing video "
                             "on the browser download page")
    parser.add_argument("--serve-host", default="127.0.0.1",
                        help="download page bind address (default "
                             "127.0.0.1; 0.0.0.0 shares on home Wi-Fi "
                             "with a token link)")
    parser.add_argument("--serve-port", type=int, default=8765,
                        help="download page port (default 8765)")
    parser.add_argument("--no-open", action="store_true",
                        help="with --serve/--serve-file, print the URL "
                             "instead of auto-opening the browser")
    parser.add_argument("legacy", nargs="*",
                        help='legacy mode: "title" image audio output')
    args = parser.parse_args()

    def serve(path):
        # Imported here so rendering never depends on the server module.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from download_server import serve_file
        try:
            serve_file(path, host=args.serve_host, port=args.serve_port,
                       open_browser=not args.no_open)
        except FileNotFoundError as e:
            fail(str(e))

    try:
        if args.serve_file:
            if args.project or args.legacy:
                parser.error("use --serve-file on its own, without "
                             "--project or legacy arguments")
            serve(args.serve_file)
        elif args.project:
            if args.legacy:
                parser.error("use either --project or legacy arguments, not both")
            project_path = Path(args.project)
            try:
                project = json.loads(project_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                fail(f"could not read project file {project_path}: {e}")
            output = render_project(project,
                                    project_path.resolve().parent, args)
            if args.serve or project.get("serve"):
                serve(output)
        elif len(args.legacy) == 4:
            output = render_legacy(*args.legacy, opts=args)
            if args.serve:
                serve(output)
        else:
            parser.print_usage(sys.stderr)
            fail('give --project project.json, --serve-file video.mp4, '
                 'or: "title" image.jpg audio.mp3 output.mp4')
    except KeyboardInterrupt:
        print("\nInterrupted. Finished pieces are cached — run the same "
              "command again to resume where it stopped.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
