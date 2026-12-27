#!/usr/bin/env python3
"""Smoke test: example 2D + 3D movie, chunked, resumed, assembled.
Run: python test_movie.py   (needs ffmpeg; renders 6s at 640x360)"""
import json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).parent

def run(*args):
    r = subprocess.run([sys.executable, str(HERE / "movie.py"), *args],
                       capture_output=True, text=True)
    print(r.stdout, end="")
    assert r.returncode == 0, r.stderr
    return r.stdout

with tempfile.TemporaryDirectory() as td:
    run("example", td)
    p = Path(td) / "movie.json"
    cfg = json.loads(p.read_text())
    cfg.update(width=640, height=360, chunk_seconds=2,
               crf=20, preset="veryfast")
    for s in cfg["scenes"]:
        s["duration"] = 3
    p.write_text(json.dumps(cfg))
    out = run("plan", str(p)); assert "4 chunks" in out
    out = run("next", str(p)); assert "1/4 chunks" in out   # one task only
    run("render", str(p))
    out = run("next", str(p)); assert "All 4 chunks done" in out  # resume
    out = run("assemble", str(p)); assert "VERIFY: PASS" in out
    assert (Path(td) / "demo-movie.mp4").stat().st_size > 10_000
print("test_movie: PASS")
