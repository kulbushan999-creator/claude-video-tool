# Prompt for Claude — make a movie without wasting a session

Paste this in Claude (with this repo attached / cloned). One chunk per
task means a daily limit can only pause the movie, never destroy or
force redoing finished work.

```
Use the claude-video-tool repo (movie.py). I want a high-quality
animated movie. First write movie.json for my story (2D layered scenes
with sprite PNGs + camera moves, and/or 3D scenes), quality "high",
chunk_seconds 15. Generate any missing sprite/background assets.
Then run:  python movie.py plan movie.json
Then render ONLY ONE chunk:  python movie.py next movie.json
Report:    python movie.py status movie.json
Stop after that one chunk unless I say continue. Never re-render a
finished chunk. When status shows all chunks done, run assemble +
verify and attach the final MP4.
```

Next session / next day, just say: **"continue the movie"** — Claude
runs `next` again and picks up from the first unfinished chunk.
