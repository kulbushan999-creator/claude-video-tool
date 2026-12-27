# claude-video-tool

Create a video from an image, audio and a title using ffmpeg.

## Usage

```bash
python make_video.py "My Title" image.jpg audio.mp3 output.mp4
```

Requires ffmpeg on your PATH.

## Multi-scene projects

- Multi-scene projects are described in `project.json`.
- Scenes support a Ken Burns effect (slow pan and zoom over a still image).
- Scene transitions can be a fade or a hard cut.
- Narration audio is synchronised with the scenes, so each scene lasts as long as its narration.

## Long videos

- Rendering is chunked, so long videos are rendered in smaller pieces and then joined.
- Rendering is resumable: if a render is interrupted, completed chunks are kept and rendering continues from where it left off instead of starting again.
- This supports 10-minute videos.

## Testing

- Tested end to end with a 7s (7-second) video.
- Tested chunked, resumable rendering with a 600s (10-minute) video.
