"""Create a video from a still image, an audio file and a title.

Usage:
    python make_video.py "My Title" image.jpg audio.mp3 output.mp4

Requires ffmpeg on your PATH.
"""
import subprocess
import sys


def escape_drawtext(text):
    return (text.replace("\\", "\\\\")
                .replace(":", "\\:")
                .replace("'", "\\'")
                .replace("%", "\\%"))


def main():
    if len(sys.argv) != 5:
        sys.exit('Usage: python make_video.py "Title" image audio output.mp4')
    title, img, audio, out = sys.argv[1:5]
    vf = (
        "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,"
        f"drawtext=text='{escape_drawtext(title)}':fontcolor=white:fontsize=64:"
        "x=(w-text_w)/2:y=h-text_h-60:box=1:boxcolor=black@0.5:boxborderw=20"
    )
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1", "-i", img,
        "-i", audio,
        "-vf", vf,
        "-c:v", "libx264", "-tune", "stillimage",
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p", "-r", "30",
        "-shortest", out,
    ]
    subprocess.run(cmd, check=True)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
