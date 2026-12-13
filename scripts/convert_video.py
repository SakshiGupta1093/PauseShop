"""
Make a video playable in Chrome: an .mp4 with H.264 video and AAC audio, next to the original.

Browsers play H.264 + AAC in an .mp4 reliably; other containers/codecs (.mov with MP3 audio,
.mkv, ...) may not play. The original file is kept.
    - H.264 video (8-bit 4:2:0) is copied as it is: fast, no quality loss
    - any other video codec is re-encoded to H.264
    - audio is converted to AAC
    - "+faststart" puts the index at the start of the file, so the browser can start
      playing and seeking before it has loaded the whole video

Needs ffmpeg (on PATH, or MSYS2's C:\\msys64\\ucrt64\\bin).

Usage (from the repo root):
    python -m scripts.convert_video --video data/videos/tears_of_steel_720p.mov
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

# Where to look for ffmpeg/ffprobe if they are not on PATH.
EXTRA_TOOL_DIRS = [r"C:\msys64\ucrt64\bin"]


def find_tool(name: str) -> str:
    """Full path of ffmpeg or ffprobe."""
    path = shutil.which(name) or shutil.which(name, path=";".join(EXTRA_TOOL_DIRS))
    if path is None:
        raise SystemExit(f"{name} not found. Install ffmpeg and put it on PATH.")
    return path


def video_stream_info(video: Path) -> dict:
    """Codec and pixel format of the first video stream (via ffprobe)."""
    output = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,pix_fmt", "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(output)["streams"][0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a video to a browser-friendly H.264/AAC .mp4.")
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()

    output = args.video.with_suffix(".mp4")
    if output == args.video or output.exists():
        raise SystemExit(f"{output} already exists; nothing to do (existing files are never overwritten).")

    info = video_stream_info(args.video)
    if info["codec_name"] == "h264" and info["pix_fmt"] == "yuv420p":
        video_args = ["-c:v", "copy"]  # already browser-friendly: copy without re-encoding
        print(f"Video is {info['codec_name']} {info['pix_fmt']}: copying it unchanged.")
    else:
        video_args = ["-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p"]
        print(f"Video is {info['codec_name']} {info['pix_fmt']}: re-encoding to H.264 (this takes a while).")

    command = [find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-i", str(args.video),
               *video_args, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)]
    subprocess.run(command, check=True)
    print(f"-> saved {output} ({output.stat().st_size / 1e6:.0f} MB); the original is unchanged.")


if __name__ == "__main__":
    main()
