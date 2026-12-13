"""
Grab still frames from a video, exactly like a viewer pausing at that moment.

Two ways to choose frames:
    --times 45 92.5 310   save frames at these timestamps (in seconds)
    --every 20            save one frame every 20 seconds, plus a "contact sheet"
                          (a grid of thumbnails with timestamps) to pick good frames by eye

Usage (from the repo root, with the venv active):
    python -m scripts.extract_frames --video data/videos/tears_of_steel_720p.mov --every 20
    python -m scripts.extract_frames --video data/videos/tears_of_steel_720p.mov --times 45 92.5

Frames are saved to data/frames/<video name>/<video name>_t<seconds>s.jpg
(frames that already exist are kept), the contact sheet to contact_sheet_every<N>s.jpg.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from pauseshop import config
from pauseshop.files import free_path

FRAMES_DIR = config.DATA_DIR / "frames"


def read_frame_at(capture: cv2.VideoCapture, seconds: float):
    """Seek the video to `seconds` and return that frame (BGR), or None if past the end."""
    capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = capture.read()
    return frame if ok else None


def make_contact_sheet(frames: list[np.ndarray], labels: list[str], columns: int = 6, thumb_width: int = 320) -> np.ndarray:
    """Tile small copies of the frames into one image, each labelled with its timestamp."""
    height, width = frames[0].shape[:2]
    thumb_height = int(height * thumb_width / width)
    rows = (len(frames) + columns - 1) // columns
    sheet = np.zeros((rows * thumb_height, columns * thumb_width, 3), dtype=np.uint8)

    for i, (frame, label) in enumerate(zip(frames, labels)):
        thumb = cv2.resize(frame, (thumb_width, thumb_height))
        cv2.putText(thumb, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        row, col = divmod(i, columns)
        sheet[row * thumb_height:(row + 1) * thumb_height, col * thumb_width:(col + 1) * thumb_width] = thumb
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract still frames from a video.")
    parser.add_argument("--video", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--times", type=float, nargs="+", help="timestamps in seconds")
    group.add_argument("--every", type=float, help="save one frame every N seconds")
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    print(f"{args.video.name}: {duration:.0f} s at {fps:.1f} fps")

    # Decide which timestamps to grab.
    if args.times:
        timestamps = args.times
    else:
        timestamps = list(np.arange(args.every, duration, args.every))

    out_dir = FRAMES_DIR / args.video.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_frames, labels = [], []
    for seconds in timestamps:
        frame = read_frame_at(capture, seconds)
        if frame is None:
            print(f"[skip] no frame at {seconds:.1f} s")
            continue
        out_path = out_dir / f"{args.video.stem}_t{seconds:06.1f}s.jpg"
        # A frame at the same timestamp is the same picture: keep the existing file, don't rewrite it.
        if not out_path.exists():
            cv2.imwrite(str(out_path), frame)
        saved_frames.append(frame)
        labels.append(f"{seconds:.1f}s")
    capture.release()
    print(f"{len(saved_frames)} frames in {out_dir}")

    # With --every, also build a contact sheet to choose frames at a glance.
    # free_path(): an earlier sheet with the same name is kept, the new one gets _2, _3, ...
    if args.every and saved_frames:
        sheet_path = free_path(out_dir / f"contact_sheet_every{args.every:g}s.jpg")
        cv2.imwrite(str(sheet_path), make_contact_sheet(saved_frames, labels))
        print(f"Contact sheet: {sheet_path}")


if __name__ == "__main__":
    main()
