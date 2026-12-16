"""
Phase 6, step 1: choose the held-out TEST frames for the evaluation.

The test frames must not overlap the 19 tuning frames (eval/tuning_frames.txt). The rules are
fixed here, before any result on these frames is looked at:
    - one frame per shot (shots found with ffmpeg's scene-change detection), so no two test
      frames are near-copies of each other: of the frames sampled every 2 s, the one closest to
      the middle of the shot (shots too short to contain a sample use their middle frame)
    - a person is clearly visible: the PERSON model finds someone covering >= 3% of the frame
    - not near tuning: skip every shot that contains a tuning frame, and anything within 5 s of one
    - not in the end credits
    - then, by eye (column torso_visible): at least one person's torso is visible and in focus
Only the person model runs here: no clothing detection, no search.

Three modes:
    python -m scripts.pick_eval_frames                  find the candidates, save their frames, write
                                                        eval/eval_frame_candidates.csv + contact sheets
    python -m scripts.pick_eval_frames --mark           redraw the contact sheets with the torso_visible
                                                        marks filled into the CSV (green = yes, red = no)
    python -m scripts.pick_eval_frames --freeze 50      write eval/eval_frames.txt: the candidates marked
                                                        "yes" (a random 50 of them, fixed seed, if more pass).
                                                        Refuses to overwrite an existing eval_frames.txt.
"""
import argparse
import random
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pauseshop import config
from pauseshop.files import free_path
from scripts.convert_video import find_tool
from scripts.extract_frames import FRAMES_DIR, read_frame_at

VIDEO = config.VIDEOS_DIR / "tears_of_steel_720p.mov"   # the tuning frames were taken from this file
TUNING_LIST = config.ROOT_DIR / "eval" / "tuning_frames.txt"
CANDIDATES_CSV = config.ROOT_DIR / "eval" / "eval_frame_candidates.csv"
EVAL_FRAMES = config.ROOT_DIR / "eval" / "eval_frames.txt"
SHEETS_DIR = config.OUTPUTS_DIR / "phase6"

SAMPLE_EVERY = 2.0          # look at one frame every 2 s (at 1, 3, 5, ... s)
MIN_PERSON_SHARE = 0.03     # "clearly visible": a person mask covering at least 3% of the frame
TUNING_WINDOW = 5.0         # seconds around each tuning frame that are left out
SCENE_THRESHOLD = 0.3       # ffmpeg scene-change score that counts as a cut
CREDITS = (588.0, 709.5)    # end credits (exact cuts); the short scene after them is part of the film
# Frames whose full pipeline results I looked at in Phase 5 (sweep + credits check). Their shots stay
# candidates (user decision), but are flagged so the report can mention them.
PHASE5_SEEN_TIMES = [80, 160, 190, 220, 250, 320, 380, 400, 430, 500, 540, 560, 570, 612, 720, 730]
FREEZE_SEED = 5330          # random seed for the draw, if more frames pass than are needed


def shot_cuts(video: Path) -> list[float]:
    """Times (s) where a new shot starts, from ffmpeg's scene detection. Cached next to the frames."""
    cache = FRAMES_DIR / video.stem / "shot_cuts.txt"
    if cache.exists():
        return [float(x) for x in cache.read_text().split()]
    print("Finding shot cuts with ffmpeg (about a minute) ...")
    command = [find_tool("ffmpeg"), "-hide_banner", "-i", str(video), "-an",
               "-vf", f"select='gt(scene,{SCENE_THRESHOLD})',showinfo", "-f", "null", "-"]
    log = subprocess.run(command, capture_output=True, text=True, errors="replace").stderr
    cuts = sorted(float(t) for t in re.findall(r"pts_time:([0-9.]+)", log))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(f"{t:.3f}" for t in cuts))
    return cuts


def tuning_times() -> list[float]:
    """Timestamps of the tuning frames taken from the video (zidane.jpg is not from the video)."""
    return [float(m.group(1)) for m in re.finditer(r"_t([0-9.]+)s\.jpg", TUNING_LIST.read_text())]


def frame_path(seconds: float) -> Path:
    """Same naming as scripts/extract_frames.py."""
    return FRAMES_DIR / VIDEO.stem / f"{VIDEO.stem}_t{seconds:06.1f}s.jpg"


def find_candidates() -> pd.DataFrame:
    from pauseshop.detection import PersonSegmenter   # loads torch: only needed in this mode

    cuts = np.array(shot_cuts(VIDEO))
    shot_of = lambda t: int(np.searchsorted(cuts, t, side="right"))   # shot number of time t
    shot_bounds = lambda s: (float(cuts[s - 1]) if s > 0 else 0.0, float(cuts[s]) if s < len(cuts) else duration)
    tuning = tuning_times()
    tuning_shots = {shot_of(t) for t in tuning}

    capture = cv2.VideoCapture(str(VIDEO))
    duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
    people = PersonSegmenter()
    print(f"{len(cuts) + 1} shots; checking a frame every {SAMPLE_EVERY:g} s for people ...")

    samples = []
    for t in np.arange(SAMPLE_EVERY / 2, duration, SAMPLE_EVERY):
        t = float(t)
        shot = shot_of(t)
        excluded = (shot in tuning_shots or min(abs(t - x) for x in tuning) <= TUNING_WINDOW
                    or CREDITS[0] <= t < CREDITS[1])
        if excluded:
            continue
        frame = read_frame_at(capture, t)
        if frame is None:
            continue
        masks = people.segment(frame)
        largest = max((m.mean() for m in masks), default=0.0)
        if largest >= MIN_PERSON_SHARE:
            samples.append({"time": t, "shot": shot, "people": len(masks), "largest_person_pct": round(100 * largest, 1)})

    # Shots shorter than the sampling step can fall between two samples. For every allowed shot
    # without a qualifying sample, also look at the middle of the shot.
    found = {s["shot"] for s in samples}
    for shot in range(len(cuts) + 1):
        start, end = shot_bounds(shot)
        t = round((start + end) / 2, 1)
        if (shot in found or shot in tuning_shots or min(abs(t - x) for x in tuning) <= TUNING_WINDOW
                or CREDITS[0] <= t < CREDITS[1]):
            continue
        frame = read_frame_at(capture, t)
        masks = people.segment(frame) if frame is not None else []
        largest = max((m.mean() for m in masks), default=0.0)
        if largest >= MIN_PERSON_SHARE:
            samples.append({"time": t, "shot": shot, "people": len(masks), "largest_person_pct": round(100 * largest, 1)})

    # One frame per shot: the qualifying sample closest to the middle of the shot.
    rows = []
    for shot, group in pd.DataFrame(samples).groupby("shot"):
        start, end = shot_bounds(shot)
        best = group.iloc[(group["time"] - (start + end) / 2).abs().argmin()]
        rows.append({"shot": shot, "shot_start": round(start, 2), "shot_end": round(end, 2),
                     "time": best["time"], "people": int(best["people"]),
                     "largest_person_pct": best["largest_person_pct"],
                     "phase5_seen": "yes" if any(start <= x < end for x in PHASE5_SEEN_TIMES) else ""})
    candidates = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    candidates.insert(0, "candidate", [f"C{i:02d}" for i in range(1, len(candidates) + 1)])

    # Save each candidate frame like extract_frames.py does (an existing file is kept as it is).
    for t in candidates["time"]:
        path = frame_path(t)
        if not path.exists():
            cv2.imwrite(str(path), read_frame_at(capture, t))
    capture.release()
    candidates["frame"] = [frame_path(t).relative_to(config.ROOT_DIR).as_posix() for t in candidates["time"]]
    candidates["torso_visible"] = ""     # filled in by eye: yes / no
    candidates["note"] = ""
    return candidates


def save_contact_sheets(candidates: pd.DataFrame, per_sheet: int = 24, columns: int = 4, thumb_width: int = 400) -> None:
    """Numbered thumbnails of the candidate frames; with marks, a green (yes) or red (no) border."""
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(candidates), per_sheet):
        chunk = candidates.iloc[start:start + per_sheet]
        tiles = []
        for row in chunk.itertuples():
            frame = cv2.imread(str(config.ROOT_DIR / row.frame))
            thumb = cv2.resize(frame, (thumb_width, int(frame.shape[0] * thumb_width / frame.shape[1])))
            mark = str(row.torso_visible).strip().lower()
            if mark in ("yes", "no"):
                colour = (0, 200, 0) if mark == "yes" else (0, 0, 230)
                cv2.rectangle(thumb, (0, 0), (thumb.shape[1] - 1, thumb.shape[0] - 1), colour, 8)
            label = f"{row.candidate} {row.time:.0f}s" + (f" {mark.upper()}" if mark in ("yes", "no") else "")
            cv2.putText(thumb, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(thumb, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(thumb)
        while len(tiles) % columns:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
        path = free_path(SHEETS_DIR / f"eval_candidates_sheet{start // per_sheet + 1}.jpg")
        cv2.imwrite(str(path), sheet)
        print(f"-> {path}")


def freeze(count: int) -> None:
    """Write eval/eval_frames.txt from the candidates marked torso_visible = yes."""
    if EVAL_FRAMES.exists():
        raise SystemExit(f"{EVAL_FRAMES} already exists: the test frames are frozen. Not overwriting it.")
    candidates = pd.read_csv(CANDIDATES_CSV, dtype=str).fillna("")
    passing = candidates[candidates["torso_visible"].str.strip().str.lower() == "yes"]
    chosen = passing
    if len(passing) > count:
        chosen = passing.loc[sorted(random.Random(FREEZE_SEED).sample(list(passing.index), count))]
    header = ("# TEST FRAMES for the Phase 6 evaluation, frozen before any result on them was looked at.\n"
              f"# Chosen by scripts/pick_eval_frames.py: {len(chosen)} of {len(passing)} candidates that passed the\n"
              "# rules (one per shot, person >= 3% of frame, no tuning shot or +-5 s of a tuning frame, no credits,\n"
              f"# torso visible by eye); random draw with seed {FREEZE_SEED} if more passed. Never tune on these.\n")
    if len(passing) < count:
        header += (f"# Planned up to {count} frames; only {len(passing)} candidates passed the rules (mostly the torso\n"
                   "# rule: the film is full of face close-ups), so all of them are used.\n")
    EVAL_FRAMES.write_text(header + "\n".join(chosen["frame"]) + "\n")
    print(f"-> {EVAL_FRAMES}: {len(chosen)} frames")


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose held-out test frames for Phase 6.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mark", action="store_true", help="redraw the contact sheets with the marks from the CSV")
    mode.add_argument("--freeze", type=int, metavar="N", help="write eval/eval_frames.txt with up to N frames")
    args = parser.parse_args()

    if args.freeze:
        freeze(args.freeze)
    elif args.mark:
        save_contact_sheets(pd.read_csv(CANDIDATES_CSV, dtype={"torso_visible": str, "note": str}).fillna(""))
    else:
        candidates = find_candidates()
        out = free_path(CANDIDATES_CSV)
        candidates.to_csv(out, index=False)
        print(f"-> {out}: {len(candidates)} candidate shots "
              f"({(candidates['phase5_seen'] == 'yes').sum()} contain a frame seen in Phase 5)")
        save_contact_sheets(candidates)


if __name__ == "__main__":
    main()
