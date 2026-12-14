"""
Phase 6: how long does one pause take? Time per pipeline step, by number of garments, plus cold start.

Runs the full pipeline (pauseshop/pipeline.py, the same code the web server runs) on a set of frames,
several times each, after warming the models up, and reports the median time of every step:
    detection, person_segmentation, cutouts, clip_embedding, description, search  (+ total)
grouped by how many garments were searched in the frame (CLIP, description and search run once per
searched garment; skipped garments cost only detection and cut-out time).

Frames: the video frames in data/frames/tears_of_steel_720p/ taken every 10 s (19 tuning frames among them)
plus data/test_images/*.jpg, EXCEPT any frame inside a test-frame candidate shot
(eval/eval_frame_candidates.csv): nothing is tuned on speed, but the test frames stay untouched until
they are frozen. Frames are run round-robin (all frames once, then again, ...), so no frame benefits
from being repeated right away.

Cold start: a fresh Python process is started (python -m scripts.eval_speed --cold-start-child) and timed
until the models are loaded and warmed up, as when the web server starts.

Usage (from the repo root; close heavy apps first, the laptop has 7.8 GB RAM):
    python -m scripts.eval_speed                     # full benchmark: 3 runs per frame + 3 cold starts
    python -m scripts.eval_speed --quick             # 5 frames, 1 run, no cold start (test the script)
Outputs (never overwriting) in reports/figures/ (--quick: outputs/phase6/):
    latency_runs.csv, latency_summary.csv, latency_cold_start.csv, latency_by_step.png, latency_conditions.txt
"""
import time
START = time.perf_counter()   # first thing: the cold-start child measures its imports from here

import argparse
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pauseshop import config
from pauseshop.files import free_path

STEPS = ["detection", "person_segmentation", "cutouts", "clip_embedding", "description", "search"]
FRAMES_DIR = config.DATA_DIR / "frames" / "tears_of_steel_720p"
CANDIDATES_CSV = config.ROOT_DIR / "eval" / "eval_frame_candidates.csv"


def free_ram_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2**30


def benchmark_frames() -> list[Path]:
    """10-second video frames + test images, minus everything inside a test-frame candidate shot."""
    candidates = pd.read_csv(CANDIDATES_CSV)
    def in_candidate_shot(seconds: float) -> bool:
        return bool(((candidates.shot_start <= seconds) & (seconds < candidates.shot_end)).any())
    frames = []
    for path in sorted(FRAMES_DIR.glob("tears_of_steel_720p_t*.jpg")):
        seconds = float(re.search(r"_t([0-9.]+)s", path.name).group(1))
        if seconds % 10 == 0 and not in_candidate_shot(seconds):
            frames.append(path)
    return sorted(config.TEST_IMAGES_DIR.glob("*.jpg")) + frames


def cold_start_child() -> None:
    """Load everything like the web server does, then print how long each part took."""
    import cv2
    from pauseshop.pipeline import PauseShopPipeline
    imported = time.perf_counter()
    pipeline = PauseShopPipeline()
    loaded = time.perf_counter()
    pipeline.analyze(cv2.imread(str(config.WARMUP_IMAGE)))
    warmed = time.perf_counter()
    print(f"COLD imports={imported - START:.2f} load={loaded - imported:.2f} warmup={warmed - loaded:.2f}", flush=True)


def measure_cold_starts(count: int) -> pd.DataFrame:
    rows = []
    for i in range(1, count + 1):
        began = time.perf_counter()
        child = subprocess.run([sys.executable, "-m", "scripts.eval_speed", "--cold-start-child"],
                               capture_output=True, text=True, cwd=config.ROOT_DIR,
                               env={**os.environ, "HF_HUB_OFFLINE": "1", "YOLO_OFFLINE": "1"})
        wall = time.perf_counter() - began
        match = re.search(r"COLD imports=([0-9.]+) load=([0-9.]+) warmup=([0-9.]+)", child.stdout)
        if match is None:
            print(f"  cold start {i} failed:\n{child.stderr[-2000:]}")
            continue
        imports, load, warmup = (float(x) for x in match.groups())
        rows.append({"run": i, "wall_s": round(wall, 2), "imports_s": imports, "model_loading_s": load,
                     "warmup_s": warmup, "free_ram_gb_after": round(free_ram_gb(), 2)})
        print(f"  cold start {i}: {wall:.1f} s (imports {imports:.1f}, loading {load:.1f}, warm-up {warmup:.1f})")
    return pd.DataFrame(rows)


def save_figure(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{g}\n({n} runs)" for g, n in zip(summary["searched_garments"], summary["runs"])]
    x = np.arange(len(summary))
    bottom = np.zeros(len(summary))
    colours = ["#4c78a8", "#72b7b2", "#54a24b", "#f58518", "#e45756", "#b279a2"]
    for step, colour in zip(STEPS, colours):
        values = summary[f"{step}_median_s"].to_numpy()
        ax.bar(x, values, bottom=bottom, color=colour, label=step.replace("_", " "))
        bottom += values
    ax.errorbar(x, summary["total_median_s"], yerr=[summary["total_median_s"] - summary["total_p25_s"],
                summary["total_p75_s"] - summary["total_median_s"]], fmt="ko", ms=4, capsize=4,
                label="total (median, IQR)")
    ax.axhspan(1, 3, color="grey", alpha=0.12, label="target 1-3 s")
    ax.set_xticks(x, labels)
    ax.set_xlabel("garments searched in the frame")
    ax.set_ylabel("seconds per pause (median)")
    ax.set_title("Time per pause by pipeline step (CPU only)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Time the PauseShop pipeline per step.")
    parser.add_argument("--runs", type=int, default=3, help="runs per frame")
    parser.add_argument("--cold-starts", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="5 frames, 1 run, no cold start")
    parser.add_argument("--cold-start-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cold_start_child:
        cold_start_child()
        return

    import cv2
    import torch
    from pauseshop.pipeline import PauseShopPipeline

    frames = benchmark_frames()
    runs = args.runs
    if args.quick:
        frames, runs, args.cold_starts = frames[:5], 1, 0
    out_dir = config.OUTPUTS_DIR / "phase6" if args.quick else config.ROOT_DIR / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    conditions = [f"date: {time.strftime('%Y-%m-%d %H:%M')}",
                  f"machine: {platform.platform()}, {platform.processor()}, {os.cpu_count()} logical CPUs",
                  f"torch {torch.__version__}, {torch.get_num_threads()} threads, CPU only",
                  f"free RAM at start: {free_ram_gb():.2f} GB"]

    # Cold starts first, while nothing else is loaded in this process.
    cold = measure_cold_starts(args.cold_starts) if args.cold_starts else pd.DataFrame()

    pipeline = PauseShopPipeline()
    pipeline.analyze(cv2.imread(str(config.WARMUP_IMAGE)))            # warm-up, as the server does
    images = {path: cv2.imread(str(path)) for path in frames}
    conditions.append(f"free RAM after loading the models: {free_ram_gb():.2f} GB")
    print(f"Timing {len(frames)} frames x {runs} runs ...")

    rows = []
    for run in range(1, runs + 1):
        for path, image in images.items():
            results, timings = pipeline.analyze(image)
            searched = sum(r.status != "skipped" for r in results)
            rows.append({"frame": path.name, "run": run, "width": image.shape[1], "height": image.shape[0],
                         "garments_detected": len(results), "garments_searched": searched,
                         **{f"{step}_s": round(timings[step], 4) for step in STEPS},
                         "total_s": round(timings["total"], 4)})
        print(f"  run {run}/{runs} done, free RAM {free_ram_gb():.2f} GB", flush=True)
    conditions.append(f"free RAM at the end: {free_ram_gb():.2f} GB")
    data = pd.DataFrame(rows)

    # Summary by number of searched garments (5 or more pooled together).
    data["searched_garments"] = data["garments_searched"].clip(upper=5).map(lambda n: "5+" if n == 5 else str(n))
    summary_rows = []
    for group, part in data.groupby("searched_garments", sort=True):
        row = {"searched_garments": group, "frames": part["frame"].nunique(), "runs": len(part)}
        for step in STEPS + ["total"]:
            row[f"{step}_median_s"] = round(part[f"{step}_s"].median(), 3)
        row["total_p25_s"] = round(part["total_s"].quantile(0.25), 3)
        row["total_p75_s"] = round(part["total_s"].quantile(0.75), 3)
        row["total_max_s"] = round(part["total_s"].max(), 3)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    print("\n" + summary.to_string(index=False))
    if not cold.empty:
        print("\ncold starts:\n" + cold.to_string(index=False))
    print("\n" + "\n".join(conditions))

    data.to_csv(free_path(out_dir / "latency_runs.csv"), index=False)
    summary_path = free_path(out_dir / "latency_summary.csv")
    summary.to_csv(summary_path, index=False)
    if not cold.empty:
        cold.to_csv(free_path(out_dir / "latency_cold_start.csv"), index=False)
    figure_path = free_path(out_dir / "latency_by_step.png")
    save_figure(summary, figure_path)
    conditions_path = free_path(out_dir / "latency_conditions.txt")
    conditions_path.write_text("\n".join(conditions) + f"\nframes: {len(frames)}, runs per frame: {runs}\n")
    print(f"\n-> {summary_path}\n-> {figure_path}\n-> {conditions_path}")


if __name__ == "__main__":
    main()
