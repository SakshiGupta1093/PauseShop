"""
Phase 2 test: detect garments, trim masks to people, cut each garment out onto a
white background, and save the results.

For each input image this writes:
    outputs/<image>_garments.png    comparison figure, one row per garment:
                                    [box crop | mask cut-out | mask trimmed to person]
    outputs/<image>_people.jpg      final detections + white outlines of the people found
    outputs/crops/<image>/<n>_<label>.png
                                    the cut-outs the pipeline will use (trimmed or not,
                                    following config.TRIM_MASKS_TO_PERSON)

Existing results are never overwritten: a taken name gets _2, _3, ... added.
The comparison figure always shows both versions (with and without trimming),
whatever the config switch says, so it can go straight into the report.

Usage (from the repo root, with the venv active):
    python -m scripts.crop_garments                          # uses data/test_images/zidane.jpg
    python -m scripts.crop_garments --images a.jpg b.jpg
"""
import argparse
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # draw figures straight to files, no window
import matplotlib.pyplot as plt

from pauseshop import config
from pauseshop.detection import ClothingDetector, PersonSegmenter, draw_detections
from pauseshop.files import free_path
from pauseshop.garments import GarmentCrop, extract_garments


def save_comparison_figure(untrimmed: list[GarmentCrop], trimmed: list[GarmentCrop], path: Path) -> None:
    """One row per garment: box crop, mask cut-out, cut-out trimmed to its person."""
    columns = ["box crop (no removal)", "mask cut-out", "mask trimmed to person"]
    fig, axes = plt.subplots(len(untrimmed), 3, figsize=(9, 3 * len(untrimmed)), squeeze=False)

    for row, (plain, trim) in enumerate(zip(untrimmed, trimmed)):
        for col, image in enumerate([plain.box_crop, plain.cutout, trim.cutout]):
            ax = axes[row][col]
            ax.imshow(image[:, :, ::-1])  # OpenCV is BGR, matplotlib expects RGB
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(columns[col], fontsize=10)
        # Garment name on the left of each row.
        axes[row][0].set_ylabel(f"{row + 1}. {plain.detection.label}\n({plain.detection.confidence:.2f})", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def draw_people(image_bgr, person_masks):
    """Draw a white outline around each person mask, labelled P0, P1, ..."""
    canvas = image_bgr.copy()
    for i, mask in enumerate(person_masks):
        contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (255, 255, 255), 2)
        ys, xs = mask.nonzero()
        cv2.putText(canvas, f"P{i}", (int(xs.mean()), int(ys.min()) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut garments out of images (Phase 2).")
    parser.add_argument("--images", nargs="+", type=Path, default=[config.TEST_IMAGES_DIR / "zidane.jpg"])
    args = parser.parse_args()

    detector = ClothingDetector()
    person_segmenter = PersonSegmenter()
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"TRIM_MASKS_TO_PERSON = {config.TRIM_MASKS_TO_PERSON}\n")

    for image_path in args.images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[error] could not read image: {image_path}")
            continue

        # Warm-up run so the timings below show the real per-pause cost.
        detector.detect(image)
        person_segmenter.segment(image)

        start = time.perf_counter()
        detections = detector.detect(image)
        t_detect = time.perf_counter() - start

        start = time.perf_counter()
        person_masks = person_segmenter.segment(image)
        t_people = time.perf_counter() - start

        # Build both versions so we can compare them side by side.
        start = time.perf_counter()
        trimmed = extract_garments(image, detections, person_masks, trim_to_person=True)
        t_crop = time.perf_counter() - start
        untrimmed = extract_garments(image, detections, trim_to_person=False)

        print(f"{image_path.name}: {len(detections)} garments, {len(person_masks)} people | "
              f"detect {t_detect:.2f} s + people {t_people:.2f} s + crops {t_crop:.2f} s")
        for i, (plain, trim) in enumerate(zip(untrimmed, trimmed), start=1):
            before = int(plain.detection.mask.sum())
            after = int(trim.detection.mask.sum())
            wearer = f"P{trim.person_index}" if trim.person_index is not None else "no wearer found"
            print(f"  {i}. {plain.detection.label:<22} worn by {wearer:<16} "
                  f"mask {before} -> {after} px ({100 * (before - after) / before:.0f}% trimmed)")

        # free_path(): if a file or folder of that name exists, add _2, _3, ... (never overwrite).
        # 1) Comparison figure for the report.
        figure_path = free_path(config.OUTPUTS_DIR / f"{image_path.stem}_garments.png")
        save_comparison_figure(untrimmed, trimmed, figure_path)

        # 2) Overview: the final detections plus the person outlines.
        final = trimmed if config.TRIM_MASKS_TO_PERSON else untrimmed
        overview = draw_people(draw_detections(image, [g.detection for g in final]), person_masks)
        overview_path = free_path(config.OUTPUTS_DIR / f"{image_path.stem}_people.jpg")
        cv2.imwrite(str(overview_path), overview)

        # 3) The individual cut-outs, as the pipeline will use them (input to Phase 3).
        crops_dir = free_path(config.OUTPUTS_DIR / "crops" / image_path.stem)
        crops_dir.mkdir(parents=True)
        for i, garment in enumerate(final, start=1):
            name = garment.detection.label.replace(" ", "_")
            cv2.imwrite(str(crops_dir / f"{i}_{name}.png"), garment.cutout)

        print(f"  -> {figure_path.name}, {overview_path.name}, {len(final)} crops in {crops_dir}\n")


if __name__ == "__main__":
    main()
