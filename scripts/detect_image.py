"""
Phase 1 test: run clothing detection + segmentation on one or more images and
save a copy of each with the masks, boxes and labels drawn on it.

Usage (from the repo root, with the venv active):
    python -m scripts.detect_image                          # uses data/test_images/bus.jpg
    python -m scripts.detect_image --images a.jpg b.png     # your own images / video frames

Output images go to outputs/<image name>_detections.jpg (or _2, _3, ... if that name is taken)
"""
import argparse
import time
from pathlib import Path

import cv2

from pauseshop import config
from pauseshop.detection import ClothingDetector, draw_detections
from pauseshop.files import free_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and segment clothing in images.")
    parser.add_argument(
        "--images", nargs="+", type=Path,
        default=[config.TEST_IMAGES_DIR / "bus.jpg"],
        help="one or more image paths",
    )
    args = parser.parse_args()

    # Load the model once and reuse it for every image (same as the server will do).
    start = time.perf_counter()
    detector = ClothingDetector()
    print(f"Model loaded in {time.perf_counter() - start:.2f} s")
    print(f"Model classes: {list(detector.class_names.values())}\n")

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    for image_path in args.images:
        image = cv2.imread(str(image_path))  # BGR, H x W x 3
        if image is None:
            print(f"[error] could not read image: {image_path}")
            continue

        # The very first prediction also initializes PyTorch internals, so it is slower.
        # Run once to warm up, then time a second run: that is the real per-pause cost.
        detector.detect(image)
        start = time.perf_counter()
        detections = detector.detect(image)
        elapsed = time.perf_counter() - start

        height, width = image.shape[:2]
        print(f"{image_path.name} ({width}x{height}): {len(detections)} garments in {elapsed:.2f} s")
        for i, det in enumerate(detections, start=1):
            mask_pixels = int(det.mask.sum())
            print(f"  {i}. {det.label:<24} conf={det.confidence:.2f}  box={det.box}  mask={mask_pixels} px")

        output = draw_detections(image, detections)
        output_path = free_path(config.OUTPUTS_DIR / f"{image_path.stem}_detections.jpg")  # never overwrite
        cv2.imwrite(str(output_path), output)
        print(f"  -> saved {output_path}\n")


if __name__ == "__main__":
    main()
