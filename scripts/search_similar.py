"""
Phase 3 test: for every garment in a frame, find the most similar catalog products.

Runs the pipeline so far on each frame:
    detect garments -> segment people -> cut out each garment -> search the catalog
and saves one figure with a row per garment: the cut-out, then its top-5 products
with their name and CLIP cosine similarity.

Usage (from the repo root, with the venv active):
    python -m scripts.search_similar                                  # uses data/test_images/zidane.jpg
    python -m scripts.search_similar --frames a.jpg b.jpg --out outputs/my_results.png

Switches in pauseshop/config.py change what it does:
    TRIM_MASKS_TO_PERSON, FILTER_SEARCH_BY_GARMENT_GROUP
"""
import argparse
import textwrap
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # draw figures straight to files, no window
import matplotlib.pyplot as plt
from PIL import Image

from pauseshop import config
from pauseshop.catalog import CatalogSearch
from pauseshop.detection import ClothingDetector, PersonSegmenter
from pauseshop.embeddings import ClipEmbedder, bgr_to_pil
from pauseshop.garments import extract_garments


def main() -> None:
    parser = argparse.ArgumentParser(description="Find similar catalog products for every garment in a frame.")
    parser.add_argument("--frames", nargs="+", type=Path, default=[config.TEST_IMAGES_DIR / "zidane.jpg"])
    parser.add_argument("--out", type=Path, default=config.OUTPUTS_DIR / "similar_products.png")
    args = parser.parse_args()

    start = time.perf_counter()
    detector, person_segmenter = ClothingDetector(), PersonSegmenter()
    searcher = CatalogSearch(ClipEmbedder())
    print(f"Models + index loaded in {time.perf_counter() - start:.1f} s ({searcher.index.ntotal} products)")
    print(f"TRIM_MASKS_TO_PERSON={config.TRIM_MASKS_TO_PERSON}  "
          f"FILTER_SEARCH_BY_GARMENT_GROUP={config.FILTER_SEARCH_BY_GARMENT_GROUP}\n")

    # Collect (row title, garment cut-out, results) for the figure.
    rows = []
    for frame_path in args.frames:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            print(f"[error] could not read image: {frame_path}")
            continue

        person_masks = person_segmenter.segment(frame) if config.TRIM_MASKS_TO_PERSON else None
        garments = extract_garments(frame, detector.detect(frame), person_masks)

        for i, garment in enumerate(garments, start=1):
            label = garment.detection.label
            group = config.DETECTOR_CLASS_TO_GROUP[label]
            query = bgr_to_pil(garment.cutout)

            start = time.perf_counter()
            results = searcher.search(query, group=group)
            elapsed = time.perf_counter() - start

            print(f"{frame_path.stem} #{i} {label} (group '{group}', search {elapsed * 1000:.0f} ms)")
            for rank, product in enumerate(results, start=1):
                print(f"  {rank}. {product['similarity']:.3f}  {product['articleType']:<12} {product['productDisplayName']}")
            print()
            rows.append((f"{frame_path.stem}\n#{i} {label}", query, results))

    # Figure: column 0 is the garment cut-out, columns 1..k are the products found.
    k = config.SEARCH_TOP_K
    fig, axes = plt.subplots(len(rows), k + 1, figsize=(2.2 * (k + 1), 3.2 * len(rows)), squeeze=False)
    for row, (title, query, results) in enumerate(rows):
        axes[row][0].imshow(query)
        axes[row][0].set_title(title, fontsize=8, color="blue")
        for col, product in enumerate(results, start=1):
            axes[row][col].imshow(Image.open(product["image_path"]))
            name = textwrap.fill(product["productDisplayName"], 22)
            axes[row][col].set_title(f"{product['similarity']:.3f}\n{name}", fontsize=7)
        for ax in axes[row]:
            ax.axis("off")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=100)
    print(f"-> saved {args.out}")


if __name__ == "__main__":
    main()
