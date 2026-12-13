"""
Phase 3 + 4 test: for every garment in a frame, describe it and find similar catalog products.

Runs the pipeline so far on each frame:
    detect garments -> segment people -> cut out each garment -> CLIP description
    -> search the catalog (image embedding, mixed with the description's text embedding
       when FUSE_TEXT_WITH_IMAGE is on)
and saves:
    <out>.png       one row per garment: the cut-out with its description, then its top-5
                    products with their name and search score. Skipped garments show the
                    reason; rows below the "no good match" cutoff are marked in red (products
                    still drawn, so the decision can be checked). Long runs are split into
                    <out>_part1.png, <out>_part2.png, ...
    <out>_log.csv   one line per garment: size, pieces, description, Google Shopping link,
                    status (shown / no_good_match / skipped, with the reason), scores.
                    Use it to count cases for the report.

Usage (from the repo root, with the venv active):
    python -m scripts.search_similar                                  # uses data/test_images/zidane.jpg
    python -m scripts.search_similar --frames a.jpg b.jpg --out outputs/my_results.png

Switches in pauseshop/config.py change what it does:
    TRIM_MASKS_TO_PERSON, FILTER_SEARCH_BY_GARMENT_GROUP, EXCLUDE_KIDSWEAR,
    MIN_GARMENT_AREA, MAX_GARMENT_PIECES, NO_GOOD_MATCH_SCORE, FUSE_TEXT_WITH_IMAGE, TEXT_WEIGHT
"""
import argparse
import textwrap
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # draw figures straight to files, no window
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from pauseshop import config
from pauseshop.catalog import CatalogSearch, fuse_query, is_good_match
from pauseshop.describe import GarmentDescriber
from pauseshop.detection import ClothingDetector, PersonSegmenter
from pauseshop.embeddings import ClipEmbedder, bgr_to_pil
from pauseshop.garments import extract_garments


def save_figures(rows: list[dict], out: Path, max_rows: int) -> list[Path]:
    """Draw one figure row per garment, splitting into several files of at most max_rows rows."""
    k = config.SEARCH_TOP_K
    chunks = [rows[i:i + max_rows] for i in range(0, len(rows), max_rows)]
    paths = []
    for part, chunk in enumerate(chunks, start=1):
        fig, axes = plt.subplots(len(chunk), k + 1, figsize=(2.2 * (k + 1), 3.2 * len(chunk)), squeeze=False)
        for r, row in enumerate(chunk):
            # Column 0: the garment cut-out (title in red if no product was close enough).
            axes[r][0].imshow(row["query"])
            if row["no_good_match"]:
                axes[r][0].set_title(row["title"] + "\nNO GOOD MATCH", fontsize=8, color="red")
            else:
                axes[r][0].set_title(row["title"], fontsize=8, color="blue")
            if row["results"] is None:
                # Skipped garment: write the reason where the products would be. The text runs
                # across several empty cells, so keep it out of the layout calculation
                # (otherwise tight_layout shrinks every image to make room for it).
                note = axes[r][1].text(0, 0.5, "SKIPPED: " + row["skip_reason"], fontsize=10, color="red",
                                       va="center", transform=axes[r][1].transAxes)
                note.set_in_layout(False)
            else:
                # Columns 1..k: the products found.
                for c, product in enumerate(row["results"], start=1):
                    axes[r][c].imshow(Image.open(product["image_path"]))
                    name = textwrap.fill(product["productDisplayName"], 22)
                    axes[r][c].set_title(f"{product['similarity']:.3f}\n{name}", fontsize=7)
            for ax in axes[r]:
                ax.axis("off")
        fig.tight_layout()
        path = out if len(chunks) == 1 else out.with_name(f"{out.stem}_part{part}{out.suffix}")
        fig.savefig(path, dpi=100)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Find similar catalog products for every garment in a frame.")
    parser.add_argument("--frames", nargs="+", type=Path, default=[config.TEST_IMAGES_DIR / "zidane.jpg"])
    parser.add_argument("--out", type=Path, default=config.OUTPUTS_DIR / "similar_products.png")
    parser.add_argument("--max-rows", type=int, default=15, help="garments per figure file")
    args = parser.parse_args()

    start = time.perf_counter()
    detector, person_segmenter = ClothingDetector(), PersonSegmenter()
    embedder = ClipEmbedder()
    describer = GarmentDescriber(embedder)
    searcher = CatalogSearch()
    print(f"Models + index loaded in {time.perf_counter() - start:.1f} s ({searcher.index.ntotal} products)")
    print(f"TRIM_MASKS_TO_PERSON={config.TRIM_MASKS_TO_PERSON}  "
          f"FILTER_SEARCH_BY_GARMENT_GROUP={config.FILTER_SEARCH_BY_GARMENT_GROUP}  "
          f"EXCLUDE_KIDSWEAR={config.EXCLUDE_KIDSWEAR}\n"
          f"MIN_GARMENT_AREA={config.MIN_GARMENT_AREA}  MAX_GARMENT_PIECES={config.MAX_GARMENT_PIECES}  "
          f"NO_GOOD_MATCH_SCORE={config.NO_GOOD_MATCH_SCORE}\n"
          f"FUSE_TEXT_WITH_IMAGE={config.FUSE_TEXT_WITH_IMAGE}  TEXT_WEIGHT={config.TEXT_WEIGHT}\n")

    figure_rows, log_rows = [], []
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
            row_id = len(log_rows) + 1
            header = (f"R{row_id} {frame_path.stem} #{i} {label} "
                      f"({100 * garment.area_fraction:.1f}% of frame, {garment.pieces} piece(s))")
            crop = bgr_to_pil(garment.cutout)

            results, description, best_image = None, None, None
            if garment.skip_reason:
                status = "skipped"
                print(f"{header}\n  SKIPPED: {garment.skip_reason}\n")
            else:
                start = time.perf_counter()
                image_embedding = embedder.embed_images([crop])
                description = describer.describe(image_embedding, group)
                if config.FUSE_TEXT_WITH_IMAGE:
                    text_embedding = describer.embed_description(description.text)
                    query = fuse_query(image_embedding, text_embedding, config.TEXT_WEIGHT)
                else:
                    query = image_embedding
                results = searcher.search(query, group=group)
                # The cutoff is checked on the image-only score it was tuned on.
                best_image = searcher.best_image_score(image_embedding, group)
                elapsed = time.perf_counter() - start
                status = "shown" if is_good_match(best_image) else "no_good_match"
                print(f"{header}  [group '{group}', describe + search {elapsed * 1000:.0f} ms]")
                print(f"  description: {description.text}  (type {description.type_score:.2f}, "
                      f"colour {description.colour_score:.2f}, pattern {description.pattern_score:.2f})")
                print(f"  {description.shopping_url}")
                if status == "no_good_match":
                    print(f"  NO GOOD MATCH: best image score {best_image:.3f} < {config.NO_GOOD_MATCH_SCORE}")
                for rank, product in enumerate(results, start=1):
                    print(f"  {rank}. {product['similarity']:.3f}  {product['articleType']:<12} {product['productDisplayName']}")
                print()

            log_rows.append({
                "row": f"R{row_id}", "frame": frame_path.stem, "garment": i, "label": label, "group": group,
                "area_pct": round(100 * garment.area_fraction, 2), "pieces": garment.pieces,
                "description": description.text if description else "",
                "status": status,
                "skip_reason": garment.skip_reason or "",
                "best_image_score": round(best_image, 4) if best_image is not None else None,
                "top1_score": round(results[0]["similarity"], 4) if results else None,
                "top5_mean_score": round(sum(p["similarity"] for p in results) / len(results), 4) if results else None,
                "top1_product": results[0]["productDisplayName"] if results else "",
                "shopping_url": description.shopping_url if description else "",
            })
            title = f"R{row_id} {frame_path.stem.replace('tears_of_steel_720p_', '')}\n#{i} {label}"
            if description:
                title += f"\n\"{description.text}\""
            figure_rows.append({
                "title": title, "query": crop, "results": results, "skip_reason": garment.skip_reason,
                "no_good_match": status == "no_good_match",
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path in save_figures(figure_rows, args.out, args.max_rows):
        print(f"-> saved {path}")

    log = pd.DataFrame(log_rows)
    log_path = args.out.with_name(f"{args.out.stem}_log.csv")
    log.to_csv(log_path, index=False)
    counts = log["status"].value_counts()
    print(f"-> saved {log_path}  ({counts.get('shown', 0)} shown, "
          f"{counts.get('no_good_match', 0)} no good match, {counts.get('skipped', 0)} skipped)")


if __name__ == "__main__":
    main()
