"""
Phase 4 tuning: how much should the description's text embedding count in the search query?

Runs the pipeline on the 19 TUNING frames (eval/tuning_frames.txt), describes every garment
with CLIP, and searches the catalog with several text weights:
    query = (1 - w) * image embedding + w * text embedding of the description
    w = 0 is the Phase 3 search (image only), w = 1 searches with the text alone.

Each top-5 list is scored automatically against hand-made reference labels
(eval/tuning_garment_labels.csv: the garment's true type, acceptable type words, catalog
article types, colours and patterns):
    type@5     share of the 5 products whose catalog articleType fits (e.g. Jackets for a jacket)
    colour@5   share of the 5 products whose catalog baseColour fits
    both@5     share that fit on both
    hubs       in how many lists the two Phase 3 "hub" products appear
It also checks the description itself: does CLIP's type fix the detector's shirt-vs-jacket
confusion, and are CLIP's colour and pattern right? And, on labelled catalog photos,
does CLIP call T-shirts and shirts jackets?

These are tuning frames: the numbers pick TEXT_WEIGHT; they are not evaluation results.

Saves:
    eval/text_weight_comparison.csv   one row per weight (the table behind config.TEXT_WEIGHT)
    eval/tuning_descriptions.csv      one row per garment: detector label vs CLIP description
    outputs/phase4/weight_results.csv one row per garment and weight: the 5 products (for checking;
                                      a taken name gets _2, _3, ...)

Usage (from the repo root):
    python -m scripts.compare_text_weights
"""
import time

import cv2
import numpy as np
import pandas as pd

from pauseshop import config
from pauseshop.catalog import CatalogSearch, fuse_query, is_good_match, is_kidswear
from pauseshop.describe import GARMENT_TYPES, GarmentDescriber
from pauseshop.detection import ClothingDetector, PersonSegmenter
from pauseshop.embeddings import ClipEmbedder, bgr_to_pil
from pauseshop.files import free_path
from pauseshop.garments import extract_garments

EVAL_DIR = config.ROOT_DIR / "eval"
TEXT_WEIGHTS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]

# The two products that filled most image-only result lists in Phase 3.
HUB_PRODUCTS = {"hanes": "Hanes Men Black Pack of 3 T-shirt", "windrunner": "Nike Men Windrunner Yellow Jacket"}

# Which catalog baseColour values count as the same colour as CLIP's colour word.
COLOUR_TO_CATALOG = {
    "black": {"Black"}, "white": {"White", "Off White"}, "grey": {"Grey", "Charcoal", "Grey Melange"},
    "navy blue": {"Navy Blue"}, "blue": {"Blue"}, "light blue": {"Blue", "Turquoise Blue"},
    "red": {"Red"}, "maroon": {"Maroon", "Burgundy"}, "pink": {"Pink", "Magenta"},
    "orange": {"Orange", "Rust"}, "yellow": {"Yellow", "Mustard"}, "green": {"Green"},
    "olive green": {"Olive", "Khaki"}, "brown": {"Brown", "Coffee Brown", "Tan"},
    "beige": {"Beige", "Cream", "Khaki"}, "purple": {"Purple", "Lavender"},
}


def read_frame_list() -> list:
    """Frame paths from eval/tuning_frames.txt (lines starting with # are comments)."""
    lines = (EVAL_DIR / "tuning_frames.txt").read_text().splitlines()
    return [config.ROOT_DIR / line.strip() for line in lines if line.strip() and not line.startswith("#")]


def split(cell) -> set:
    """'Jackets|Blazers' -> {'Jackets', 'Blazers'} (empty for wrong detections)."""
    return set(cell.split("|")) if isinstance(cell, str) and cell else set()


def catalog_outerwear_check(describer: GarmentDescriber, searcher: CatalogSearch) -> pd.DataFrame:
    """
    Independent check of CLIP's jacket / not-jacket call on catalog photos, whose type is known.
    The tuning frames are mostly jackets (20 of 23 tops), so they can't show whether CLIP
    simply calls every top a jacket. The catalog has thousands of labelled T-shirts and shirts.
    """
    embeddings = np.load(config.INDEX_EMBEDDINGS)  # row i = product i
    products = searcher.products
    tops = (products["garment_group"] == "top") & ~is_kidswear(products)
    names, type_embeddings = describer.type_options["top"]
    best_type = np.argmax(embeddings[tops.to_numpy()] @ type_embeddings.T, axis=1)
    called_outerwear = np.array([GARMENT_TYPES["top"][names[i]] for i in best_type])
    table = pd.DataFrame({"articleType": products.loc[tops, "articleType"].to_numpy(),
                          "called_outerwear": called_outerwear})
    table = table.groupby("articleType")["called_outerwear"].agg(["size", "mean"])
    return table[table["size"] >= 5].sort_values("mean", ascending=False).round(3)


def main() -> None:
    labels = pd.read_csv(EVAL_DIR / "tuning_garment_labels.csv")

    start = time.perf_counter()
    detector, person_segmenter = ClothingDetector(), PersonSegmenter()
    embedder = ClipEmbedder()
    describer = GarmentDescriber(embedder)
    searcher = CatalogSearch()
    print(f"Models + index loaded in {time.perf_counter() - start:.1f} s\n")

    garment_rows, result_rows = [], []
    describe_times = []
    for frame_path in read_frame_list():
        frame = cv2.imread(str(frame_path))
        needs_people = config.TRIM_MASKS_TO_PERSON or config.REQUIRE_WEARER
        person_masks = person_segmenter.segment(frame) if needs_people else None
        for i, garment in enumerate(extract_garments(frame, detector.detect(frame), person_masks), start=1):
            row_id = f"R{len(garment_rows) + 1}"
            label = labels.iloc[len(garment_rows)]
            # The labels were made for exactly this order of garments: stop if anything changed.
            assert (label["row"], label["frame"], label["garment"]) == (row_id, frame_path.stem, i), \
                f"garment order changed at {row_id}: {frame_path.stem} #{i}"

            group = config.DETECTOR_CLASS_TO_GROUP[garment.detection.label]
            image_embedding = embedder.embed_images([bgr_to_pil(garment.cutout)])
            t0 = time.perf_counter()
            description = describer.describe(image_embedding, group)
            text_embedding = describer.embed_description(description.text)
            describe_times.append(time.perf_counter() - t0)

            best_image = searcher.best_image_score(image_embedding, group)
            # Would Phase 3 show this garment's results? (size/pieces check + no-good-match cutoff)
            shown = garment.skip_reason is None and is_good_match(best_image)
            garment_rows.append({
                "row": row_id, "frame": frame_path.stem, "garment": i,
                "detector_label": garment.detection.label, "ref_type": label["ref_type"],
                "ref_outerwear": label["is_outerwear"],
                "detector_outerwear": "yes" if "outwear" in garment.detection.label else "no",
                "clip_type": description.garment_type, "clip_type_score": round(description.type_score, 3),
                "type_ok": description.garment_type in split(label["ok_clip_types"]),
                "clip_outerwear": "yes" if description.is_outerwear else "no",
                "clip_colour": description.colour, "clip_colour_score": round(description.colour_score, 3),
                "colour_ok": bool(COLOUR_TO_CATALOG[description.colour] & split(label["ok_colours"])),
                "clip_pattern": description.pattern, "clip_pattern_score": round(description.pattern_score, 3),
                "pattern_ok": description.pattern in split(label["ok_patterns"]),
                "description": description.text, "shown_in_phase3": shown,
            })
            print(f"{row_id:<4} {garment.detection.label:<22} -> {description.text:<32} "
                  f"(type {description.type_score:.2f}, colour {description.colour_score:.2f}, "
                  f"pattern {description.pattern_score:.2f})   truth: {label['ref_type']}")

            if label["ref_type"] == "wrong_detection":
                continue
            ok_types, ok_colours = split(label["ok_article_types"]), split(label["ok_colours"])
            for weight in TEXT_WEIGHTS:
                query = fuse_query(image_embedding, text_embedding, weight)
                results = searcher.search(query, group)
                type_hits = [p["articleType"] in ok_types for p in results]
                colour_hits = [p["baseColour"] in ok_colours for p in results]
                result_rows.append({
                    "row": row_id, "weight": weight, "shown_in_phase3": shown,
                    "ref_outerwear": label["is_outerwear"],
                    "type_at_5": np.mean(type_hits), "colour_at_5": np.mean(colour_hits),
                    "both_at_5": np.mean([t and c for t, c in zip(type_hits, colour_hits)]),
                    "products": " | ".join(p["productDisplayName"] for p in results),
                    "product_ids": [p["id"] for p in results],
                })

    garments = pd.DataFrame(garment_rows)
    results = pd.DataFrame(result_rows)

    # ---- one summary row per weight -------------------------------------------------------
    summary = []
    for weight, lists in results.groupby("weight"):
        all_ids = [pid for ids in lists["product_ids"] for pid in ids]
        counts = pd.Series(all_ids).value_counts()
        top_name = searcher.products.set_index("id").loc[counts.index[0], "productDisplayName"]
        shown = lists[lists["shown_in_phase3"]]
        jackets = lists[lists["ref_outerwear"] == "yes"]
        row = {
            "text_weight": weight, "garments": len(lists),
            "type_at_5": round(lists["type_at_5"].mean(), 3),
            "colour_at_5": round(lists["colour_at_5"].mean(), 3),
            "both_at_5": round(lists["both_at_5"].mean(), 3),
            "lists_with_3plus_both": int((lists["both_at_5"] >= 0.6).sum()),
            "jacket_type_at_5": round(jackets["type_at_5"].mean(), 3),
            "shown_both_at_5": round(shown["both_at_5"].mean(), 3),
            "distinct_products": len(counts),
            "most_common_product": f"{top_name} ({counts.iloc[0]} lists)",
        }
        for key, name in HUB_PRODUCTS.items():
            row[f"lists_with_{key}"] = int(lists["products"].str.contains(name, regex=False).sum())
        summary.append(row)
    summary = pd.DataFrame(summary)

    # ---- description quality ----------------------------------------------------------------
    judged = garments[garments["ref_outerwear"].isin(["yes", "no"])]
    real = garments[garments["ref_type"] != "wrong_detection"]
    print(f"\nShirt vs jacket on {len(judged)} tops with a clear answer "
          f"({(judged['ref_outerwear'] == 'yes').sum()} jackets, {(judged['ref_outerwear'] == 'no').sum()} not):")
    for source in ["detector", "clip"]:
        correct = (judged[f"{source}_outerwear"] == judged["ref_outerwear"])
        jackets = judged["ref_outerwear"] == "yes"
        print(f"  {source:<8} correct {correct.sum()}/{len(judged)}   "
              f"jackets called jackets {(correct & jackets).sum()}/{jackets.sum()}   "
              f"non-jackets correct {(correct & ~jackets).sum()}/{(~jackets).sum()}")
    print(f"CLIP type word fits the garment: {real['type_ok'].sum()}/{len(real)}   per word (right/used): "
          + ", ".join(f"{word} {right}/{used}" for word, (right, used)
                      in real.groupby("clip_type")["type_ok"].agg(["sum", "size"]).iterrows()))
    print(f"CLIP colour fits the reference colours: {real['colour_ok'].sum()}/{len(real)}")
    print(f"CLIP pattern fits the reference pattern: {real['pattern_ok'].sum()}/{len(real)}  "
          f"{real['clip_pattern'].value_counts().to_dict()}")
    whole = real["type_ok"] & real["colour_ok"] & real["pattern_ok"]
    print(f"Whole description right (type, colour and pattern): {whole.sum()}/{len(real)}")
    print(f"Describe + text embedding: median {1000 * np.median(describe_times):.0f} ms per garment")
    print("\nCatalog photos of adult tops: share CLIP calls outerwear, per catalog article type")
    print(catalog_outerwear_check(describer, searcher).to_string())

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + summary.to_string(index=False))

    # The two eval/ tables are tracked in git and meant to be refreshed (git shows what changed).
    summary.to_csv(EVAL_DIR / "text_weight_comparison.csv", index=False)
    garments.to_csv(EVAL_DIR / "tuning_descriptions.csv", index=False)
    print("\n-> updated eval/text_weight_comparison.csv and eval/tuning_descriptions.csv (see git diff)")
    out_dir = config.OUTPUTS_DIR / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = free_path(out_dir / "weight_results.csv")  # never overwrite an earlier run
    results.drop(columns="product_ids").to_csv(results_path, index=False)
    print(f"-> saved {results_path}")


if __name__ == "__main__":
    main()
