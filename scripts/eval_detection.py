"""
Phase 6: how good is the clothing detector? Evaluated on the Fashionpedia validation set (1,158 images).

The detector was trained on DeepFashion2 (13 classes); Fashionpedia has its own 46 categories (27 garments
and accessories + garment parts such as sleeves and pockets). We compare them at the level of our coarse
garment groups (config.DETECTOR_CLASS_TO_GROUP):

    group     detector classes (DeepFashion2)    Fashionpedia categories                         mapping
    trousers  trousers                           pants                                           clean
    shorts    shorts                             shorts                                          clean
    skirt     skirt                              skirt                                           clean
    dress     the 4 dress classes                dress                                           clean
    top       the 6 upper-body classes           shirt/blouse, top/t-shirt/sweatshirt, sweater,  approximate
                                                 cardigan, jacket, vest, coat
    (not evaluated: jumpsuit, cape, accessories, shoes, garment parts: the detector has no such classes)

Main result: mAP over the 4 clean groups. "top" is reported separately: Fashionpedia outlines every layer
(a jacket AND the T-shirt under it), while our detector reports one garment per region (agnostic NMS), so
its "top" recall is capped by design.
Secondary result, the shirt-vs-jacket question inside "top":
    outerwear  DeepFashion2 short/long sleeved outwear   <->  Fashionpedia jacket, coat
    shirt      DeepFashion2 short/long sleeved shirt, vest, sling  <->  shirt/blouse, top/t-shirt/sweatshirt, sweater
    Fashionpedia cardigan and vest are ambiguous (could be either) and are ignored: neither a hit nor a miss.

Metrics (pycocotools, COCO style): AP averaged over IoU 0.50:0.95 and AP at IoU 0.50, for boxes and masks.
The detector runs with the app's settings (agnostic NMS, IoU 0.5, 640 px, full-resolution masks) except the
confidence threshold: 0.001 instead of 0.25, the usual choice for mAP (it needs the whole precision-recall
curve). Precision and recall at the app's own threshold (0.25, IoU 0.5) are reported as well.

Usage (from the repo root):
    python -m scripts.eval_detection --prepare      # extract the validation images from the downloaded zip
    python -m scripts.eval_detection                # run the detector (results cached) and evaluate
    python -m scripts.eval_detection --limit 20     # quick test on the first 20 images
Outputs (never overwriting): reports/figures/detection_fashionpedia.csv and detection_fashionpedia_pr.png
(with --limit: outputs/phase6/). Detections are cached in data/fashionpedia/detections_val.json.
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pauseshop import config
from pauseshop.files import free_path

FP_DIR = config.DATA_DIR / "fashionpedia"
ANNOTATIONS = FP_DIR / "instances_attributes_val2020.json"
ZIP_FILE = FP_DIR / "val_test2020.zip"           # Fashionpedia ships validation + test images in one zip
IMAGES_DIR = FP_DIR / "val_images"
DETECTIONS_CACHE = FP_DIR / "detections_val.json"
FIGURES_DIR = config.ROOT_DIR / "reports" / "figures"

EVAL_CONFIDENCE = 0.001   # keep (almost) every detection: mAP integrates over the whole PR curve
MAX_DETECTIONS = 100      # COCO's standard limit per image
APP_CONFIDENCE = config.DETECTION_CONFIDENCE   # 0.25: what the app actually shows

# Main evaluation: our coarse groups.
GROUPS = ["trousers", "shorts", "skirt", "dress", "top"]
CLEAN_GROUPS = ["trousers", "shorts", "skirt", "dress"]
FASHIONPEDIA_TO_GROUP = {
    "pants": "trousers", "shorts": "shorts", "skirt": "skirt", "dress": "dress",
    "shirt, blouse": "top", "top, t-shirt, sweatshirt": "top", "sweater": "top", "cardigan": "top",
    "jacket": "top", "vest": "top", "coat": "top",
}
# Secondary evaluation: outerwear vs shirt, inside "top".
SPLIT = ["outerwear", "shirt"]
DETECTOR_TO_SPLIT = {
    "short sleeved outwear": "outerwear", "long sleeved outwear": "outerwear",
    "short sleeved shirt": "shirt", "long sleeved shirt": "shirt", "vest": "shirt", "sling": "shirt",
}
FASHIONPEDIA_TO_SPLIT = {"jacket": "outerwear", "coat": "outerwear",
                         "shirt, blouse": "shirt", "top, t-shirt, sweatshirt": "shirt", "sweater": "shirt"}
SPLIT_IGNORED = ["cardigan", "vest"]   # ambiguous: ignore regions in both split categories


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def prepare_images() -> None:
    """Extract only the validation images from the zip (which also holds the test images), then delete the zip."""
    names = {image["file_name"] for image in json.loads(ANNOTATIONS.read_text(encoding="utf-8"))["images"]}
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(ZIP_FILE) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name          # flatten folders; keep only listed image names
            if name in names and not member.is_dir():
                (IMAGES_DIR / name).write_bytes(archive.read(member))
                extracted += 1
    missing = [n for n in names if not (IMAGES_DIR / n).exists()]
    print(f"Extracted {extracted} validation images to {IMAGES_DIR} ({len(missing)} missing)")
    if not missing:
        ZIP_FILE.unlink()
        print(f"Deleted {ZIP_FILE.name} (the test images are not needed)")


def build_ground_truth(image_ids: list[int], category_names: list[str], fp_to_category: dict,
                       ignored: list[str] = ()):
    """A pycocotools COCO object with Fashionpedia's annotations re-labelled into our categories."""
    from pycocotools.coco import COCO
    data = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    fp_names = {c["id"]: c["name"] for c in data["categories"]}
    category_id = {name: i + 1 for i, name in enumerate(category_names)}
    keep = set(image_ids)
    annotations = []
    for ann in data["annotations"]:
        if ann["image_id"] not in keep:
            continue
        name = fp_names[ann["category_id"]]
        if name in fp_to_category:
            targets, crowd = [fp_to_category[name]], ann.get("iscrowd", 0)
        elif name in ignored:
            targets, crowd = category_names, 1     # iscrowd=1: an "ignore" region in every category
        else:
            continue
        for target in targets:
            annotations.append({**ann, "id": len(annotations) + 1, "category_id": category_id[target], "iscrowd": crowd})
    gt = COCO()
    gt.dataset = {"images": [im for im in data["images"] if im["id"] in keep], "annotations": annotations,
                  "categories": [{"id": i, "name": n} for n, i in category_id.items()]}
    gt.createIndex()
    return gt


# ---------------------------------------------------------------------------
# Running the detector
# ---------------------------------------------------------------------------

def run_detector(images: list[dict]) -> list[dict]:
    """Detections for every image (DeepFashion2 class, score, box, mask as RLE). Cached on disk."""
    from pycocotools import mask as mask_utils
    from pauseshop.detection import ClothingDetector

    cache = json.loads(DETECTIONS_CACHE.read_text()) if DETECTIONS_CACHE.exists() else {}
    todo = [im for im in images if str(im["id"]) not in cache]
    if todo:
        detector = ClothingDetector(confidence=EVAL_CONFIDENCE)
        start = time.perf_counter()
        for n, image in enumerate(todo, start=1):
            frame = cv2.imread(str(IMAGES_DIR / image["file_name"]))
            # Same call as ClothingDetector.detect(), plus the COCO limit of 100 detections per image.
            result = detector.model.predict(frame, conf=EVAL_CONFIDENCE, iou=detector.iou, imgsz=detector.image_size,
                                            agnostic_nms=config.DETECTION_AGNOSTIC_NMS, retina_masks=True,
                                            max_det=MAX_DETECTIONS, device="cpu", verbose=False)[0]
            found = []
            if result.masks is not None:
                masks = (result.masks.data.cpu().numpy() > 0.5).astype(np.uint8)          # (N, H, W)
                rles = mask_utils.encode(np.asfortranarray(masks.transpose(1, 2, 0)))     # one RLE per mask
                for box, score, cls, rle in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(),
                                                result.boxes.cls.cpu().numpy().astype(int), rles):
                    x1, y1, x2, y2 = (float(v) for v in box)
                    found.append({"label": detector.class_names[int(cls)], "score": round(float(score), 5),
                                  "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                                  "rle": {"size": rle["size"], "counts": rle["counts"].decode("ascii")}})
            cache[str(image["id"])] = found
            if n % 50 == 0 or n == len(todo):
                elapsed = time.perf_counter() - start
                print(f"  {n}/{len(todo)} images, {elapsed / n:.2f} s per image", flush=True)
                DETECTIONS_CACHE.write_text(json.dumps(cache))     # save progress
    return [dict(det, image_id=im["id"]) for im in images for det in cache[str(im["id"])]]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(gt, detections: list[dict], category_names: list[str], label_to_category: dict, iou_type: str):
    """COCOeval for one IoU type; returns the evaluator (precision/recall arrays inside)."""
    from pycocotools.cocoeval import COCOeval
    category_id = {name: i + 1 for i, name in enumerate(category_names)}
    results = []
    for det in detections:
        target = label_to_category.get(det["label"])
        if target is None:
            continue
        item = {"image_id": det["image_id"], "category_id": category_id[target], "score": det["score"]}
        if iou_type == "bbox":
            item["bbox"] = det["bbox"]
        else:
            item["segmentation"] = det["rle"]
        results.append(item)
    dt = gt.loadRes(results) if results else gt.loadRes([])
    evaluator = COCOeval(gt, dt, iou_type)
    evaluator.params.imgIds = sorted(gt.getImgIds())
    evaluator.evaluate()
    evaluator.accumulate()
    return evaluator


def per_category(evaluator, category_names: list[str]) -> dict:
    """AP@[.5:.95], AP@.5, and precision/recall at the app's confidence threshold, per category."""
    precision = evaluator.eval["precision"]          # [IoU thresholds, recall points, categories, areas, max dets]
    out = {}
    for k, name in enumerate(category_names):
        p = precision[:, :, k, 0, -1]                # area "all", 100 detections
        ap = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
        p50 = p[0]
        ap50 = float(p50[p50 > -1].mean()) if (p50 > -1).any() else float("nan")
        # Precision / recall at the app's threshold, IoU 0.5, from the per-image matches.
        tp = fp = n_gt = 0
        for e in evaluator.evalImgs:
            if e is None or e["category_id"] != k + 1 or e["aRng"] != evaluator.params.areaRng[0]:
                continue
            scores = np.array(e["dtScores"])
            matched = e["dtMatches"][0] > 0
            ignored = e["dtIgnore"][0].astype(bool)
            keep = (scores >= APP_CONFIDENCE) & ~ignored
            tp += int((matched & keep).sum())
            fp += int((~matched & keep).sum())
            n_gt += int((~np.array(e["gtIgnore"]).astype(bool)).sum())
        out[name] = {"AP": ap, "AP50": ap50, "pr_curve_iou50": p50,
                     "precision_at_app_conf": tp / (tp + fp) if tp + fp else float("nan"),
                     "recall_at_app_conf": tp / n_gt if n_gt else float("nan"), "gt_instances": n_gt}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the clothing detector on Fashionpedia val.")
    parser.add_argument("--prepare", action="store_true", help="extract the validation images from the zip")
    parser.add_argument("--limit", type=int, help="only the first N images (quick test)")
    args = parser.parse_args()
    if args.prepare:
        prepare_images()
        return

    images = sorted(json.loads(ANNOTATIONS.read_text(encoding="utf-8"))["images"], key=lambda im: im["id"])
    if args.limit:
        images = images[:args.limit]
    print(f"Running the detector on {len(images)} Fashionpedia validation images (cached results are reused) ...")
    detections = run_detector(images)
    image_ids = [im["id"] for im in images]
    print(f"{len(detections)} detections ({len(detections) / len(images):.1f} per image) at confidence >= {EVAL_CONFIDENCE}")

    rows, curves = [], {}
    evaluations = [("groups", GROUPS, FASHIONPEDIA_TO_GROUP, config.DETECTOR_CLASS_TO_GROUP, []),
                   ("top split", SPLIT, FASHIONPEDIA_TO_SPLIT, DETECTOR_TO_SPLIT, SPLIT_IGNORED)]
    for eval_name, names, fp_map, det_map, ignored in evaluations:
        gt = build_ground_truth(image_ids, names, fp_map, ignored)
        results = {iou_type: per_category(evaluate(gt, detections, names, det_map, iou_type), names)
                   for iou_type in ("bbox", "segm")}
        for name in names:
            box, mask = results["bbox"][name], results["segm"][name]
            rows.append({"evaluation": eval_name, "group": name,
                         "mapping": "clean" if name in CLEAN_GROUPS else "approximate",
                         "gt_instances": box["gt_instances"],
                         "box_AP": box["AP"], "box_AP50": box["AP50"], "mask_AP": mask["AP"], "mask_AP50": mask["AP50"],
                         f"box_precision@{APP_CONFIDENCE}": box["precision_at_app_conf"],
                         f"box_recall@{APP_CONFIDENCE}": box["recall_at_app_conf"]})
            if eval_name == "groups":
                curves[name] = (box["pr_curve_iou50"], mask["pr_curve_iou50"])

    table = pd.DataFrame(rows)
    clean = table[(table.evaluation == "groups") & table.group.isin(CLEAN_GROUPS)]
    mean_row = {"evaluation": "groups", "group": "mean of 4 clean groups", "mapping": "clean",
                "gt_instances": int(clean.gt_instances.sum())}
    for column in table.columns[4:]:
        mean_row[column] = clean[column].mean()
    table = pd.concat([table, pd.DataFrame([mean_row])], ignore_index=True)
    table.insert(0, "images", len(images))
    numeric = table.select_dtypes("float").columns
    table[numeric] = table[numeric].round(3)
    print("\n" + table.to_string(index=False))

    # Quick tests (--limit) go to outputs/, so only full results end up in reports/figures/.
    out_dir = config.OUTPUTS_DIR / "phase6" if args.limit else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_first{args.limit}" if args.limit else ""
    table_path = free_path(out_dir / f"detection_fashionpedia{suffix}.csv")
    table.to_csv(table_path, index=False)

    # Precision-recall curves at IoU 0.5, boxes and masks.
    recall_points = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (title, index) in zip(axes, [("boxes", 0), ("masks", 1)]):
        for name in GROUPS:
            curve = curves[name][index]
            valid = curve > -1
            style = "-" if name in CLEAN_GROUPS else "--"
            ap50 = table[(table.evaluation == "groups") & (table.group == name)][f"{'box' if index == 0 else 'mask'}_AP50"].iloc[0]
            ax.plot(recall_points[valid], curve[valid], style, label=f"{name} (AP50 {ap50:.2f})")
        ax.set_title(f"Fashionpedia val, {title}, IoU 0.5")
        ax.set_xlabel("recall")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("precision")
    fig.tight_layout()
    figure_path = free_path(out_dir / f"detection_fashionpedia_pr{suffix}.png")
    fig.savefig(figure_path, dpi=120)
    print(f"\n-> {table_path}\n-> {figure_path}")


if __name__ == "__main__":
    main()
