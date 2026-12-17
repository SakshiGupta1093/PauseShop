"""
Phase 6: retrieval evaluation, judged by hand and blind.

For every garment in a set of frames, six top-5 result lists are computed. Each switches one part of the
system off; everything else stays as in the app (pauseshop/config.py):
    full             cut-out (background removed), person trimming, garment-group filter, kidswear filter,
                     text + image search (TEXT_WEIGHT)
    no_bg_removal    the plain box crop, original background included, for embedding, description and search
    no_trimming      the garment mask is not trimmed to its wearer
    no_group_filter  search the whole (adult) catalog, not only the garment's group
    no_kids_filter   kids' products allowed
    image_only       the image embedding alone, no description text in the query

Pooled, blind judging: the products of all six lists are pooled per garment, so every garment+product
pair is judged once and its label counts for every list that contains it. judge.html shows each garment
(outlined in its frame + a close crop) with its pooled products in random order: no setting names, scores,
descriptions or detector labels, so the judge cannot tell which setting found what. Which setting returned
which product is kept in lists.csv, which the page never loads. 10 garments come back at the end, products
reshuffled and unannounced, to measure the judge's self-agreement.

Judging rules (user decisions, also on the page): relevant = same type family + roughly the same colour + an
adult product (kids' products are never relevant: the scenario is shopping for what an adult on screen wears).
An outline covering two garments is judged as the garment covering most of it; flagged only if about half/half.

Subcommands (from the repo root):
    prepare --frames eval/eval_frames.txt --out eval/retrieval_test
        runs the six variants; writes garments.csv, lists.csv, judging_items.csv, run_info.txt,
        labels_template.csv, judge.html and label_sheet_*.jpg (crops for drawing up reference labels)
    labels-sheet --run DIR --labels FILE
        checks the label file (columns, one row per garment, only words the scoring knows) and draws the
        review sheet: every garment crop with its reference labels written under it
    score --run DIR --judgments FILE [--labels FILE] [--out DIR]
        per setting: P@5, good-list rate (>= 3 of 5 relevant, the tuning rule) and hit@5; paired
        differences with the full system (bootstrap 95% CI over frames + sign test); the "no good match"
        cutoff check; skipped garments; self-agreement; with labels also description accuracy and the
        automatic both@5 of Phase 4. Default output folder: reports/figures (never overwriting).
    synthetic-judgments --run DIR --labels FILE
        FOR TESTING THE SCRIPTS ONLY: fake judgments made from the reference labels (no human involved).

Commit garments.csv, lists.csv, judging_items.csv, the judgments and the labels; not judge.html
(it embeds catalog photos and frames, several MB).
"""
import argparse
import base64
import hashlib
import json
import math
import random
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pauseshop import config
from pauseshop.files import free_path

SETTINGS = ["full", "no_bg_removal", "no_trimming", "no_group_filter", "no_kids_filter", "image_only"]
REPEATS = 10                  # garments shown twice, for self-agreement
SEED = 5330                   # fixed random seed: the same run always gives the same page
GOOD_LIST = 3                 # a list is "good" with at least 3 of 5 relevant products (same rule as tuning)
OUTLINE_BGR = (255, 0, 255)   # magenta outline: stands out on the film's colours
LABEL_COLUMNS = ["row", "frame", "garment", "ref_type", "is_outerwear", "ok_clip_types", "ok_article_types",
                 "ok_colours", "ok_patterns", "note"]   # same columns as eval/tuning_garment_labels.csv


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def read_frame_list(path: Path) -> list[Path]:
    lines = Path(path).read_text().splitlines()
    return [config.ROOT_DIR / line.strip() for line in lines if line.strip() and not line.startswith("#")]


def jpeg_data_url(image_bgr: np.ndarray, quality: int = 82) -> str:
    ok, data = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(data.tobytes()).decode("ascii")


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    interpolation = cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_LINEAR   # shrink vs enlarge
    return cv2.resize(image, (width, max(1, round(image.shape[0] * width / image.shape[1]))), interpolation=interpolation)


def outlined(frame: np.ndarray, mask: np.ndarray, thickness: int) -> np.ndarray:
    """The frame with the garment's outline drawn on it (what the judge looks at)."""
    canvas = frame.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (0, 0, 0), thickness + 3)      # dark rim, visible on light areas
    cv2.drawContours(canvas, contours, -1, OUTLINE_BGR, thickness)
    return canvas


def close_crop(frame: np.ndarray, box: tuple, padding: float = 0.15) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad_x, pad_y = int((x2 - x1) * padding), int((y2 - y1) * padding)
    return frame[max(0, y1 - pad_y):min(height, y2 + pad_y), max(0, x1 - pad_x):min(width, x2 + pad_x)]


def split(cell) -> set:
    """'Jackets|Blazers' -> {'Jackets', 'Blazers'} (empty for blanks)."""
    return set(str(cell).split("|")) if isinstance(cell, str) and cell else set()


# ---------------------------------------------------------------------------
# prepare: run the six variants, write the key files and the judging page
# ---------------------------------------------------------------------------

def prepare(frames_file: Path, out: Path) -> None:
    from pauseshop.catalog import CatalogSearch, fuse_query, is_good_match, is_kidswear
    from pauseshop.describe import GarmentDescriber
    from pauseshop.detection import ClothingDetector, PersonSegmenter
    from pauseshop.embeddings import ClipEmbedder, bgr_to_pil
    from pauseshop.garments import extract_garments

    out = free_path(out)          # never overwrite an earlier run
    (out / "visuals").mkdir(parents=True)
    frames = read_frame_list(frames_file)
    print(f"Preparing {len(frames)} frames from {frames_file} -> {out}")

    detector, people = ClothingDetector(), PersonSegmenter()
    embedder = ClipEmbedder()
    describer = GarmentDescriber(embedder)
    search = CatalogSearch(filter_by_group=True, exclude_kidswear=True)          # the app's search
    search_with_kids = CatalogSearch(filter_by_group=True, exclude_kidswear=False)
    products = search.products.set_index("id")
    kids = set(search.products.loc[is_kidswear(search.products), "id"])
    weight = config.TEXT_WEIGHT

    def query(image_embedding, text_embedding, fuse=True):
        return fuse_query(image_embedding, text_embedding, weight) if fuse else image_embedding

    garment_rows, list_rows, visuals = [], [], {}
    for frame_path in frames:
        frame = cv2.imread(str(frame_path))
        detections = detector.detect(frame)
        person_masks = people.segment(frame)
        # The app's garments (trimming + wearer check as configured) and the untrimmed version.
        full = extract_garments(frame, detections, person_masks, trim_to_person=config.TRIM_MASKS_TO_PERSON,
                                require_wearer=config.REQUIRE_WEARER)
        untrimmed = extract_garments(frame, detections, person_masks, trim_to_person=False,
                                     require_wearer=config.REQUIRE_WEARER)
        if not full:
            continue
        # One CLIP call per frame: cut-out, box crop and untrimmed cut-out of every garment.
        crops = [c for g, u in zip(full, untrimmed) for c in (g.cutout, g.box_crop, u.cutout)]
        image_embeddings = embedder.embed_images([bgr_to_pil(c) for c in crops])
        for i, (garment, plain) in enumerate(zip(full, untrimmed)):
            group = config.DETECTOR_CLASS_TO_GROUP[garment.detection.label]
            cut, box, cut_untrimmed = (image_embeddings[3 * i + j][None, :] for j in range(3))
            descriptions = [describer.describe(e, group) for e in (cut, box, cut_untrimmed)]
            texts = describer.embed_phrases([d.text for d in descriptions])
            text_cut, text_box, text_untrimmed = (texts[j][None, :] for j in range(3))
            lists = {
                "full": search.search(query(cut, text_cut, config.FUSE_TEXT_WITH_IMAGE), group),
                "no_bg_removal": search.search(query(box, text_box, config.FUSE_TEXT_WITH_IMAGE), group),
                "no_trimming": search.search(query(cut_untrimmed, text_untrimmed, config.FUSE_TEXT_WITH_IMAGE), group),
                "no_group_filter": search.search(query(cut, text_cut, config.FUSE_TEXT_WITH_IMAGE), None),
                "no_kids_filter": search_with_kids.search(query(cut, text_cut, config.FUSE_TEXT_WITH_IMAGE), group),
                "image_only": search.search(cut, group),
            }
            best_image = search.best_image_score(cut, group)
            if garment.skip_reason:
                status = "skipped"
            else:
                status = "shown" if is_good_match(best_image) else "no_good_match"
            gid = f"G{len(garment_rows) + 1:03d}"
            d = descriptions[0]
            x1, y1, x2, y2 = garment.detection.box
            garment_rows.append({
                "garment_id": gid, "frame": frame_path.relative_to(config.ROOT_DIR).as_posix(),
                "frame_name": frame_path.stem, "garment": i + 1,
                "detector_label": garment.detection.label, "detector_confidence": round(garment.detection.confidence, 3),
                "group": group, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "area_pct": round(100 * garment.area_fraction, 2), "pieces": garment.pieces,
                "worn_pct": round(100 * garment.worn_share, 1) if garment.worn_share is not None else None,
                "trim_changed": int(garment.detection.mask.sum()) != int(plain.detection.mask.sum()),
                "skip_reason": garment.skip_reason or "", "status_full": status,
                "best_image_score": round(best_image, 4),
                "desc_type": d.garment_type, "desc_type_score": round(d.type_score, 3),
                "desc_colour": d.colour, "desc_pattern": d.pattern, "desc_text": d.text,
                "desc_outerwear": "yes" if d.is_outerwear else "no",
                "desc_text_no_bg_removal": descriptions[1].text,
            })
            for setting, found in lists.items():
                for rank, p in enumerate(found, start=1):
                    pid = int(p["id"])
                    list_rows.append({"garment_id": gid, "setting": setting, "rank": rank, "product_id": pid,
                                      "similarity": round(p["similarity"], 4), "name": p["productDisplayName"],
                                      "article_type": p["articleType"], "base_colour": p["baseColour"],
                                      "product_group": products.loc[pid, "garment_group"],
                                      "gender": p["gender"], "kidswear": pid in kids})
            # What the judge sees: the frame with the (trimmed) outline, and a close crop with the outline.
            # Also saved to visuals/, for the label sheets.
            frame_view = resize_to_width(outlined(frame, garment.detection.mask, 4), 720)
            crop_view = resize_to_width(close_crop(outlined(frame, garment.detection.mask, 3), garment.detection.box), 360)
            cv2.imwrite(str(out / "visuals" / f"{gid}_frame.jpg"), frame_view, [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(out / "visuals" / f"{gid}_crop.jpg"), crop_view, [cv2.IMWRITE_JPEG_QUALITY, 85])
            visuals[gid] = {"frame": jpeg_data_url(frame_view), "crop": jpeg_data_url(crop_view)}
        print(f"  {frame_path.name}: {len(full)} garments", flush=True)

    garments = pd.DataFrame(garment_rows)
    lists = pd.DataFrame(list_rows)
    garments.to_csv(out / "garments.csv", index=False)
    lists.to_csv(out / "lists.csv", index=False)

    # Judging order: garments shuffled, each with its pooled products shuffled; then the repeats.
    rng = random.Random(SEED)
    order = list(garments["garment_id"])
    rng.shuffle(order)
    pools = {gid: sorted(set(part["product_id"])) for gid, part in lists.groupby("garment_id")}
    items = []
    for gid in order:
        pool = pools[gid][:]
        rng.shuffle(pool)
        items.append({"garment_id": gid, "repeat": 0, "products": pool})
    for gid in rng.sample(order, min(REPEATS, len(order))):
        pool = pools[gid][:]
        rng.shuffle(pool)
        items.append({"garment_id": gid, "repeat": 1, "products": pool})
    pd.DataFrame([{"item": n + 1, "garment_id": it["garment_id"], "repeat": it["repeat"],
                   "products": "|".join(map(str, it["products"]))} for n, it in enumerate(items)]
                 ).to_csv(out / "judging_items.csv", index=False)

    product_info = {}
    for pid in sorted(set(lists["product_id"])):
        image_path = config.CATALOG_IMAGES_DIR / f"{pid}.jpg"
        product_info[str(pid)] = {"img": "data:image/jpeg;base64," + base64.b64encode(image_path.read_bytes()).decode("ascii"),
                                  "name": products.loc[pid, "productDisplayName"]}
    write_judging_page(out, items, visuals, product_info)

    # Reference-label template + crop sheets to draw them up from (no pipeline output on them).
    template = pd.DataFrame({"row": garments["garment_id"], "frame": garments["frame_name"], "garment": garments["garment"]})
    for column in LABEL_COLUMNS[3:]:
        template[column] = ""
    template.to_csv(out / "labels_template.csv", index=False)
    save_label_sheets(out, garments, labels=None)

    n_pairs = sum(len(p) for p in pools.values())
    info = [f"frames file: {frames_file} ({len(frames)} frames)", f"garments: {len(garments)} "
            f"({(garments.status_full == 'skipped').sum()} skipped by the app, still judged)",
            f"products to judge: {n_pairs} unique garment+product pairs (+ repeats: "
            f"{sum(len(it['products']) for it in items if it['repeat'])}), instead of {len(garments) * 30} without pooling",
            f"settings: {', '.join(SETTINGS)}", f"config: TRIM_MASKS_TO_PERSON={config.TRIM_MASKS_TO_PERSON} "
            f"REQUIRE_WEARER={config.REQUIRE_WEARER} FUSE_TEXT_WITH_IMAGE={config.FUSE_TEXT_WITH_IMAGE} "
            f"TEXT_WEIGHT={config.TEXT_WEIGHT} NO_GOOD_MATCH_SCORE={config.NO_GOOD_MATCH_SCORE}",
            f"seed: {SEED}, repeats: {REPEATS}"]
    (out / "run_info.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info))
    print(f"-> {out / 'judge.html'} ({(out / 'judge.html').stat().st_size / 1e6:.1f} MB)")


def write_judging_page(out: Path, items: list[dict], visuals: dict, product_info: dict) -> None:
    data = {
        "run": out.name,
        # Progress is saved in the browser under this key; a different run gets a different key.
        "storageKey": "pauseshop-judging-" + hashlib.sha1(json.dumps(items).encode()).hexdigest()[:12],
        "items": [{"gid": it["garment_id"], "repeat": it["repeat"], "products": [str(p) for p in it["products"]]}
                  for it in items],
        "visuals": visuals,
        "products": product_info,
    }
    payload = json.dumps(data).replace("</", "<\\/")    # keep "</script>" out of the embedded JSON
    (out / "judge.html").write_text(JUDGE_HTML.replace("__DATA__", payload), encoding="utf-8")


JUDGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PauseShop relevance judging</title>
<style>
  body { margin: 0; font-family: system-ui, "Segoe UI", sans-serif; background: #f4f5f7; color: #1d2330; }
  header { position: sticky; top: 0; z-index: 2; display: flex; gap: 12px; align-items: center; padding: 10px 18px;
           background: #fff; border-bottom: 1px solid #ddd; }
  header b { font-size: 17px; }
  #progress { color: #555; min-width: 210px; }
  progress { width: 180px; }
  button { font: inherit; padding: 6px 12px; border: 1px solid #bbb; border-radius: 8px; background: #fff; cursor: pointer; }
  button.primary { background: #e63962; border-color: #e63962; color: #fff; font-weight: 600; }
  .rule { margin: 12px 18px; padding: 10px 14px; background: #fff8e6; border: 1px solid #f1d58a; border-radius: 10px; }
  main { display: grid; grid-template-columns: 380px 1fr; gap: 18px; padding: 0 18px 30px; align-items: start; }
  .garment { position: sticky; top: 64px; background: #fff; border: 1px solid #ddd; border-radius: 12px; padding: 12px; }
  .garment img { display: block; max-width: 100%; border-radius: 6px; margin-bottom: 10px; }
  .garment #crop { max-height: 330px; margin: 0 auto 10px; }
  .flag { display: flex; gap: 8px; align-items: flex-start; padding: 8px; border-radius: 8px; background: #f4f5f7; cursor: pointer; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
  .grid.flagged { opacity: 0.25; pointer-events: none; }
  .card { background: #fff; border: 3px solid #ddd; border-radius: 10px; padding: 8px; cursor: pointer; user-select: none; position: relative; }
  .card img { display: block; width: 120px; height: 160px; object-fit: contain; margin: 0 auto 6px; background: #fff; }
  .card .name { font-size: 12.5px; line-height: 1.25; }
  .card.relevant { border-color: #1f9d55; background: #eefaf2; }
  .card.relevant::after { content: "\2713 relevant"; position: absolute; top: 6px; right: 8px; color: #1f9d55; font-weight: 700; font-size: 13px; }
  #finished { margin: 40px auto; max-width: 600px; text-align: center; font-size: 18px; background: #fff; padding: 30px; border-radius: 12px; }
  .muted { color: #666; font-size: 13px; }
</style>
</head>
<body>
<header>
  <b>PauseShop judging</b>
  <span id="progress"></span>
  <progress id="bar" value="0" max="1"></progress>
  <button id="prev">&larr; Previous</button>
  <button id="next" class="primary">Next garment &rarr;</button>
  <button id="export">Export CSV</button>
</header>
<div class="rule">
  Click every product that is <b>relevant</b>: the <b>same type</b> of garment as the outlined one,
  <b>roughly the same colour</b>, and <b>made for adults</b>. Unmarked products count as not relevant once you go on.
  <span class="muted">Keys: &rarr; or Enter = next, &larr; = previous. Your progress is saved in this browser.</span>
  <details open><summary class="muted">Judging guide (the same rules for every garment)</summary>
    <ul class="muted">
      <li>Same type = same family: T-shirt / polo / top &middot; shirt / blouse &middot; sweater / sweatshirt / hoodie /
        cardigan &middot; jacket / coat / blazer &middot; jeans / trousers &middot; track pants / joggers &middot;
        shorts &middot; skirt &middot; dress / jumpsuit.</li>
      <li>Roughly the same colour = the same main colour family (navy &asymp; dark blue, black &asymp; charcoal,
        beige &asymp; cream &asymp; khaki). For patterned garments, judge the main colour.</li>
      <li><b>Kids' products are never relevant</b>, even when type and colour fit: we are shopping for what an adult
        on screen wears. Look for Kids / Boys / Girls / Teens / Infant / Baby in the name.</li>
      <li><b>Outline covering two garments</b> (e.g. a T-shirt plus the open jacket around it): judge it as the garment
        that covers most of the outline. Tick the flag only when the two are roughly half and half.</li>
      <li>Judge from the photo and the name together (catalog photos are tiny).</li>
    </ul>
  </details>
</div>
<main id="work">
  <div class="garment">
    <img id="frame" alt="frame with the garment outlined">
    <img id="crop" alt="close-up of the garment">
    <label class="flag"><input type="checkbox" id="flag">
      <span>Not a real garment, or the outline is wrong: mostly background, or two garments in roughly equal
        parts (if one garment covers most of it, judge that one). Skips its products.</span></label>
  </div>
  <div id="grid" class="grid"></div>
</main>
<div id="finished" hidden>All garments are judged. Click <b>Export CSV</b> and keep the file.<br>
  <span class="muted">You can still go back with &larr; Previous.</span></div>
<script type="application/json" id="data">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("data").textContent);
const items = DATA.items;
let state = JSON.parse(localStorage.getItem(DATA.storageKey) || "null") || { index: 0, items: {} };

const $ = (id) => document.getElementById(id);
function save() { localStorage.setItem(DATA.storageKey, JSON.stringify(state)); }
function itemState(n) { return state.items[n] || (state.items[n] = { done: false, flag: false, relevant: [] }); }
function doneCount() { return items.filter((_, n) => state.items[n] && state.items[n].done).length; }

function render() {
  const finished = state.index >= items.length;
  $("work").hidden = finished;
  $("finished").hidden = !finished;
  $("progress").textContent = `Garment ${Math.min(state.index + 1, items.length)} of ${items.length} · ${doneCount()} done`;
  $("bar").value = doneCount() / items.length;
  if (finished) return;
  const item = items[state.index], s = itemState(state.index);
  $("frame").src = DATA.visuals[item.gid].frame;
  $("crop").src = DATA.visuals[item.gid].crop;
  $("flag").checked = s.flag;
  const grid = $("grid");
  grid.classList.toggle("flagged", s.flag);
  grid.replaceChildren(...item.products.map((pid) => {
    const card = document.createElement("div");
    card.className = "card" + (s.relevant.includes(pid) ? " relevant" : "");
    card.dataset.pid = pid;
    const img = document.createElement("img");
    img.src = DATA.products[pid].img;
    img.alt = "";
    const name = document.createElement("div");
    name.className = "name";
    name.textContent = DATA.products[pid].name;
    card.append(img, name);
    card.addEventListener("click", () => {
      s.relevant = s.relevant.includes(pid) ? s.relevant.filter((p) => p !== pid) : [...s.relevant, pid];
      card.classList.toggle("relevant");
      save();
    });
    return card;
  }));
  window.scrollTo(0, 0);
}

function go(step) {
  if (step > 0 && state.index < items.length) itemState(state.index).done = true;   // moving on = judged
  state.index = Math.max(0, Math.min(items.length, state.index + step));
  save();
  render();
}

// One row per product shown: item, garment, repeat, product, relevant (0/1), garment flag (0/1).
function buildCsv() {
  const lines = ["item,garment_id,repeat,product_id,relevant,garment_flag"];
  items.forEach((item, n) => {
    const s = state.items[n];
    if (!s || !s.done) return;
    for (const pid of item.products) {
      lines.push([n + 1, item.gid, item.repeat, pid, s.flag ? "" : (s.relevant.includes(pid) ? 1 : 0), s.flag ? 1 : 0].join(","));
    }
  });
  return lines.join("\n") + "\n";
}
window.buildCsv = buildCsv;   // handy for checking from the console

$("flag").addEventListener("change", () => {
  const s = itemState(state.index);
  s.flag = $("flag").checked;
  $("grid").classList.toggle("flagged", s.flag);
  save();
  $("flag").blur();   // give the keyboard back: arrow keys / Enter move on again
});
$("next").addEventListener("click", () => go(1));
$("prev").addEventListener("click", () => go(-1));
$("export").addEventListener("click", () => {
  const missing = items.length - doneCount();
  if (missing && !confirm(`${missing} garments are not judged yet. Export what is done so far?`)) return;
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([buildCsv()], { type: "text/csv" }));
  link.download = `judgments_${DATA.run}.csv`;
  link.click();
});
document.addEventListener("keydown", (e) => {
  if (e.repeat) return;               // a held-down key must not race through the garments
  // preventDefault also stops Enter from "clicking" a focused button a second time.
  if (e.key === "ArrowRight" || e.key === "Enter") { e.preventDefault(); go(1); }
  if (e.key === "ArrowLeft") { e.preventDefault(); go(-1); }
});
render();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Reference labels: format check, crops to draw them up from, and the review sheet with the labels
# ---------------------------------------------------------------------------

def check_labels(garments: pd.DataFrame, labels: pd.DataFrame) -> list[str]:
    """
    Every problem in a reference-label file, as readable lines (empty list = fine). Checks: the columns,
    one row per garment of the run, and that every word is one the scoring can use: CLIP type words of
    the garment's group (pauseshop/describe.py), catalog article types and colours, the pattern words.
    """
    from pauseshop.describe import GARMENT_TYPES, PATTERNS
    catalog = pd.read_csv(config.INDEX_PRODUCTS_CSV, usecols=["articleType", "baseColour"])
    article_types, colours = set(catalog.articleType.dropna()), set(catalog.baseColour.dropna())
    problems = []
    if list(labels.columns) != LABEL_COLUMNS:
        return [f"columns should be {LABEL_COLUMNS}, found {list(labels.columns)}"]
    missing = set(garments.garment_id) - set(labels.row)
    extra = set(labels.row) - set(garments.garment_id)
    duplicates = set(labels.row[labels.row.duplicated()])
    for name, ids in [("no label row for", missing), ("label row for an unknown garment", extra), ("two label rows for", duplicates)]:
        if ids:
            problems.append(f"{name}: {', '.join(sorted(ids))}")
    info = garments.set_index("garment_id")
    for lab in labels.itertuples():
        if lab.row not in info.index:
            continue
        g = info.loc[lab.row]
        where = f"{lab.row} ({g.frame_name} #{g.garment})"
        if str(lab.frame) != g.frame_name or int(lab.garment) != int(g.garment):
            problems.append(f"{where}: frame/garment columns say {lab.frame} #{lab.garment}")
        if not isinstance(lab.ref_type, str) or not lab.ref_type.strip():
            problems.append(f"{where}: ref_type is empty")
            continue
        if lab.ref_type == "wrong_detection":
            continue                           # nothing else is needed for a false detection
        expected_outerwear = {"yes", "no", "unsure"} if g.group == "top" else {"-"}
        if lab.is_outerwear not in expected_outerwear:
            problems.append(f"{where}: is_outerwear '{lab.is_outerwear}' should be one of {sorted(expected_outerwear)}")
        checks = [("ok_clip_types", set(GARMENT_TYPES[g.group]), f"CLIP type words of group '{g.group}'"),
                  ("ok_article_types", article_types, "catalog article types"),
                  ("ok_colours", colours, "catalog colours"),
                  ("ok_patterns", set(PATTERNS), "pattern words")]
        for column, allowed, what in checks:
            words = split(getattr(lab, column))
            if not words:
                problems.append(f"{where}: {column} is empty")
            elif words - allowed:
                problems.append(f"{where}: {column} has {sorted(words - allowed)}, not among the {what}")
    return problems

def save_label_sheets(run: Path, garments: pd.DataFrame, labels: pd.DataFrame | None, per_sheet: int = 10) -> list[Path]:
    """Two garments per row: frame thumbnail with the outline, the close crop, and a caption."""
    tile_w, tile_h, caption_h = 760, 300, 0 if labels is None else 178
    tiles = []
    label_rows = labels.fillna("").set_index("row") if labels is not None else None   # blank, not "nan"
    for g in garments.itertuples():
        # The same images the judge sees (saved by prepare).
        tile = np.full((tile_h + caption_h, tile_w, 3), 255, np.uint8)
        thumb = cv2.imread(str(run / "visuals" / f"{g.garment_id}_frame.jpg"))
        scale = min(430 / thumb.shape[1], 220 / thumb.shape[0])     # leave room for the caption below
        thumb = cv2.resize(thumb, (int(thumb.shape[1] * scale), int(thumb.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        tile[:thumb.shape[0], :thumb.shape[1]] = thumb
        crop = cv2.imread(str(run / "visuals" / f"{g.garment_id}_crop.jpg"))
        scale = min(320 / crop.shape[1], (tile_h - 10) / crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
        tile[:crop.shape[0], 435:435 + crop.shape[1]] = crop
        cv2.putText(tile, g.garment_id, (8, thumb.shape[0] + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        cv2.putText(tile, f"{g.frame_name.replace('tears_of_steel_720p_', '')} #{g.garment}", (8, thumb.shape[0] + 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1)
        if label_rows is not None and g.garment_id in label_rows.index:
            lab = label_rows.loc[g.garment_id]
            lines = [f"{lab.ref_type} | outerwear: {lab.is_outerwear} | pattern: {lab.ok_patterns}",
                     f"CLIP types: {lab.ok_clip_types}", f"catalog types: {lab.ok_article_types}",
                     f"colours: {lab.ok_colours}"]
            lines += textwrap.wrap(f"note: {lab.note}", 85, subsequent_indent="  ")[:2]   # note: up to 2 lines
            for n, line in enumerate(lines):
                colour = (90, 90, 90) if n >= 4 else (0, 0, 160)      # the note in grey
                cv2.putText(tile, str(line)[:85], (8, tile_h + 22 + 28 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile.shape[0] - 1), (200, 200, 200), 2)
        tiles.append(tile)
    paths = []
    for start in range(0, len(tiles), per_sheet):
        chunk = tiles[start:start + per_sheet]
        if len(chunk) % 2:
            chunk.append(np.full_like(chunk[0], 255))
        sheet = np.vstack([np.hstack(chunk[i:i + 2]) for i in range(0, len(chunk), 2)])
        kind = "label_sheet" if labels is None else "label_review"
        path = free_path(run / f"{kind}_{start // per_sheet + 1}.jpg")
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(path)
    print("-> " + ", ".join(p.name for p in paths))
    return paths


# ---------------------------------------------------------------------------
# score: the numbers
# ---------------------------------------------------------------------------

def bootstrap_ci(per_garment: pd.DataFrame, column: str, clusters: str = "frame", n: int = 2000) -> tuple[float, float]:
    """95% CI of the mean of `column`, resampling whole frames (garments of one frame are not independent)."""
    rng = np.random.default_rng(SEED)
    groups = [part[column].to_numpy() for _, part in per_garment.groupby(clusters)]
    if not groups:
        return float("nan"), float("nan")
    means = []
    for _ in range(n):
        picked = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        means.append(np.concatenate(picked).mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_test(differences: np.ndarray) -> float:
    """Two-sided exact sign test: are positive and negative differences equally likely? (ties dropped)"""
    plus, minus = int((differences > 0).sum()), int((differences < 0).sum())
    n = plus + minus
    if n == 0:
        return 1.0
    k = min(plus, minus)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(int), b.astype(int)
    observed = (a == b).mean()
    expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((observed - expected) / (1 - expected)) if expected < 1 else float("nan")


def score(run: Path, judgments_file: Path, labels_file: Path | None, out: Path) -> None:
    from scripts.compare_text_weights import COLOUR_TO_CATALOG
    garments = pd.read_csv(run / "garments.csv")
    lists = pd.read_csv(run / "lists.csv")
    judged = pd.read_csv(judgments_file)
    out.mkdir(parents=True, exist_ok=True)
    synthetic = "SYNTHETIC" in judgments_file.name.upper()     # test data: mark every output
    report = [f"run: {run}", f"judgments: {judgments_file}"]
    if synthetic:
        report.insert(0, "SYNTHETIC TEST JUDGMENTS (made from the labels, no human): NOT RESULTS")
    def say(line=""):
        report.append(line)
        print(line)

    first = judged[judged["repeat"] == 0]
    flags = first.groupby("garment_id")["garment_flag"].max()
    relevance = {(r.garment_id, r.product_id): int(r.relevant)
                 for r in first.itertuples() if r.garment_flag == 0 and not pd.isna(r.relevant)}

    # Which garments count: judged, not flagged as "not a real garment".
    garments["judged"] = garments["garment_id"].isin(flags.index)
    garments["flagged"] = garments["garment_id"].map(flags).fillna(0).astype(int) == 1
    say(f"garments: {len(garments)}, judged {garments.judged.sum()}, flagged as not a real garment / wrong outline: "
        f"{garments.flagged.sum()}")
    by_status = garments[garments.judged].groupby("status_full")["flagged"].agg(["size", "sum"])
    say("flagged per app status: " + ", ".join(f"{s} {r['sum']} of {r['size']}" for s, r in by_status.iterrows()))

    # Per garment and setting: relevance of the 5 products.
    rows = []
    for (gid, setting), part in lists.groupby(["garment_id", "setting"]):
        labels_5 = [relevance.get((gid, pid)) for pid in part.sort_values("rank")["product_id"]]
        if any(l is None for l in labels_5):
            continue                      # garment not judged, or flagged
        rel = np.array(labels_5)
        rows.append({"garment_id": gid, "setting": setting, "relevant": int(rel.sum()),
                     "p_at_5": rel.mean(), "good_list": int(rel.sum() >= GOOD_LIST), "hit_at_5": int(rel.any()),
                     "p_at_1": int(rel[0])})
    per = pd.DataFrame(rows).merge(garments[["garment_id", "frame", "status_full", "trim_changed", "best_image_score"]],
                                   on="garment_id")
    per.to_csv(free_path(out / "retrieval_per_garment.csv"), index=False)

    # Main results: garments the app searches (not skipped), judged and not flagged.
    main_set = per[per.status_full != "skipped"]
    def table(subset: pd.DataFrame) -> pd.DataFrame:
        full = subset[subset.setting == "full"].set_index("garment_id")
        out_rows = []
        for setting in SETTINGS:
            part = subset[subset.setting == setting].set_index("garment_id")
            row = {"setting": setting, "garments": len(part)}
            for metric in ["p_at_5", "good_list", "hit_at_5", "p_at_1"]:
                row[metric] = part[metric].mean()
                low, high = bootstrap_ci(part.reset_index(), metric)
                row[f"{metric}_ci"] = f"[{low:.2f}, {high:.2f}]"
            if setting != "full" and len(part):
                both = full.merge(part, left_index=True, right_index=True, suffixes=("_full", "_x"))
                diff = both["p_at_5_x"] - both["p_at_5_full"]
                tmp = pd.DataFrame({"frame": both["frame_full"], "d": diff,
                                    "g": both["good_list_x"] - both["good_list_full"]})
                low, high = bootstrap_ci(tmp, "d")
                row["p_at_5_diff_vs_full"] = diff.mean()
                row["p_at_5_diff_ci"] = f"[{low:.3f}, {high:.3f}]"
                row["good_list_diff_vs_full"] = tmp["g"].mean()
                low, high = bootstrap_ci(tmp, "g")
                row["good_list_diff_ci"] = f"[{low:.3f}, {high:.3f}]"
                row["garments_better/worse/same"] = f"{(diff > 0).sum()}/{(diff < 0).sum()}/{(diff == 0).sum()}"
                row["sign_test_p"] = sign_test(diff.to_numpy())
            out_rows.append(row)
        result = pd.DataFrame(out_rows)
        numeric = result.select_dtypes("float").columns
        result[numeric] = result[numeric].round(3)
        return result

    settings_table = table(main_set)
    say(f"\nRetrieval on {main_set.garment_id.nunique()} garments the app searches "
        f"(good list = at least {GOOD_LIST} of 5 relevant):")
    say(settings_table[["setting", "garments", "p_at_5", "good_list", "hit_at_5", "p_at_1"]].to_string(index=False))
    say("\nPaired differences with the full system (95% bootstrap CI over frames; sign test on per-garment P@5):")
    say(settings_table[settings_table.setting != "full"][["setting", "p_at_5_diff_vs_full", "p_at_5_diff_ci",
        "good_list_diff_vs_full", "good_list_diff_ci", "garments_better/worse/same", "sign_test_p"]].to_string(index=False))
    settings_table.to_csv(free_path(out / "retrieval_settings.csv"), index=False)

    trim_set = main_set[main_set.trim_changed]
    if trim_set.garment_id.nunique():
        trim_table = table(trim_set)
        say(f"\nOnly the {trim_set.garment_id.nunique()} garments whose mask trimming changed (full vs no_trimming):")
        say(trim_table[trim_table.setting.isin(["full", "no_trimming"])][["setting", "garments", "p_at_5", "good_list",
            "hit_at_5"]].to_string(index=False))
        trim_table.to_csv(free_path(out / "retrieval_trim_subset.csv"), index=False)
    save_settings_figure(settings_table, free_path(out / "retrieval_settings.png"), synthetic)

    # "No good match" cutoff, checked on the full system's lists, frozen value (not re-tuned here).
    full_lists = per[(per.setting == "full") & (per.status_full != "skipped")]
    cutoff = config.NO_GOOD_MATCH_SCORE
    hidden = full_lists.best_image_score < cutoff
    good = full_lists.good_list == 1
    say(f"\n'No good match' cutoff {cutoff} on {len(full_lists)} full-system lists: shown {(~hidden).sum()} "
        f"({(good & ~hidden).sum()} good, {(~good & ~hidden).sum()} bad), hidden {hidden.sum()} "
        f"({(good & hidden).sum()} good, {(~good & hidden).sum()} bad)")
    say(f"good-list rate of the lists the app shows: {good[~hidden].mean():.3f} (all lists: {good.mean():.3f})")
    sweep = []
    for c in np.round(np.arange(0.55, 0.86, 0.01), 2):
        h = full_lists.best_image_score < c
        sweep.append({"cutoff": c, "shown": int((~h).sum()), "good_shown": int((good & ~h).sum()),
                      "bad_hidden": int((~good & h).sum()), "good_hidden": int((good & h).sum()),
                      "share_good_kept": (good & ~h).sum() / max(1, good.sum()),
                      "share_bad_hidden": (~good & h).sum() / max(1, (~good).sum())})
    sweep = pd.DataFrame(sweep).round(3)
    sweep.to_csv(free_path(out / "cutoff_check.csv"), index=False)
    save_cutoff_figure(sweep, cutoff, free_path(out / "cutoff_check.png"), synthetic)
    # When good lists are rare the sweep says little, so also compare what the shown and hidden lists contained.
    split_table = cutoff_shown_vs_hidden(full_lists, cutoff)
    say("Shown vs hidden lists (relevant products, P@5, hit@5):")
    say(split_table.to_string(index=False))
    split_table.to_csv(free_path(out / "cutoff_shown_vs_hidden.csv"), index=False)
    save_cutoff_scatter(full_lists, cutoff, free_path(out / "cutoff_scatter.png"), synthetic)

    # Garments the app skips: would their lists have been bad?
    skipped = per[(per.setting == "full") & (per.status_full == "skipped")].merge(garments[["garment_id", "skip_reason"]])
    if len(skipped):
        skipped["reason"] = skipped.skip_reason.str.split(" \\(").str[0]
        say("\nSkipped garments (judged anyway): " + ", ".join(
            f"{reason}: {len(p)} garments, good lists {p.good_list.sum()}" for reason, p in skipped.groupby("reason")))
    flagged_skips = garments[garments.judged & (garments.status_full == "skipped")].copy()
    if len(flagged_skips):
        flagged_skips["reason"] = flagged_skips.skip_reason.str.split(" \\(").str[0]
        say("Skipped garments the judge flagged as not a real garment: " + ", ".join(
            f"{reason} {p.flagged.sum()}/{len(p)}" for reason, p in flagged_skips.groupby("reason")))

    # Self-agreement on the repeated garments.
    repeats = judged[judged["repeat"] == 1]
    if len(repeats):
        merged = repeats.merge(first, on=["garment_id", "product_id"], suffixes=("_2", "_1"))
        merged["same_flag"] = merged.garment_flag_2 == merged.garment_flag_1
        same_flag_garments = int(merged.groupby("garment_id")["same_flag"].all().sum())
        both = merged[(merged.garment_flag_1 == 0) & (merged.garment_flag_2 == 0)]
        a, b = both.relevant_1.to_numpy(), both.relevant_2.to_numpy()
        say(f"\nSelf-agreement on {repeats.garment_id.nunique()} repeated garments: "
            f"{(a == b).mean():.3f} of {len(both)} product labels identical, Cohen's kappa {cohen_kappa(a, b):.3f}; "
            f"flag identical for {same_flag_garments}/{repeats.garment_id.nunique()} garments")

    if labels_file is not None:
        score_with_labels(garments, lists, relevance, pd.read_csv(labels_file), COLOUR_TO_CATALOG, out, say)

    summary_path = free_path(out / "retrieval_summary.txt")
    summary_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\n-> results in {out} (summary: {summary_path.name})")


def score_with_labels(garments, lists, relevance, labels, colour_to_catalog, out, say) -> None:
    """Description accuracy and the automatic both@5 (Phase 4 metric) against the reference labels."""
    labels = labels.rename(columns={"row": "garment_id"})
    data = garments.merge(labels.drop(columns=["frame", "garment"]), on="garment_id")
    real = data[(data.ref_type != "wrong_detection") & (data.status_full != "skipped")].copy()
    real["type_ok"] = [t in split(ok) for t, ok in zip(real.desc_type, real.ok_clip_types)]
    real["colour_ok"] = [bool(colour_to_catalog[c] & split(ok)) for c, ok in zip(real.desc_colour, real.ok_colours)]
    real["pattern_ok"] = [p in split(ok) for p, ok in zip(real.desc_pattern, real.ok_patterns)]
    real["all_ok"] = real.type_ok & real.colour_ok & real.pattern_ok
    n = len(real)
    accuracy = pd.DataFrame([{"part": part, "correct": int(real[col].sum()), "garments": n, "accuracy": round(real[col].mean(), 3)}
                             for part, col in [("type", "type_ok"), ("colour", "colour_ok"), ("pattern", "pattern_ok"),
                                               ("whole description", "all_ok")]])
    say(f"\nDescription accuracy on {n} real garments the app searches (reference labels):")
    say(accuracy.to_string(index=False))
    tops = real[real.is_outerwear.isin(["yes", "no"])]
    if len(tops):
        detector = np.where(tops.detector_label.str.contains("outwear"), "yes", "no")
        say(f"Shirt vs jacket on {len(tops)} tops with a clear answer: detector right {(detector == tops.is_outerwear).sum()}, "
            f"CLIP description right {(tops.desc_outerwear == tops.is_outerwear).sum()}")
        accuracy = pd.concat([accuracy, pd.DataFrame([
            {"part": "outerwear yes/no: detector", "correct": int((detector == tops.is_outerwear).sum()), "garments": len(tops),
             "accuracy": round((detector == tops.is_outerwear).mean(), 3)},
            {"part": "outerwear yes/no: CLIP", "correct": int((tops.desc_outerwear == tops.is_outerwear).sum()),
             "garments": len(tops), "accuracy": round((tops.desc_outerwear == tops.is_outerwear).mean(), 3)}])])
    accuracy.to_csv(free_path(out / "description_accuracy.csv"), index=False)
    real[["garment_id", "frame_name", "garment", "detector_label", "ref_type", "desc_text", "type_ok", "colour_ok",
          "pattern_ok"]].to_csv(free_path(out / "description_per_garment.csv"), index=False)

    # Automatic both@5 (type AND colour fit the labels), per setting, and how often it agrees with the judge.
    lab = labels.set_index("garment_id")
    auto = lists[lists.garment_id.isin(real.garment_id)].copy()
    auto["type_fit"] = [a in split(lab.loc[g, "ok_article_types"]) for g, a in zip(auto.garment_id, auto.article_type)]
    auto["colour_fit"] = [c in split(lab.loc[g, "ok_colours"]) for g, c in zip(auto.garment_id, auto.base_colour)]
    # Kids' products never count, as in the human judging (only no_kids_filter can contain them).
    auto["both_fit"] = auto.type_fit & auto.colour_fit & ~auto.kidswear.astype(bool)
    both = auto.groupby("setting")["both_fit"].mean().reindex(SETTINGS).round(3)
    say("Automatic both@5 per setting (Phase 4 metric; kids' products count as not relevant): "
        + ", ".join(f"{s} {v}" for s, v in both.items()))
    auto["human"] = [relevance.get((g, p)) for g, p in zip(auto.garment_id, auto.product_id)]
    pairs = auto.dropna(subset=["human"]).drop_duplicates(["garment_id", "product_id"])
    if len(pairs):
        say(f"Automatic rule vs human judgment on {len(pairs)} unique pairs: agree {(pairs.both_fit == (pairs.human == 1)).mean():.3f}")


def rank_correlation(a: pd.Series, b: pd.Series) -> float:
    """Spearman's rank correlation, from pandas ranks (scipy is not installed)."""
    return float(a.rank().corr(b.rank()))


def cutoff_shown_vs_hidden(full_lists: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """The full system's lists split by the 'no good match' cutoff: how much relevant content each side had."""
    rows = []
    for name, part in [("shown (score >= cutoff)", full_lists[full_lists.best_image_score >= cutoff]),
                       ("hidden (score < cutoff)", full_lists[full_lists.best_image_score < cutoff])]:
        rows.append({"lists": name, "count": len(part), "relevant_products": int(part.relevant.sum()),
                     "p_at_5": round(part.p_at_5.mean(), 3), "hit_at_5": round(part.hit_at_5.mean(), 3),
                     "good_lists": int(part.good_list.sum())})
    table = pd.DataFrame(rows)
    # Does a higher best-image score go with more relevant products at all? (same value on both rows)
    table["rank_corr_score_vs_relevant"] = round(rank_correlation(full_lists.best_image_score, full_lists.relevant), 3)
    return table


def save_cutoff_scatter(full_lists: pd.DataFrame, cutoff: float, path: Path, synthetic: bool = False) -> None:
    """One dot per full-system list: its best image similarity (x) against the relevant products in its top 5 (y)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text, muted = "#191919", "#666666"                  # text inks; series colours only on the marks
    rng = np.random.default_rng(SEED)                   # small vertical jitter so equal counts don't hide each other
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    groups = [("shown by the app", full_lists.best_image_score >= cutoff, "#257de0", "o"),
              ("hidden as 'no good match'", full_lists.best_image_score < cutoff, "#f47230", "s")]
    for name, selected, colour, marker in groups:       # marker shape too, so the groups don't rely on colour alone
        part = full_lists[selected]
        jittered = part.relevant + rng.uniform(-0.15, 0.15, len(part))
        ax.scatter(part.best_image_score, jittered, s=64, c=colour, marker=marker, edgecolors="white",
                   linewidths=1.5, zorder=3, label=f"{name} ({len(part)} lists)")
    ax.axvline(cutoff, color=muted, ls="--", lw=1.2, zorder=2)
    ax.text(cutoff, 5.3, f" cutoff {cutoff}", color=muted, fontsize=9, va="center")
    ax.axhline(GOOD_LIST - 0.5, color="#bbbbbb", lw=1, ls=":", zorder=1)
    ax.text(ax.get_xlim()[0], GOOD_LIST - 0.38, f" good list: {GOOD_LIST} or more of 5", color=muted, fontsize=9)
    ax.set_ylim(-0.5, 5.6)
    ax.set_yticks(range(6))
    ax.set_xlabel("best image similarity of the list (the score the cutoff uses)", color=text)
    ax.set_ylabel("relevant products in the top 5 (judged)", color=text)
    rho = rank_correlation(full_lists.best_image_score, full_lists.relevant)
    ax.set_title(f"Similarity score vs judged relevance ({len(full_lists)} lists, rank correlation {rho:.2f})",
                 fontsize=11, color=text)
    ax.tick_params(colors=muted)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left", frameon=False, labelcolor=text)
    if synthetic:
        mark_synthetic(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def mark_synthetic(fig) -> None:
    """Big grey watermark on figures made from synthetic test judgments."""
    fig.text(0.5, 0.5, "SYNTHETIC TEST DATA", fontsize=40, color="grey", alpha=0.35, ha="center", va="center", rotation=20)


def save_settings_figure(table: pd.DataFrame, path: Path, synthetic: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [("p_at_5", "P@5"), ("good_list", "good-list rate (>= 3/5)"), ("hit_at_5", "hit@5")]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, (column, label) in enumerate(metrics):
        values = table[column].to_numpy()
        cis = np.array([[float(v) for v in c.strip("[]").split(",")] for c in table[f"{column}_ci"]])
        ax.bar(x + (k - 1) * 0.27, values, 0.27, label=label,
               yerr=[values - cis[:, 0], cis[:, 1] - values], capsize=3)
    ax.set_xticks(x, [s.replace("_", " ") for s in table.setting])
    ax.set_ylim(0, 1)
    ax.set_ylabel("share")
    ax.set_title(f"Retrieval per setting ({int(table.garments.iloc[0])} garments, 95% bootstrap CI over frames)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    if synthetic:
        mark_synthetic(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_cutoff_figure(sweep: pd.DataFrame, cutoff: float, path: Path, synthetic: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sweep.cutoff, sweep.share_good_kept, label="good lists still shown")
    ax.plot(sweep.cutoff, sweep.share_bad_hidden, label="bad lists hidden")
    ax.axvline(cutoff, color="grey", ls="--", label=f"app cutoff {cutoff}")
    ax.set_xlabel("'no good match' cutoff on the best image similarity")
    ax.set_ylabel("share of lists")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    if synthetic:
        mark_synthetic(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# synthetic-judgments: only to test the scripts end to end
# ---------------------------------------------------------------------------

def synthetic_judgments(run: Path, labels_file: Path) -> Path:
    """Judgments made from the reference labels (type AND colour fit, adult product), with 5% of repeat labels flipped."""
    lists = pd.read_csv(run / "lists.csv").drop_duplicates(["garment_id", "product_id"]).set_index(["garment_id", "product_id"])
    labels = pd.read_csv(labels_file).set_index("row")
    items = pd.read_csv(run / "judging_items.csv")
    rng = random.Random(SEED)
    rows = []
    for item in items.itertuples():
        lab = labels.loc[item.garment_id]
        flag = int(lab.ref_type == "wrong_detection")
        for pid in map(int, item.products.split("|")):
            p = lists.loc[(item.garment_id, pid)]
            rel = int(p.article_type in split(lab.ok_article_types) and p.base_colour in split(lab.ok_colours)
                      and not p.kidswear)
            if item.repeat and rng.random() < 0.05:
                rel = 1 - rel
            rows.append({"item": item.item, "garment_id": item.garment_id, "repeat": item.repeat, "product_id": pid,
                         "relevant": "" if flag else rel, "garment_flag": flag})
    path = free_path(run / "SYNTHETIC_judgments_for_testing.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"-> {path} (synthetic: made from the labels, NOT a human judgment)")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 retrieval evaluation (blind, pooled judging).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("labels-sheet")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--judgments", type=Path, required=True)
    p.add_argument("--labels", type=Path)
    p.add_argument("--out", type=Path, default=config.ROOT_DIR / "reports" / "figures")
    p = sub.add_parser("synthetic-judgments")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args.frames, args.out)
    elif args.command == "labels-sheet":
        garments, labels = pd.read_csv(args.run / "garments.csv"), pd.read_csv(args.labels)
        problems = check_labels(garments, labels)
        print("Label check: " + ("OK" if not problems else f"{len(problems)} problems\n  " + "\n  ".join(problems)))
        save_label_sheets(args.run, garments, labels)
    elif args.command == "score":
        if "SYNTHETIC" in args.judgments.name.upper() and args.out.resolve() == (config.ROOT_DIR / "reports" / "figures").resolve():
            raise SystemExit("Synthetic test judgments: give --out (e.g. a folder in outputs/), never reports/figures.")
        if args.labels is not None:
            problems = check_labels(pd.read_csv(args.run / "garments.csv"), pd.read_csv(args.labels))
            if problems:   # wrong words would silently count as "wrong" in the scores
                raise SystemExit("Fix the labels first (labels-sheet shows the same list):\n  " + "\n  ".join(problems))
        score(args.run, args.judgments, args.labels, args.out)
    else:
        synthetic_judgments(args.run, args.labels)


if __name__ == "__main__":
    main()
