"""
Pictures and charts for the poster (reports/poster/poster.html). Everything is made from the project's own
files, so the poster can only show real results:
    charts     retrieval.svg, detection.svg, speed.svg                    <- reports/figures/*.csv
    pipeline   pipeline_*.jpg: one test frame (301 s) through the steps  <- detector + person model
    trimming   trim_*.jpg: box crop / cut-out / cut-out trimmed to the wearer (203 s)
    examples   example_{good,failure}_crop.jpg + _tiles.png: a garment and the full system's 5 products,
               each marked with the blind judgment                        <- eval/retrieval_test/
    qr         qr_github.png: link to the GitHub repo (checked by decoding it again)
Files that already exist are skipped, never overwritten: delete one to make it again.

Run from the repo root:  python -m scripts.make_poster_figures
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from pauseshop import config

ASSETS = config.ROOT_DIR / "reports" / "poster" / "assets"
FIGURES = config.ROOT_DIR / "reports" / "figures"
RUN = config.ROOT_DIR / "eval" / "retrieval_test"
FRAMES = config.ROOT_DIR / "data" / "frames" / "tears_of_steel_720p"
REPO_URL = "https://github.com/SakshiGupta1093/PauseShop"

PIPELINE_EXAMPLE = ("tears_of_steel_720p_t0301.0s", 2)   # test garment G025: navy jacket, a good result
TRIM_EXAMPLE = ("tears_of_steel_720p_t0203.0s", 2)       # test garment G011: trimming removes the neighbour's hand
GOOD_EXAMPLE, FAILURE_EXAMPLE = "G025", "G016"            # judged 3/5 relevant and 0/5 relevant

# Colours: the first two validated categorical slots + text inks (see the dataviz notes in CLAUDE.md).
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
GOOD_GREEN, NOT_GREY = (10, 172, 35), (150, 150, 150)     # judged relevant / not relevant (RGB, for PIL)
APP_COLOURS = ["#ff4d6d", "#3fa7ff", "#ffb703", "#2ec4b6"] # the web player's outline colours
FONT_DIR = Path("C:/Windows/Fonts")
# Chart sizes in inches = the chart's slot on the poster in CSS px / 96 (the results column is about 270 px wide
# inside its card), so the browser shows each SVG at 1:1 and the font sizes below are the printed sizes.
CHART_SIZES = {"retrieval": (2.8, 1.45), "detection": (2.8, 0.98), "speed": (2.8, 0.86)}


def skip_if_exists(path: Path) -> bool:
    if path.exists():
        print(f"  exists, kept: {path.name}")
        return True
    return False


def hex_to_bgr(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i:i + 2], 16) for i in (5, 3, 1))


# ---------------------------------------------------------------------------
# Charts (SVG, text kept as text so it stays sharp in the PDF)
# ---------------------------------------------------------------------------

def chart_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "Arial"], "font.size": 9.5, "svg.fonttype": "none",
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": TEXT})
    return plt


def finish(fig, ax, path: Path) -> None:
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, transparent=True)
    print(f"  -> {path.name}")


def paired_bars(ax, labels, first, second, one_label_per_row=False):
    """Horizontal bars, two per row (blue = first measure, orange = second), values written at the bar ends.
    one_label_per_row: write "first / second" once per row (for values so close that two labels would collide).
    The legend is in the poster's HTML, next to the chart's heading, so it never covers a bar."""
    y = np.arange(len(labels))[::-1]                 # first row at the top
    height = 0.4
    gap = 0.018 * ax.get_xlim()[1]                   # space between a bar's end and its label
    for offset, values, colour in [(height / 2, first, BLUE), (-height / 2, second, ORANGE)]:
        bars = ax.barh(y + offset, values, height, color=colour, edgecolor="white", linewidth=1)
        if not one_label_per_row:
            for bar, value in zip(bars, values):
                ax.text(bar.get_width() + gap, bar.get_y() + bar.get_height() / 2, f"{value:.2f}",
                        va="center", fontsize=8, color=TEXT)
    if one_label_per_row:
        for yi, a, b in zip(y, first, second):
            ax.text(max(a, b) + gap, yi, f"{a:.2f} / {b:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, labels, fontsize=9, color=TEXT)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)


def retrieval_chart(path: Path) -> None:
    """Full system vs each part switched off: P@5 (blue) and hit@5 (orange) on the 35 judged test garments."""
    if skip_if_exists(path):
        return
    plt = chart_style()
    table = pd.read_csv(FIGURES / "retrieval_settings.csv")
    names = {"full": "Full system", "no_bg_removal": "− background removal", "no_trimming": "− person trimming",
             "no_group_filter": "− garment-group filter", "no_kids_filter": "− kids' filter",
             "image_only": "− text in the query"}
    # A star marks settings significantly worse than the full system (sign test p < 0.05).
    labels = [names[s] + (" *" if p < 0.05 else "") for s, p in zip(table.setting, table.sign_test_p.fillna(1))]
    fig, ax = plt.subplots(figsize=CHART_SIZES["retrieval"])
    ax.set_xlim(0, 0.44)
    paired_bars(ax, labels, table.p_at_5, table.hit_at_5)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.get_yticklabels()[0].set_fontweight("bold")
    finish(fig, ax, path)
    plt.close(fig)


def detection_chart(path: Path) -> None:
    """Detector on Fashionpedia validation: box AP50 (blue) and mask AP50 (orange) per garment group."""
    if skip_if_exists(path):
        return
    plt = chart_style()
    table = pd.read_csv(FIGURES / "detection_fashionpedia.csv")
    rows = table[table.evaluation == "groups"].set_index("group")
    groups = ["trousers", "dress", "shorts", "skirt", "top"]
    labels = ["trousers", "dress", "shorts", "skirt", "top*"]
    fig, ax = plt.subplots(figsize=CHART_SIZES["detection"])
    ax.set_xlim(0, 1.27)                             # room for the "box / mask" labels
    paired_bars(ax, labels, rows.loc[groups, "box_AP50"], rows.loc[groups, "mask_AP50"], one_label_per_row=True)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    finish(fig, ax, path)
    plt.close(fig)


def speed_chart(path: Path) -> None:
    """Seconds per pause on the CPU laptop, by number of garments searched (median, bar = middle 50% of runs)."""
    if skip_if_exists(path):
        return
    plt = chart_style()
    summary = pd.read_csv(FIGURES / "latency_summary.csv")
    fig, ax = plt.subplots(figsize=CHART_SIZES["speed"])
    x = summary.searched_garments
    medians = summary.total_median_s
    errors = [medians - summary.total_p25_s, summary.total_p75_s - medians]
    ax.bar(x, medians, 0.6, color=BLUE, edgecolor="white", linewidth=1)
    ax.errorbar(x, medians, yerr=errors, fmt="none", ecolor=MUTED, elinewidth=1.2, capsize=3)
    for xi, value, top in zip(x, medians, summary.total_p75_s):
        ax.text(xi, top + 0.04, f"{value:.2f} s", ha="center", fontsize=8.5)
    ax.set_xticks(x, [str(n) for n in x], fontsize=9, color=TEXT)
    ax.set_ylim(0, 1.65)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    finish(fig, ax, path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pictures from the models: the pipeline steps and the trimming comparison
# ---------------------------------------------------------------------------

def crop_around(box, frame_shape, aspect=4 / 3, padding=0.25):
    """A rectangle around `box` with some padding and the given width/height ratio, inside the frame."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h = (y2 - y1) * (1 + 2 * padding)
    w = max((x2 - x1) * (1 + 2 * padding), h * aspect)
    h = min(height, w / aspect)
    w = min(width, h * aspect)
    left = int(np.clip(cx - w / 2, 0, width - w))
    top = int(np.clip(cy - h / 2, 0, height - h))
    return left, top, left + int(w), top + int(h)


def draw_masks(frame, masks_and_colours, fill_alpha=0.35, thickness=3):
    canvas = frame.copy()
    for mask, colour in masks_and_colours:
        overlay = canvas.copy()
        overlay[mask] = colour
        canvas = cv2.addWeighted(overlay, fill_alpha, canvas, 1 - fill_alpha, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, colour, thickness)
    return canvas


def save_jpg(path: Path, image, width: int | None = None) -> None:
    if width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  -> {path.name}")


def pad_to_aspect(image, aspect=4 / 3, colour=(255, 255, 255)):
    """Pad a cut-out with white so all pictures in a row have the same shape."""
    h, w = image.shape[:2]
    target_w = max(w, int(round(h * aspect)))
    target_h = max(h, int(round(target_w / aspect)))
    canvas = np.full((target_h, target_w, 3), colour, np.uint8)
    top, left = (target_h - h) // 2, (target_w - w) // 2
    canvas[top:top + h, left:left + w] = image
    return canvas


def model_pictures() -> None:
    targets = [ASSETS / f"pipeline_{n}.jpg" for n in ("1_frame", "2_detect", "3_trim", "4_cutout")] + \
              [ASSETS / f"trim_{n}.jpg" for n in ("1_box", "2_cutout", "3_trimmed")]
    if all(skip_if_exists(t) for t in targets):
        return
    from pauseshop.detection import ClothingDetector, PersonSegmenter
    from pauseshop.garments import extract_garments
    detector, people = ClothingDetector(), PersonSegmenter()

    # 1) One test frame through the pipeline steps.
    frame_name, number = PIPELINE_EXAMPLE
    frame = cv2.imread(str(FRAMES / f"{frame_name}.jpg"))
    person_masks = people.segment(frame)
    garments = extract_garments(frame, detector.detect(frame), person_masks)
    garment = garments[number - 1]
    view = crop_around(garment.detection.box, frame.shape, padding=0.6)
    cut = lambda image: image[view[1]:view[3], view[0]:view[2]]
    if not (ASSETS / "pipeline_1_frame.jpg").exists():
        save_jpg(ASSETS / "pipeline_1_frame.jpg", frame, 640)
    if not (ASSETS / "pipeline_2_detect.jpg").exists():
        shown = [(g.detection.mask, hex_to_bgr(APP_COLOURS[i % 4])) for i, g in enumerate(garments) if not g.skip_reason]
        save_jpg(ASSETS / "pipeline_2_detect.jpg", cut(draw_masks(frame, shown)), 480)
    if not (ASSETS / "pipeline_3_trim.jpg").exists():
        wearer = person_masks[garment.person_index]
        layers = [(wearer, hex_to_bgr(BLUE)), (garment.detection.mask, (255, 0, 255))]
        save_jpg(ASSETS / "pipeline_3_trim.jpg", cut(draw_masks(frame, layers, fill_alpha=0.3)), 480)
    if not (ASSETS / "pipeline_4_cutout.jpg").exists():
        save_jpg(ASSETS / "pipeline_4_cutout.jpg", pad_to_aspect(garment.cutout), 480)

    # 2) Box crop vs cut-out vs cut-out trimmed to the wearer (pixels removed by trimming shown in orange).
    frame_name, number = TRIM_EXAMPLE
    frame = cv2.imread(str(FRAMES / f"{frame_name}.jpg"))
    detections, person_masks = detector.detect(frame), people.segment(frame)
    trimmed = extract_garments(frame, detections, person_masks, trim_to_person=True)[number - 1]
    untrimmed = extract_garments(frame, detections, person_masks, trim_to_person=False)[number - 1]
    removed = untrimmed.detection.mask & ~trimmed.detection.mask
    x1, y1, x2, y2 = trimmed.detection.box
    pad_x, pad_y = int((x2 - x1) * config.CROP_PADDING), int((y2 - y1) * config.CROP_PADDING)  # as in cut_out()
    box = (max(0, x1 - pad_x), max(0, y1 - pad_y), min(frame.shape[1], x2 + pad_x), min(frame.shape[0], y2 + pad_y))
    removed_view = removed[box[1]:box[3], box[0]:box[2]]
    marked = trimmed.cutout.copy()
    if removed_view.shape == marked.shape[:2]:
        tint = np.array(hex_to_bgr(ORANGE), np.uint8)
        marked[removed_view] = (0.45 * marked[removed_view] + 0.55 * tint).astype(np.uint8)
    print(f"  trimming removed {100 * removed.sum() / untrimmed.detection.mask.sum():.1f}% of the mask")
    for name, image in [("trim_1_box.jpg", trimmed.box_crop), ("trim_2_cutout.jpg", untrimmed.cutout),
                        ("trim_3_trimmed.jpg", marked)]:
        if not (ASSETS / name).exists():
            save_jpg(ASSETS / name, image, 360)


# ---------------------------------------------------------------------------
# Result rows: garment + the full system's 5 products, marked with the blind judgments
# ---------------------------------------------------------------------------

def font(size, bold=False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def example_row(gid: str, name: str) -> None:
    """One retrieval example: the garment crop (as the judge saw it, outline in magenta) is copied to
    <name>_crop.jpg, and the full system's 5 products go into <name>_tiles.png, each tile marked with the
    blind judgment (green frame + tick = judged relevant, grey cross = not relevant)."""
    crop_path, tiles_path = ASSETS / f"{name}_crop.jpg", ASSETS / f"{name}_tiles.png"
    if not skip_if_exists(crop_path):
        shutil.copyfile(RUN / "visuals" / f"{gid}_crop.jpg", crop_path)
        print(f"  -> {crop_path.name}")
    if skip_if_exists(tiles_path):
        return
    lists = pd.read_csv(RUN / "lists.csv")
    products = lists[(lists.garment_id == gid) & (lists.setting == "full")].sort_values("rank")
    judged = pd.read_csv(RUN / "judgments_retrieval_test.csv")
    judged = judged[(judged.garment_id == gid) & (judged.repeat == 0)].set_index("product_id")["relevant"]

    scale = 2                                            # drawn at 2x for print
    tile_w, tile_h, gap = 92 * scale, 122 * scale, 10 * scale
    label_h = 26 * scale
    canvas = Image.new("RGB", (5 * tile_w + 4 * gap, tile_h + label_h + 4 * scale), "white")
    draw = ImageDraw.Draw(canvas)
    x = 0
    for p in products.itertuples():
        relevant = int(judged.get(p.product_id, 0)) == 1
        photo = Image.open(config.CATALOG_IMAGES_DIR / f"{p.product_id}.jpg").convert("RGB")
        # Catalog photos are only 60x80 px: scale them UP to fill the tile (thumbnail() would only shrink).
        fit = min((tile_w - 8 * scale) / photo.width, (tile_h - 8 * scale) / photo.height)
        photo = photo.resize((round(photo.width * fit), round(photo.height * fit)), Image.LANCZOS)
        border = GOOD_GREEN if relevant else (215, 215, 215)
        draw.rectangle([x, 0, x + tile_w - 1, tile_h - 1], outline=border, width=(4 if relevant else 2) * scale)
        canvas.paste(photo, (x + (tile_w - photo.width) // 2, (tile_h - photo.height) // 2))
        # Badge under the photo: a tick for "judged relevant", a cross otherwise.
        cy, cx = tile_h + label_h // 2, x + 12 * scale
        colour = GOOD_GREEN if relevant else NOT_GREY
        draw.ellipse([cx - 9 * scale, cy - 9 * scale, cx + 9 * scale, cy + 9 * scale], fill=colour)
        if relevant:
            draw.line([(cx - 5 * scale, cy), (cx - 1 * scale, cy + 4 * scale), (cx + 5 * scale, cy - 4 * scale)],
                      fill="white", width=3 * scale)
        else:
            draw.line([(cx - 4 * scale, cy - 4 * scale), (cx + 4 * scale, cy + 4 * scale)], fill="white", width=3 * scale)
            draw.line([(cx - 4 * scale, cy + 4 * scale), (cx + 4 * scale, cy - 4 * scale)], fill="white", width=3 * scale)
        kind = str(p.article_type).replace("Tshirts", "T-shirt").rstrip("s")
        draw.text((cx + 13 * scale, cy), kind, font=font(13 * scale), fill=(25, 25, 25), anchor="lm")
        x += tile_w + gap
    canvas.save(tiles_path)
    print(f"  -> {tiles_path.name} ({int(judged.reindex(products.product_id).fillna(0).sum())}/5 judged relevant)")


def product_thumbnails(gid: str, count: int = 3) -> None:
    """The first products of the pipeline example, for the last step of the pipeline diagram."""
    lists = pd.read_csv(RUN / "lists.csv")
    top = lists[(lists.garment_id == gid) & (lists.setting == "full")].sort_values("rank").head(count)
    for rank, pid in enumerate(top.product_id, start=1):
        target = ASSETS / f"pipeline_5_product{rank}.jpg"
        if not skip_if_exists(target):
            shutil.copyfile(config.CATALOG_IMAGES_DIR / f"{pid}.jpg", target)
            print(f"  -> {target.name}")


# ---------------------------------------------------------------------------
# QR code to the repo
# ---------------------------------------------------------------------------

def qr_code(path: Path) -> None:
    if skip_if_exists(path):
        return
    code = cv2.QRCodeEncoder.create().encode(REPO_URL)       # one pixel per module, with a quiet zone
    big = cv2.resize(code, (code.shape[1] * 12, code.shape[0] * 12), interpolation=cv2.INTER_NEAREST)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(cv2.cvtColor(big, cv2.COLOR_GRAY2BGR))
    if decoded != REPO_URL:
        raise SystemExit(f"QR code check failed: decoded {decoded!r}")
    cv2.imwrite(str(path), big)
    print(f"  -> {path.name} (decodes to {decoded})")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    print(f"Poster assets -> {ASSETS}")
    retrieval_chart(ASSETS / "retrieval.svg")
    detection_chart(ASSETS / "detection.svg")
    speed_chart(ASSETS / "speed.svg")
    example_row(GOOD_EXAMPLE, "example_good")
    example_row(FAILURE_EXAMPLE, "example_failure")
    product_thumbnails(GOOD_EXAMPLE)
    qr_code(ASSETS / "qr_github.png")
    model_pictures()


if __name__ == "__main__":
    main()
