"""
Figures for the IEEE version of the report (reports/report/ieee/main.tex).

Everything is made from the project's own result files, so the report can only show real numbers:
    fig_retrieval_ablation.pdf   change in P@5 when one part is switched off   <- reports/figures/retrieval_settings.csv
    fig_latency.pdf              seconds per pause by garments searched         <- reports/figures/latency_summary.csv
    demo_screenshot_cropped.jpg  the player screenshot without the browser's scrollbar (the poster hides it
                                 with CSS; a PDF can't)                         <- reports/poster/assets/demo_screenshot.jpg
    the other pictures (trimming example, good/failure examples) are copied unchanged
    from reports/poster/assets/, where scripts/make_poster_figures.py made them.

The charts are vector PDFs sized for one IEEE column (3.5 in), with 7-8 pt Times text like the paper's.
Output goes to reports/report/ieee/figures/ only. Files that already exist are skipped, never
overwritten (delete one to make it again), and nothing is ever written to reports/figures/.

Run from the repo root:  python -m scripts.make_report_figures
"""
import shutil
from pathlib import Path

import pandas as pd

from pauseshop import config

FIGURES = config.ROOT_DIR / "reports" / "figures"                 # result CSVs (read only)
POSTER_ASSETS = config.ROOT_DIR / "reports" / "poster" / "assets"  # pictures made for the poster (read only)
OUT = config.ROOT_DIR / "reports" / "report" / "ieee" / "figures"

# Pictures the report uses, copied as they are.
COPIED_ASSETS = [
    "trim_1_box.jpg", "trim_2_cutout.jpg", "trim_3_trimmed.jpg",   # Fig. 2: box crop / cut-out / trimmed (203 s, G011)
    "example_good_crop.jpg", "example_good_tiles.png",              # Fig. 6: G025, 3 of 5 relevant
    "example_failure_crop.jpg", "example_failure_tiles.png",        # Fig. 6: G016, 0 of 5 relevant
]
SCREENSHOT = "demo_screenshot.jpg"     # Fig. 3: the player at 301 s (5:01), navy jacket selected
SCROLLBAR_X = 1980                     # the browser's scrollbar starts at this pixel column (checked by eye and
                                       # by column brightness: page background ~247, scrollbar ~44-155)

COLUMN_WIDTH = 3.45                    # inches; an IEEE conference column is 3.5 in
BLUE, GREY, TEXT, MUTED, GRID = "#257de0", "#9e9e9e", "#191919", "#666666", "#e6e6e6"

VARIANT_NAMES = {"no_bg_removal": "no background removal", "no_trimming": "no trimming",
                 "no_group_filter": "no group filter", "no_kids_filter": "no kids filter",
                 "image_only": "image only (no text)"}


def skip_if_exists(path: Path) -> bool:
    if path.exists():
        print(f"  exists, kept: {path.name}")
        return True
    return False


def chart_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,  # 42 = embed TrueType
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": TEXT, "axes.linewidth": 0.6})
    return plt


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    print(f"  -> {path.relative_to(config.ROOT_DIR)}")


def retrieval_ablation_chart(path: Path) -> None:
    """One row per variant: its P@5 minus the full system's on the same 35 garments, with the 95% bootstrap CI.
    Blue = significant in the sign test (p < 0.05). Right: garments better / worse, and the sign-test p."""
    if skip_if_exists(path):
        return
    plt = chart_style()
    table = pd.read_csv(FIGURES / "retrieval_settings.csv")
    rows = table[table.setting != "full"].copy()
    rows["low"] = [float(ci.strip("[]").split(",")[0]) for ci in rows.p_at_5_diff_ci]
    rows["high"] = [float(ci.strip("[]").split(",")[1]) for ci in rows.p_at_5_diff_ci]
    rows = rows.sort_values("p_at_5_diff_vs_full", ascending=False, kind="stable")   # smallest change on top

    BETTER_X, P_X = 1.15, 1.50       # x positions of the two text columns, as a fraction of the plot's width
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH * 0.54, 1.45))
    y = list(range(len(rows)))[::-1]
    for yi, (_, row) in zip(y, rows.iterrows()):
        colour = BLUE if row.sign_test_p < 0.05 else GREY
        ax.plot([row.low, row.high], [yi, yi], color=colour, linewidth=1.4, solid_capstyle="butt")
        ax.plot(row.p_at_5_diff_vs_full, yi, "o", color=colour, markersize=4.5)
        better, worse, _same = row["garments_better/worse/same"].split("/")
        # Two text columns to the right of the plot, in axes coordinates (x) and data coordinates (y).
        ax.annotate(f"{better} / {worse}", (BETTER_X, yi), xycoords=("axes fraction", "data"), ha="center",
                    va="center", fontsize=8)
        p_text = f"{row.sign_test_p:.3f}" if row.sign_test_p < 0.1 else f"{row.sign_test_p:.2f}"
        ax.annotate(p_text, (P_X, yi), xycoords=("axes fraction", "data"), ha="center", va="center", fontsize=8,
                    fontweight="bold" if row.sign_test_p < 0.05 else "normal")
    top = len(rows) - 0.35
    ax.annotate("better/worse", (BETTER_X, top), xycoords=("axes fraction", "data"), ha="center", va="bottom",
                fontsize=7, color=MUTED)
    ax.annotate("sign test $p$", (P_X, top), xycoords=("axes fraction", "data"), ha="center", va="bottom",
                fontsize=7, color=MUTED)
    ax.axvline(0, color="#999999", linewidth=0.7, zorder=0)
    ax.set_yticks(y, [VARIANT_NAMES[s] for s in rows.setting], fontsize=8, color=TEXT)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlim(-0.12, 0.08)
    ax.set_xticks([-0.10, -0.05, 0, 0.05], ["$-$0.10", "$-$0.05", "0", "+0.05"])
    ax.set_xlabel("P@5 difference from the full system", fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    save(fig, path)
    plt.close(fig)


def latency_chart(path: Path) -> None:
    """Server time per pause by the number of garments searched: dot = median, thick bar = middle 50% of runs,
    thin line = up to the slowest run. Dashed line = the 3 s target."""
    if skip_if_exists(path):
        return
    plt = chart_style()
    summary = pd.read_csv(FIGURES / "latency_summary.csv")
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH * 1.14, 1.75))   # tight bbox trims ~12% of width
    x = summary.searched_garments
    ax.vlines(x, summary.total_p75_s, summary.total_max_s, color=GREY, linewidth=0.8)
    ax.vlines(x, summary.total_p25_s, summary.total_p75_s, color="#b9d5f5", linewidth=6)
    ax.plot(x, summary.total_median_s, "o", color=BLUE, markersize=4.5, zorder=3)
    for xi, median in zip(x, summary.total_median_s):
        ax.annotate(f"{median:.2f} s", (xi, median), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, fontweight="bold")
    ax.axhline(3.0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.annotate("target: at most 3 s per pause", (x.max() + 0.45, 3.0), xytext=(0, 2), textcoords="offset points",
                ha="right", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(x, [f"{n}\n{runs} runs" for n, runs in zip(x, summary.runs)], fontsize=7.5)
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.set_ylim(0, 3.35)
    ax.set_yticks([0, 1, 2, 3], ["0 s", "1 s", "2 s", "3 s"])
    ax.set_xlabel("garments searched in the frame", fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    save(fig, path)
    plt.close(fig)


def copy_assets() -> None:
    for name in COPIED_ASSETS:
        target = OUT / name
        if skip_if_exists(target):
            continue
        shutil.copy2(POSTER_ASSETS / name, target)
        print(f"  copied {name}")


def cropped_screenshot(path: Path) -> None:
    """The demo screenshot without the scrollbar on its right edge."""
    if skip_if_exists(path):
        return
    import cv2
    image = cv2.imread(str(POSTER_ASSETS / SCREENSHOT))
    cv2.imwrite(str(path), image[:, :SCROLLBAR_X], [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  -> {path.relative_to(config.ROOT_DIR)}")


def main() -> None:
    # Guard: this script must never write into reports/figures/ (the evaluation results).
    assert FIGURES.resolve() not in [OUT.resolve(), *OUT.resolve().parents], "refusing to write into reports/figures"
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {OUT.relative_to(config.ROOT_DIR)}")
    retrieval_ablation_chart(OUT / "fig_retrieval_ablation.pdf")
    latency_chart(OUT / "fig_latency.pdf")
    cropped_screenshot(OUT / "demo_screenshot_cropped.jpg")
    copy_assets()


if __name__ == "__main__":
    main()
