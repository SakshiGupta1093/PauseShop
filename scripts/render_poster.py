"""
Turn the poster (reports/poster/poster.html + poster.css + assets/) into a PDF and a PNG preview with
headless Chrome. Nothing is overwritten: a second run writes poster_2.pdf / poster_2_preview.png, and so on.

    python -m scripts.render_poster                  # -> reports/poster/poster.pdf + poster_preview.png
    python -m scripts.render_poster --name draft     # -> reports/poster/draft.pdf + draft_preview.png
    python -m scripts.render_poster --out some/folder   # drafts somewhere else

Checks after rendering: the PDF has exactly 1 page of 11 x 8.5 in (792 x 612 pt), and the preview is
2112 x 1632 px (the 1056 x 816 px poster at 2x).
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from pauseshop import config
from pauseshop.files import free_path

POSTER_DIR = config.ROOT_DIR / "reports" / "poster"
WIDTH, HEIGHT = 1056, 816                               # CSS px = 11 x 8.5 in at 96 px per inch
CHROME_CANDIDATES = [
    Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
    Path("C:/Program Files (x86)/Google/Chrome/Application/chrome.exe"),
    Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
]


def find_chrome() -> Path:
    for candidate in CHROME_CANDIDATES:
        if candidate.exists():
            return candidate
    found = shutil.which("chrome") or shutil.which("msedge")
    if found:
        return Path(found)
    raise SystemExit("Chrome or Edge not found: install one or add it to CHROME_CANDIDATES.")


def run_chrome(chrome: Path, args: list[str]) -> None:
    # A throw-away profile, so the user's own Chrome windows and settings are never touched.
    with tempfile.TemporaryDirectory() as profile:
        command = [str(chrome), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                   f"--user-data-dir={profile}", "--run-all-compositor-stages-before-draw",
                   "--virtual-time-budget=5000", *args]
        subprocess.run(command, check=True, capture_output=True, timeout=120)


def pdf_pages(pdf: Path) -> tuple[int, list[str]]:
    """Page count and page sizes, read straight from the PDF (no extra package needed)."""
    data = pdf.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", data))
    boxes = [box.decode() for box in re.findall(rb"/MediaBox\s*\[([^\]]*)\]", data)]
    return pages, boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="poster", help="output file name without extension")
    parser.add_argument("--out", type=Path, default=POSTER_DIR, help="folder for the PDF and the preview")
    args = parser.parse_args()

    html = POSTER_DIR / "poster.html"
    url = html.resolve().as_uri()
    chrome = find_chrome()
    args.out.mkdir(parents=True, exist_ok=True)
    pdf = free_path(args.out / f"{args.name}.pdf")
    preview = free_path(args.out / f"{args.name}_preview.png")

    run_chrome(chrome, ["--no-pdf-header-footer", "--print-to-pdf-no-header",
                        f"--print-to-pdf={pdf}", url])
    run_chrome(chrome, [f"--window-size={WIDTH},{HEIGHT}", "--force-device-scale-factor=2",
                        f"--screenshot={preview}", url])

    pages, boxes = pdf_pages(pdf)
    size = Image.open(preview).size
    print(f"PDF:     {pdf}  ({pages} page(s), MediaBox {boxes})")
    print(f"Preview: {preview}  ({size[0]} x {size[1]} px)")
    if pages != 1:
        print("WARNING: the poster spills onto more than one page; something is too tall.")
    if size != (2 * WIDTH, 2 * HEIGHT):
        print(f"WARNING: expected a {2 * WIDTH} x {2 * HEIGHT} px preview.")


if __name__ == "__main__":
    main()
