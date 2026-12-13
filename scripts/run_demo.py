"""
Start the PauseShop web demo with one command:

    python -m scripts.run_demo                # loads the models (~30 s), then opens the player in the browser
    python -m scripts.run_demo --no-browser   # same, without opening a browser tab

Everything runs locally and offline: models, catalog, index and videos are on disk.
Only the Google Shopping links need an internet connection.
"""
import argparse
import logging
import os

from pauseshop import config


class IgnoreConnectionReset(logging.Filter):
    """
    On Windows, asyncio prints a long ConnectionResetError traceback whenever the browser
    closes a connection early (e.g. while seeking in the video). It is harmless; hide it.
    """
    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.exc_info and isinstance(record.exc_info[1], ConnectionResetError))


def check_setup() -> None:
    """Stop with a clear message if a setup step was skipped."""
    needed = [
        (config.DETECTOR_WEIGHTS, "python -m scripts.download_assets"),
        (config.PERSON_WEIGHTS, "python -m scripts.download_assets"),
        (config.CLIP_CACHE_DIR, "python -m scripts.build_index   (downloads CLIP on first use)"),
        (config.CATALOG_IMAGES_DIR, "python -m scripts.download_catalog"),
        (config.INDEX_FILE, "python -m scripts.build_index"),
        (config.VIDEOS_DIR, "put a video in data/videos/ (see README)"),
    ]
    missing = [(path, fix) for path, fix in needed if not path.exists()]
    for path, fix in missing:
        print(f"Missing {path}\n  -> run: {fix}")
    if missing:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the PauseShop web demo.")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    args = parser.parse_args()
    check_setup()
    config.SERVER_PORT = args.port

    # All models are already on disk: tell Hugging Face (CLIP) and Ultralytics (YOLO) not to
    # contact the internet. These must be set before those libraries are imported.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if not args.no_browser:
        os.environ["PAUSESHOP_OPEN_BROWSER"] = "1"

    logging.getLogger("asyncio").addFilter(IgnoreConnectionReset())

    import uvicorn  # imported here so the settings above are in place first
    from pauseshop.api import app
    uvicorn.run(app, host=config.SERVER_HOST, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
