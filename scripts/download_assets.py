"""
Download the models and sample images the pipeline needs (run once):
    1. Clothing detector weights (Phase 1) -> models/deepfashion2_yolov8s-seg.pt
    2. Person segmenter weights  (Phase 2) -> models/person_yolov8s-seg.pt
    3. Two sample test images               -> data/test_images/

Usage (from the repo root, with the venv active):
    python -m scripts.download_assets
"""
import shutil

from huggingface_hub import hf_hub_download
from ultralytics.utils import ASSETS  # sample images that ship with the ultralytics package

from pauseshop import config

# Both models come from the Hugging Face repo Bingsu/adetailer.
MODEL_FILES = [config.DETECTOR_FILENAME, config.PERSON_FILENAME]

# Ultralytics' standard sample images: bus.jpg (pedestrians in street clothes)
# and zidane.jpg (two men in suits). Good quick checks for a clothing detector.
SAMPLE_IMAGES = ["bus.jpg", "zidane.jpg"]


def download_model(filename: str) -> None:
    """Fetch one weights file from Hugging Face into models/ (skipped if already there)."""
    target = config.MODELS_DIR / filename
    if target.exists():
        print(f"[skip] {target} already exists")
        return

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {filename} from huggingface.co/{config.DETECTOR_HF_REPO} ...")
    hf_hub_download(repo_id=config.DETECTOR_HF_REPO, filename=filename, local_dir=config.MODELS_DIR)
    print(f"[ok] saved {target} ({target.stat().st_size / 1e6:.1f} MB)")


def copy_sample_images() -> None:
    """Copy the sample images bundled with ultralytics into data/test_images/."""
    config.TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for name in SAMPLE_IMAGES:
        target = config.TEST_IMAGES_DIR / name
        if target.exists():
            print(f"[skip] {target} already exists")
            continue
        shutil.copy(ASSETS / name, target)
        print(f"[ok] copied sample image to {target}")


if __name__ == "__main__":
    for filename in MODEL_FILES:
        download_model(filename)
    copy_sample_images()
    # Also create the folder where you will drop your demo videos by hand.
    config.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Put demo videos in: {config.VIDEOS_DIR}")
