"""
Download what Phase 1 needs (run once):
    1. The pretrained clothing detector weights  -> models/deepfashion2_yolov8s-seg.pt
    2. Two sample test images                    -> data/test_images/

Usage (from the repo root, with the venv active):
    python -m scripts.download_assets
"""
import shutil

from huggingface_hub import hf_hub_download
from ultralytics.utils import ASSETS  # sample images that ship with the ultralytics package

from pauseshop import config

# Ultralytics' standard sample images: bus.jpg (pedestrians in street clothes)
# and zidane.jpg (two men in suits). Good quick checks for a clothing detector.
SAMPLE_IMAGES = ["bus.jpg", "zidane.jpg"]


def download_detector_weights() -> None:
    """Fetch the YOLOv8 DeepFashion2 segmentation weights from Hugging Face."""
    if config.DETECTOR_WEIGHTS.exists():
        print(f"[skip] weights already at {config.DETECTOR_WEIGHTS}")
        return

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {config.DETECTOR_FILENAME} from huggingface.co/{config.DETECTOR_HF_REPO} ...")
    path = hf_hub_download(
        repo_id=config.DETECTOR_HF_REPO,
        filename=config.DETECTOR_FILENAME,
        local_dir=config.MODELS_DIR,
    )
    size_mb = config.DETECTOR_WEIGHTS.stat().st_size / 1e6
    print(f"[ok] saved to {path} ({size_mb:.1f} MB)")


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
    download_detector_weights()
    copy_sample_images()
    # Also create the folder where you will drop your demo videos by hand.
    config.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Put demo videos in: {config.VIDEOS_DIR}")
