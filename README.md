# PauseShop

Pause a video and see what people on screen are wearing. PauseShop detects each
clothing item in the paused frame, describes it (e.g. "black leather jacket"),
and shows visually similar products from a catalog, plus a Google Shopping link.

CS 5330 (Computer Vision) final project, Northeastern University.

## Pipeline

1. **Frontend**: a web video player grabs the frame when you pause and sends it to the backend.
2. **Detection + segmentation**: YOLOv8-seg pretrained on DeepFashion2 (13 clothing classes).
3. **Background removal**: each garment's mask cuts it out of the frame.
4. **Description**: CLIP zero-shot matching for type, color and pattern.
5. **Visual search**: CLIP embeddings of the product catalog, searched with FAISS (top 5).
6. **Shopping link**: a Google Shopping search URL built from the description.

## Setup (Windows, PowerShell, CPU only)

Requires Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Download the detector weights and sample test images
python -m scripts.download_assets
```

## Run

Run every command from the repo root with the venv active.

```powershell
# Phase 1: detect + segment clothing in an image (default: data/test_images/bus.jpg)
python -m scripts.detect_image
python -m scripts.detect_image --images path\to\frame.jpg
```

Results are saved to `outputs/`.

## Project layout

```
pauseshop/     pipeline code (config, detection, ...)
scripts/       runnable entry points
data/          datasets, videos, test images   (not in git)
models/        model weights                   (not in git)
outputs/       debug images from the scripts   (not in git)
```

## Credits

- Clothing detector weights: `deepfashion2_yolov8s-seg.pt` from [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer), trained on DeepFashion2.
- Detection framework: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
