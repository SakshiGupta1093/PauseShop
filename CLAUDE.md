# PauseShop: context for Claude Code sessions

CS 5330 (Computer Vision) final project at Northeastern. Solo, about one week, proposal approved.
The user presents and explains this code live, so **readable code with clear comments beats clever code**.

## What it is
A video player where pausing detects the clothing worn by people in the frame, describes each item,
and shows visually similar catalog products plus a Google Shopping link (like Prime Video X-Ray, for outfits).

## Pipeline
1. Frontend (plain HTML/JS, local video files): on pause, grab the frame with a canvas and POST it to the backend.
2. Backend (FastAPI, Python):
   a. Detection + segmentation: YOLOv8s-seg pretrained on DeepFashion2, `deepfashion2_yolov8s-seg.pt` from HF repo `Bingsu/adetailer` (13 classes). No training.
   b. Background removal: each mask cuts out only the garment.
   c. Description: CLIP zero-shot matching for type, color, pattern (e.g. "black leather jacket").
   d. Visual search: CLIP embeddings of the catalog in a FAISS index (faiss-cpu), top 5 per item.
   e. Google Shopping search URL built from the description.
3. Frontend draws clickable boxes on the paused frame; clicking opens a sidebar with description, top 5 products and the link.

## Data
- Catalog: Kaggle `paramaggarwal/fashion-product-images-small` (small version only).
- Demo videos: Tears of Steel (CC) and Pexels clips; the user adds them by hand to `data/videos/`.
- Evaluation: Fashionpedia validation set (detection), plus manually judged top-5 retrieval relevance on ~50 paused frames, with and without background removal.

## Environment and constraints
- Windows, PowerShell, **CPU only**. Target latency: 1 to 3 s per pause.
- venv at `.venv/` built with **Python 3.11** (`py -3.11 -m venv .venv`). The `py` launcher defaults to 3.14; don't use that.
- Run scripts as modules from the repo root: `.\.venv\Scripts\python.exe -m scripts.<name>`.
- Catalog embeddings and the FAISS index are computed once and saved to disk.

## Layout
```
pauseshop/          pipeline package
  config.py         all paths, model names, thresholds
  detection.py      Phase 1: ClothingDetector.detect() -> list[Detection]; draw_detections()
  garments.py       Phase 2 (todo): mask-based background removal + crops
  catalog.py        Phase 3 (todo): CLIP embeddings + FAISS index
  describe.py       Phase 4 (todo): zero-shot description + Google Shopping link
  api.py            Phase 5 (todo): FastAPI server
frontend/           Phase 5 (todo)
scripts/            entry points: download_assets.py, detect_image.py
eval/               Phase 6 (todo)
reports/figures/    Phase 6 (todo): small result PNGs, committed
data/ models/ outputs/ .venv/   git-ignored
```

## Working rules (from the user)
- Go **phase by phase**. Finish a phase, show it working, then **wait for the user's go-ahead** before the next one.
- Git: after each phase works, run `git status`, show the files to be committed, propose a commit message, then **wait for "yes"**.
  On yes: commit and push to origin main (`git push -u origin main` the first time, `git push` after).
- Never commit datasets, weights (.pt), videos, the FAISS index, embeddings or the venv. If anything over a few MB is staged, stop and fix `.gitignore`.
- If a push fails, report the error. No force pushing or other workarounds.
- If part of the plan won't work (dead link, package fails on Windows), tell the user and suggest an alternative. Never swap silently.
- Keep this file and README.md up to date.

## Decisions so far
- CLIP implementation: `open_clip_torch` (ViT-B-32, OpenAI weights), so a fashion-tuned CLIP can be swapped in later for comparison.
- All packages for every phase are in `requirements.txt` from the start, so Windows install problems show up early.
- Phase 1 test images: Ultralytics' bundled `bus.jpg` and `zidane.jpg`, copied to `data/test_images/`.
- Detector settings (in `config.py`): confidence 0.25, IoU 0.5, `agnostic_nms=True`, imgsz 640, `retina_masks=True`
  (masks at full frame resolution). Without agnostic NMS, one fleece jacket came back twice (as "shirt" and "outwear").
  At confidence 0.35, real jackets scoring 0.29 and 0.34 were missed.
- Measured latency (CPU, 4 torch threads): detection median 0.24 s (bus.jpg, 810x1080) and 0.42 s (zidane.jpg, 1280x720).

## Known issues and notes for later phases
- **Masks can bleed into a neighbour's garment**: in zidane.jpg, the left man's jacket mask extends over part of the
  right man's jacket (two dark suits touching). The garment masks also overlap each other. Possible Phase 2 fix (not decided):
  segment people first (`person_yolov8s-seg.pt` from the same HF repo) and clip each garment mask to its person.
- The detector sometimes picks a plausible but wrong class (the fleece jacket in bus.jpg is labelled "long sleeved shirt").
  The Phase 4 CLIP description can refine the garment type.
- **Kaggle key missing**: `C:\Users\saksh\.kaggle\kaggle.json` does not exist. The user needs to add it before Phase 3.
- DeepFashion2 covers garments only (no shoes, bags or accessories). Phase 3: filter the catalog to clothing (`masterCategory == "Apparel"`).
- Fashionpedia's categories differ from DeepFashion2's (sleeve length is an attribute there, not a class). Phase 6 needs a mapping to coarse groups (top / outerwear / bottoms / dress ...).
- Fashionpedia val links (checked live): `https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json` (14 MB), `https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip` (236 MB).

## Progress
- [x] Phase 1: setup + detection/segmentation on test images (works; awaiting user approval to commit)
- [ ] Phase 2: background removal + garment crops
- [ ] Phase 3: catalog download, CLIP embeddings, FAISS index, search test
- [ ] Phase 4: CLIP zero-shot descriptions + Google Shopping link
- [ ] Phase 5: FastAPI backend + web player
- [ ] Phase 6: evaluation scripts + figures
