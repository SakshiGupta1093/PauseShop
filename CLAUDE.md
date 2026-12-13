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
   b. Background removal: each mask cuts out only the garment (optionally trimmed using person masks, see below).
   c. Description: CLIP zero-shot matching for type, color, pattern (e.g. "black leather jacket").
   d. Visual search: CLIP embeddings of the catalog in a FAISS index (faiss-cpu), top 5 per item.
   e. Google Shopping search URL built from the description.
3. Frontend draws clickable boxes on the paused frame; clicking opens a sidebar with description, top 5 products and the link.

## Data
- Catalog: Kaggle `paramaggarwal/fashion-product-images-small` (small version only).
- Demo video: Tears of Steel 720p (CC BY 3.0, Blender Foundation | mango.blender.org) at `data/videos/tears_of_steel_720p.mov`.
  Downloaded from the Blender mirror `http://ftp.nluug.nl/pub/graphics/blender/demo/movies/ToS/tears_of_steel_720p.mov`
  (372 MB; download.blender.org returns 403 to curl). 734 s, 1280x534, 24 fps, H.264 video + MP3 audio.
  The user may add Pexels clips by hand.
- Extracted frames: `data/frames/<video>/` (via `scripts/extract_frames.py`, with a contact sheet).
  Good test frames with people: t=40 s (two people on a bridge), 180 s, 240 s (three-person close-up), 280 s.
- Evaluation: Fashionpedia validation set (detection), plus manually judged top-5 retrieval relevance on ~50 paused frames, with and without background removal.

## Environment and constraints
- Windows, PowerShell, **CPU only**. Target latency: 1 to 3 s per pause.
- venv at `.venv/` built with **Python 3.11** (`py -3.11 -m venv .venv`). The `py` launcher defaults to 3.14; don't use that.
- Run scripts as modules from the repo root: `.\.venv\Scripts\python.exe -m scripts.<name>`.
- Catalog embeddings and the FAISS index are computed once and saved to disk.
- ffmpeg/ffprobe are available (MSYS2, `C:\msys64\ucrt64\bin`), usable from the Bash tool.

## Layout
```
pauseshop/          pipeline package
  config.py         all paths, model names, thresholds, the TRIM_MASKS_TO_PERSON switch
  detection.py      Phase 1: ClothingDetector.detect() -> list[Detection]; draw_detections()
                    Phase 2: PersonSegmenter.segment() -> list of person masks
  garments.py       Phase 2: extract_garments() -> list[GarmentCrop] (cutout on white + plain box_crop)
  catalog.py        Phase 3 (todo): CLIP embeddings + FAISS index
  describe.py       Phase 4 (todo): zero-shot description + Google Shopping link
  api.py            Phase 5 (todo): FastAPI server
frontend/           Phase 5 (todo)
scripts/            download_assets.py, detect_image.py, extract_frames.py, crop_garments.py
eval/               Phase 6 (todo)
reports/figures/    Phase 6 (todo): small result PNGs, committed
data/ models/ outputs/ .venv/   git-ignored
```

## Working rules (from the user)
- Go **phase by phase**. Finish a phase, show it working, then **wait for the user's go-ahead** before the next one.
- Git: after each phase works, run `git status`, show the files to be committed, propose a commit message, then **wait for "yes"**.
  On yes: commit and push to origin main (`git push` now that upstream is set).
- Never commit datasets, weights (.pt), videos, the FAISS index, embeddings or the venv. If anything over a few MB is staged, stop and fix `.gitignore`.
- If a push fails, report the error. No force pushing or other workarounds.
- If part of the plan won't work (dead link, package fails on Windows), tell the user and suggest an alternative. Never swap silently.
- Keep this file and README.md up to date.
- PowerShell commits: use `git commit -m @'...'@` (a here-string passed to `-F -` does NOT go to stdin).

## Decisions so far
- CLIP implementation: `open_clip_torch` (ViT-B-32, OpenAI weights), so a fashion-tuned CLIP can be swapped in later for comparison.
- All packages for every phase are in `requirements.txt` (pinned) from the start, so Windows install problems show up early.
- Phase 1 test images: Ultralytics' bundled `bus.jpg` and `zidane.jpg`, copied to `data/test_images/`.
- Detector settings (in `config.py`): confidence 0.25, IoU 0.5, `agnostic_nms=True`, imgsz 640, `retina_masks=True`
  (masks at full frame resolution). Without agnostic NMS, one fleece jacket came back twice (as "shirt" and "outwear").
  At confidence 0.35, real jackets scoring 0.29 and 0.34 were missed.
- **Phase 2 person trimming** (user asked for it, as an on/off switch `TRIM_MASKS_TO_PERSON` for the report comparison):
  person masks come from `person_yolov8s-seg.pt` (same HF repo, 1 class). Each garment is assigned to the person
  containing >= 50% of its mask (`MIN_PERSON_OVERLAP`). Then we **remove garment pixels that lie in another person's
  mask and not in the wearer's**. The first version kept only `garment AND wearer`, but it cut 14% of a correctly
  segmented jacket where the person mask fell short (40 s frame), so it was replaced.
  Results: zidane.jpg spill onto the neighbour removed (22% of that mask); 240 s frame 2-5%; other frames 0%.
- Cut-outs use a white background (like catalog photos), cropped to the box + 5% padding. `GarmentCrop.box_crop`
  keeps the un-removed version for the Phase 6 "with vs without background removal" comparison.
- Measured latency (CPU, 4 torch threads, medians): detection 0.24 s (bus.jpg) / 0.42 s (zidane.jpg);
  detection + person segmentation + crops together 0.37 s (zidane.jpg). Occasional spikes to 1-2 s when the laptop is busy.

## Known issues and notes for later phases
- Class confusion between shirt and outwear (bus.jpg fleece, Tears of Steel military jacket and patterned jacket all
  labelled "long sleeved shirt"). The Phase 4 CLIP description can refine the garment type.
- In tight close-ups the person segmenter itself can assign a neighbour's arm to the wrong person (240 s frame: hand
  on shoulder stays in the plaid shirt's mask). Trimming can't fix that.
- When one person's arm crosses in front of another's garment, trimming removes that band (correct, but leaves a gap in the cut-out).
- Occluders such as bridge railings stay inside garment masks.
- **Phase 3 note:** CLIP's preprocessing center-crops to a square, which would chop the top/bottom of tall crops
  (trousers) and catalog photos. Pad images to a square (white) before embedding, for both catalog and queries.
- **Phase 5 note:** the .mov is H.264 + MP3; if a browser won't play it, remux without re-encoding:
  `ffmpeg -i tears_of_steel_720p.mov -c copy -movflags +faststart tears_of_steel_720p.mp4`.
- **Kaggle key missing**: `C:\Users\saksh\.kaggle\kaggle.json` does not exist. The user said they'll add it before Phase 3.
- DeepFashion2 covers garments only (no shoes, bags or accessories). Phase 3: filter the catalog to clothing (`masterCategory == "Apparel"`).
- Fashionpedia's categories differ from DeepFashion2's (sleeve length is an attribute there, not a class). Phase 6 needs a mapping to coarse groups (top / outerwear / bottoms / dress ...).
- Fashionpedia val links (checked live): `https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json` (14 MB), `https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip` (236 MB).
- Phase 6 idea: `scripts/extract_frames.py --every N` + the contact sheet is a quick way to pick the ~50 evaluation frames.

## Progress
- [x] Phase 1: setup + detection/segmentation on test images (committed 8088bc1, pushed)
- [x] Tears of Steel downloaded, frames extracted, Phase 1 checked on 4 movie frames
- [x] Phase 2: person segmentation, mask trimming (switchable), background removal + garment crops (committed and pushed)
- [ ] Phase 3: catalog download, CLIP embeddings, FAISS index, search test
- [ ] Phase 4: CLIP zero-shot descriptions + Google Shopping link
- [ ] Phase 5: FastAPI backend + web player
- [ ] Phase 6: evaluation scripts + figures
