# PauseShop

Pause a video and see what people on screen are wearing. PauseShop detects each
clothing item in the paused frame, describes it (e.g. "black leather jacket"),
and shows visually similar products from a catalog, plus a Google Shopping link.

CS 5330 (Computer Vision) final project, Northeastern University.

## Submission info

- **Name:** Sakshi Gupta (solo project, no other group members)
- **Project description:** PauseShop is a video player that works like an "X-Ray for outfits". When
  the user pauses, the current frame is sent to a local Python server. A YOLOv8 segmentation model
  (pretrained on DeepFashion2) finds and outlines each clothing item, person masks check that someone
  is wearing it, and the garment is cut out from the background. CLIP describes each item zero-shot
  (type, colour, pattern, e.g. "navy blue jacket") and finds the 5 most similar products in a catalog
  of 17.6k clothing photos with a FAISS index, plus a Google Shopping search link. The player draws
  clickable outlines on the paused frame and shows the results in a sidebar. Everything runs on a CPU
  in about 1 s per pause. Evaluation: detection AP on Fashionpedia, a speed benchmark, and blind human
  judgments of the top-5 products on 32 held-out movie frames, with ablations of each design choice.
- **Demo video (silent, 2x speed):** https://youtu.be/NSagh9SATNE
- **Report:** `reports/report/ieee/PauseShop_IEEE_report.pdf`
- **Data and models** (not included; download steps under Setup below):
  - Product catalog: Kaggle Fashion Product Images (Small),
    https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
  - Demo video: *Tears of Steel* (CC BY 3.0) © Blender Foundation | mango.blender.org,
    https://mango.blender.org/
  - Detection evaluation: Fashionpedia validation set, https://fashionpedia.github.io/home/
  - Clothing detector and person segmenter weights: https://huggingface.co/Bingsu/adetailer
  - CLIP ViT-B/32 (OpenAI weights) via open_clip, https://github.com/mlfoundations/open_clip

## Pipeline

1. **Frontend**: a web video player grabs the frame when you pause and sends it to the backend.
2. **Detection + segmentation**: YOLOv8-seg pretrained on DeepFashion2 (13 clothing classes).
3. **Background removal**: each garment's mask cuts it out of the frame.
4. **Description**: CLIP zero-shot matching for type, color and pattern.
5. **Visual search**: CLIP embeddings of the product catalog, searched with FAISS (top 5),
   using the garment's image embedding mixed with the text embedding of its description.
6. **Shopping link**: a Google Shopping search URL built from the description.

## Setup (Windows, PowerShell, CPU only)

Requires Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Download the model weights (clothing detector + person segmenter) and sample test images
python -m scripts.download_assets
```

### Product catalog and search index

Needs a Kaggle API key at `C:\Users\<you>\.kaggle\kaggle.json`
(kaggle.com → Settings → API → Create New Token).

```powershell
# Download the catalog (~600 MB): data/catalog/styles.csv + data/catalog/images/
python -m scripts.download_catalog

# Embed ~17.6k clothing product photos with CLIP and build the FAISS index (~20-25 min on CPU, once)
python -m scripts.build_index
```

### Demo video

Download *Tears of Steel* (720p, 372 MB) from the official Blender mirror into `data/videos/`:

```powershell
curl.exe -L -o data\videos\tears_of_steel_720p.mov http://ftp.nluug.nl/pub/graphics/blender/demo/movies/ToS/tears_of_steel_720p.mov

# Make a copy Chrome can play (.mp4, H.264 + AAC; the .mov is kept). Needs ffmpeg.
python -m scripts.convert_video --video data\videos\tears_of_steel_720p.mov
```

Other clips (e.g. from Pexels) can go in `data/videos/` too. `.mp4`/`.webm` files play directly;
other formats show up in the player as "needs conversion" until converted the same way.

## Web demo

```powershell
python -m scripts.run_demo
```

This loads all models (30-50 s on a laptop CPU), warms them up, and opens
http://127.0.0.1:8000 in the browser. Pick a video, play it, and pause:

- every garment found in the paused frame gets a clickable outline (dashed = no close match);
- clicking one shows its description, the 5 most similar catalog products, and a Google Shopping link;
- garments with no close match say so and offer the Shopping link instead;
- detections nobody is wearing (robots, a newspaper) are skipped, and the status line says so;
- *Shop this scene* lists every garment in the frame;
- pressing play clears everything.

The control bar sits under the video (play/pause, seek bar, mute), so it never covers outlines
at the bottom of the frame. Clicking the picture or pressing Space also plays and pauses.

Everything runs locally and works offline (models, catalog, index and videos are on disk);
only the Google Shopping links need internet. `--no-browser` skips opening a tab, `--port` changes the port.
A pause takes about 0.3 s (no clothing) to 1.5 s (four garments) on a 4-core laptop CPU.

## Scripts

Run every command from the repo root with the venv active. Results are saved to `outputs/`;
a script never overwrites an earlier figure (a taken name gets `_2`, `_3`, ...).

```powershell
# Grab still frames from a video: one every 20 s, plus a contact sheet to pick frames by eye
python -m scripts.extract_frames --video data\videos\tears_of_steel_720p.mov --every 20
python -m scripts.extract_frames --video data\videos\tears_of_steel_720p.mov --times 40 240

# Phase 1: detect + segment clothing (default image: data/test_images/bus.jpg)
python -m scripts.detect_image
python -m scripts.detect_image --images path\to\frame.jpg

# Phase 2: cut each garment out onto a white background (default image: data/test_images/zidane.jpg)
# Saves a comparison figure: box crop | mask cut-out | mask trimmed to its person
python -m scripts.crop_garments --images path\to\frame.jpg

# Phases 3-4: for every garment in a frame, describe it ("navy blue jacket"), build its
# Google Shopping link and find the 5 most similar catalog products
# (default image: data/test_images/zidane.jpg)
python -m scripts.search_similar --frames path\to\frame.jpg

# Phase 4 tuning: compare text/image weights for the search on the tuning frames
python -m scripts.compare_text_weights
```

`search_similar` also writes a `_log.csv` next to the figure: one line per garment with its
size, number of mask pieces, share inside its wearer's mask, description, Google Shopping link
and status (`shown`, `no_good_match`, or `skipped` with the reason).

Settings are in [pauseshop/config.py](pauseshop/config.py), including the on/off switches used
for the report comparisons (`TRIM_MASKS_TO_PERSON`, `REQUIRE_WEARER`, `FILTER_SEARCH_BY_GARMENT_GROUP`,
`EXCLUDE_KIDSWEAR`, `FUSE_TEXT_WITH_IMAGE`) and the tuned values (`MIN_GARMENT_AREA`,
`MAX_GARMENT_PIECES`, `NO_GOOD_MATCH_SCORE`, `TEXT_WEIGHT`).

## Tuning data

The thresholds and weights were chosen on 19 **tuning frames** listed in
[eval/tuning_frames.txt](eval/tuning_frames.txt). The evidence is in `eval/`: hand judgments
of the image-only results (`tuning_judgments.csv`), reference labels per garment
(`tuning_garment_labels.csv`), the text-weight comparison (`text_weight_comparison.csv`) and
the CLIP descriptions (`tuning_descriptions.csv`). The final evaluation uses different frames.

## Evaluation (Phase 6)

```powershell
# Test-frame candidates: one frame per film shot with a large enough person, away from the tuning
# frames and the end credits. Writes eval/eval_frame_candidates.csv + contact sheets to mark by hand.
python -m scripts.pick_eval_frames
python -m scripts.pick_eval_frames --mark          # redraw the sheets after marking torso_visible
python -m scripts.pick_eval_frames --freeze 50     # write eval/eval_frames.txt (refuses to overwrite)

# Detection on the Fashionpedia validation set (COCO box/mask AP per garment group)
python -m scripts.eval_detection --prepare         # download + extract the 1,158 val images (once)
python -m scripts.eval_detection

# Speed: time per pipeline step by number of garments, plus cold start
python -m scripts.eval_speed

# Retrieval, judged blind by hand: six settings (full system, no background removal, no person
# trimming, no group filter, no kidswear filter, image only), products pooled per garment
python -m scripts.eval_retrieval prepare --frames eval/eval_frames.txt --out eval/retrieval_test
python -m scripts.eval_retrieval labels-sheet --run eval/retrieval_test --labels eval/retrieval_test/labels.csv
#   -> open eval/retrieval_test/judge.html, judge, Export CSV
python -m scripts.eval_retrieval score --run eval/retrieval_test --judgments path\to\judgments.csv --labels path\to\labels.csv
```

Results (CSV + PNG) are written to `reports/figures/`, never overwriting earlier files.

Test frames: `eval/eval_frames.txt`, 32 Tears of Steel frames, frozen before any result on them was
looked at. About 50 were planned, but only 32 candidate shots show a person's torso (the film is full of
face close-ups). Judging rule: a product is relevant if it is the same type of garment, roughly the same
colour and made for adults (kids' products never count). An outline that covers two garments is judged
as the garment that covers most of it. The judgments and reference labels are in `eval/retrieval_test/`;
the retrieval, cutoff and description results are summarised in `reports/figures/retrieval_summary.txt`.

## Poster

One-page poster (landscape US letter) with the real results, plus a 3-minute talk script:
`reports/poster/poster.pdf`, `poster_preview.png`, `talk_script.txt`. The editable source is
`reports/poster/poster.html` + `poster.css`; its pictures and charts are in `reports/poster/assets/`.

```powershell
# Charts, pipeline pictures, the two retrieval examples and the QR code, made from the results files
# (existing files are kept: delete one to make it again)
python -m scripts.make_poster_figures
# PDF + PNG preview with headless Chrome (never overwrites: a second run writes poster_2.pdf, ...)
python -m scripts.render_poster
```

The demo screenshot (`assets/demo_screenshot.jpg`) is a live run of the web player, paused at 5:01.

## Report

The project report (19 pages, US letter) is `reports/report/PauseShop_report.pdf`: method, data,
evaluation protocol, results on the held-out test frames, limitations and references.

The same report as an **IEEE two-column conference paper** (8 pages) is
`reports/report/ieee/PauseShop_IEEE_report.pdf`. Its source folder is self-contained and uploads to Overleaf
as is: `main.tex` (based on the official IEEE conference template), `refs.bib`, `IEEEtran.cls`, `IEEEtran.bst`
and `figures/`. To rebuild it with MiKTeX or TeX Live:

```powershell
# charts drawn from reports/figures/*.csv + pictures copied from the poster assets (skips existing files)
.\.venv\Scripts\python.exe -m scripts.make_report_figures
cd reports/report/ieee
pdflatex main; bibtex main; pdflatex main; pdflatex main   # -> main.pdf
```

## Project layout

```
pauseshop/     pipeline code (config, detection, garments, embeddings, catalog, describe,
               pipeline = all steps together, api = web server)
frontend/      the web player (plain HTML/CSS/JS)
scripts/       runnable entry points
eval/          tuning frame list, labels and results; Phase 6 test-frame candidates (small CSV/text files)
reports/       Phase 6 result tables and figures (figures/), poster + talk script (poster/), report PDF (report/),
               IEEE version of the report with its LaTeX source (report/ieee/)
data/          datasets, videos, frames, test images   (not in git)
models/        model weights                           (not in git)
outputs/       debug images from the scripts           (not in git)
```

## Credits

- Clothing detector weights: `deepfashion2_yolov8s-seg.pt` from [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer), trained on DeepFashion2.
- Person segmenter weights: `person_yolov8s-seg.pt` from the same repo.
- Detection framework: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
- Product catalog: [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) by Param Aggarwal, Kaggle.
- CLIP: [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/32 weights via [open_clip](https://github.com/mlfoundations/open_clip); search with [FAISS](https://github.com/facebookresearch/faiss).
- Detection evaluation: [Fashionpedia](https://fashionpedia.github.io/home/) validation set (Jia et al., ECCV 2020), scored with [pycocotools](https://github.com/cocodataset/cocoapi).
- Demo video: *Tears of Steel*, (CC) Blender Foundation | [mango.blender.org](https://mango.blender.org), licensed CC BY 3.0.
