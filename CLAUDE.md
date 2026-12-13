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
- Catalog: Kaggle `paramaggarwal/fashion-product-images-small` (small version only), in `data/catalog/`
  (`styles.csv` + `images/<id>.jpg`; `myntradataset/` is an identical duplicate copy from the zip, unused).
  44,441 photos, all **60x80 px** on white. 22 malformed CSV rows are skipped.
  After filtering (Topwear/Bottomwear/Dress, minus scarves/belts/stockings/swimwear etc.) and dropping 729 duplicate
  photos (same file hash under different ids): **17,627 products**: top 14,652, trousers 1,908, shorts 498, dress 455, skirt 114.
  Tops are dominated by T-shirts (~7k) and shirts (~3k); only ~300 jackets/blazers/outerwear.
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
  embeddings.py     Phase 3: ClipEmbedder.embed_images()/embed_texts() -> normalized 512-d vectors; pad_to_square()
  catalog.py        Phase 3: load_catalog(), embed_catalog(), build_index(); CatalogSearch.search(image, group)
  describe.py       Phase 4 (todo): zero-shot description + Google Shopping link
  api.py            Phase 5 (todo): FastAPI server
frontend/           Phase 5 (todo)
scripts/            download_assets.py, detect_image.py, extract_frames.py, crop_garments.py,
                    download_catalog.py, build_index.py, search_similar.py (frames -> detect -> crop -> search)
data/index/         catalog.faiss, catalog_products.csv (row i = vector i), catalog_embeddings.npy  (git-ignored)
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
- **Phase 3 search design:**
  - CLIP = open_clip `ViT-B-32-quickgelu` + `openai` weights (plain `ViT-B-32` warns of a QuickGELU mismatch with the
    OpenAI weights). Weights cached in `models/clip/`.
  - Every image is padded to a white square before CLIP preprocessing (CLIP center-crops, which would cut tall images).
  - FAISS `IndexFlatIP` on L2-normalized embeddings = exact cosine search (milliseconds for 17.6k vectors).
  - **Garment-group filter** (switch `FILTER_SEARCH_BY_GARMENT_GROUP`): detector class -> coarse group
    (`DETECTOR_CLASS_TO_GROUP`: top / trousers / shorts / skirt / dress; all 6 upper-body classes = "top" because the
    detector confuses shirt vs outwear). Products get a `garment_group` column; search uses a FAISS `IDSelectorBatch`
    per group (exact filtering). Without the filter, 4 of 5 test queries returned wrong-group items (black shorts for a black jacket).
  - Dedupe catalog photos by md5 at load time (the same photo had filled 3 of 5 result slots).
- **Phase 3 findings (13 garments from zidane + 4 Tears of Steel frames, filter on):** good matches for solid crops
  (Zidane jacket -> black jackets; plaid shirts -> check shirts; jeans -> jeans; 280 s jacket -> jackets). Weak for
  fragmented cut-outs (open jacket = two strips, occluded pieces): they drift to kids' printed T-shirts, and one "hub"
  product (Levis Kids "Dean White Black" tee) appears in 7 of 13 top-5 lists.
  - Tried and rejected: **mean-centering** the embeddings (standard hubness fix) didn't help: hub in 8/13 and the
    plaid shirts lost their check-shirt matches.
  - Early sign for Phase 6 (5 queries): cut-out beat the plain box crop on jeans and Zidane's jacket; the box crop of the
    bus fleece picked up the blue bus and returned navy shirts.
- Phase 3 timings: index build 20.7 min (14 images/s, once). Search 75-260 ms per garment after the first.
  Cold start of a fresh Python process (imports + loading detector, person model, CLIP, index) ~12-30 s, once per server start.

## Phase 3 fixes (user-requested, after the Phase 3 commit)
Test set: 19 frames (zidane.jpg + Tears of Steel at 40, 180, 240, 280 s + new 30, 130, 170, 230, 270, 290, 310, 350,
360, 410, 450, 510, 520, 550 s), 40 garments. I judged each top-5 list: "good" = at least 3 of 5 products plausible
(same kind of garment and similar main colour). Result: 13 good, 25 bad, 2 wrong detections (R13 jacket bottom as
"trousers", R40 coat as "skirt"). Judgments: `outputs/analysis/my_judgments.csv` (not in git; row ids match
`outputs/analysis/all_garments_log.csv` and `all_garments_part*.png`, made with skipping/cutoff disabled).
1. **Kidswear excluded at search time** (switch `EXCLUDE_KIDSWEAR`, no rebuild): CatalogSearch builds its FAISS
   ID selectors only from allowed products. Kidswear = gender Boys/Girls OR a kids word in the name
   (`KIDSWEAR_NAME_PATTERN`), because many kids' items are labelled Men/Women (the "Levis Kids ... Dean White Black" hub
   is gender "Men"). Excludes 1,259 of 17,627. The 51 Men/Women items caught by name were all kids brands.
   Side effect: new hubs appear ("Hanes Men Black Pack of 3 T-shirt" in 17 of 40 lists, "Nike Windrunner Yellow Jacket"
   in 10, Urban Yoga capris for trousers). Hubness is a general CLIP image-to-image issue here.
2. **Skip too small / too fragmented** (`MIN_GARMENT_AREA` = 1.5% of frame, `MAX_GARMENT_PIECES` = 2,
   `MIN_PIECE_SHARE` = 5% specks ignored). `GarmentCrop` now has `area_fraction`, `pieces`, `skip_reason`; skipped
   garments are kept and logged, not searched. Data: the only 2 garments under 1.5% were bad/wrong; the next (1.95%) was
   good. Piece count is a weak signal (2-piece garments good 2/8 vs 1-piece 11/30) and open jackets are naturally 2
   pieces, so a limit of 1 would drop good results (Zidane, R14). No garment had more than 2 significant pieces.
   The user's example (240 s #1, two scraps) is caught by the score cutoff instead (top score 0.578).
3. **"No good match" cutoff** `NO_GOOD_MATCH_SCORE` = 0.70 (`catalog.is_good_match()`): the user's pattern holds only at
   the low end. Good lists' top-1 scores: 0.707-0.860 (median 0.793); bad: 0.578-0.792 (median 0.699). Every list
   below 0.70 was bad (13 of 25 bad, 0 of 13 good). Above 0.70 they overlap (bad up to 0.792), and scores are not
   comparable across groups (bad trousers median 0.716). Margin is thin (0.707 vs 0.70); recheck in Phase 6.
   Other cutoffs: 0.75 drops 19 bad / 4 good; 0.80 drops 25 bad / 7 good.
4. Final run with all fixes: 40 garments -> 24 shown (13 good = 54%, was 13/40 = 33%), 14 no good match (all bad or
   wrong detection), 2 skipped. Figures: `outputs/similar_products.png` (before) vs `outputs/similar_products_after.png`
   (same 5 frames, after), `outputs/similar_products_new_frames_part1/2.png` (14 new frames), each with a `_log.csv`.
- `search_similar.py` log statuses: `shown`, `no_good_match`, `skipped` (+ reason); NO GOOD MATCH rows are red in the figure.

## Known issues and notes for later phases
- Class confusion between shirt and outwear (bus.jpg fleece, Tears of Steel military jacket and patterned jacket all
  labelled "long sleeved shirt"). The Phase 4 CLIP description can refine the garment type.
- In tight close-ups the person segmenter itself can assign a neighbour's arm to the wrong person (240 s frame: hand
  on shoulder stays in the plaid shirt's mask). Trimming can't fix that.
- When one person's arm crosses in front of another's garment, trimming removes that band (correct, but leaves a gap in the cut-out).
- Occluders such as bridge railings stay inside garment masks.
- **Phase 4 plan (user approved the idea):** combine the image embedding with the CLIP text embedding of the
  Phase 4 description (e.g. "a navy blue jacket") into one query vector, as a config on/off switch for the report.
- `outputs/analysis/my_judgments.csv` is report-relevant but git-ignored; consider moving it to `reports/` in Phase 6.
- Catalog photos are tiny (60x80) and blurry after upscaling, while query crops are sharp: a domain gap. Matching relies
  on colour/shape/garment type more than fine texture.
- `kaggle==2.2.5` imports `six` without declaring it: `six` is pinned in requirements.txt.
- Hugging Face prints a symlink warning on Windows (no Developer Mode); harmless. `HF_HUB_DISABLE_SYMLINKS_WARNING=1` hides it.
- **Phase 5 note:** the .mov is H.264 + MP3; if a browser won't play it, remux without re-encoding:
  `ffmpeg -i tears_of_steel_720p.mov -c copy -movflags +faststart tears_of_steel_720p.mp4`.
- **Phase 5 note:** load all models once at server startup (~25-30 s cold), then each pause is fast.
- Fashionpedia's categories differ from DeepFashion2's (sleeve length is an attribute there, not a class). Phase 6 needs a mapping to coarse groups (top / outerwear / bottoms / dress ...).
- Fashionpedia val links (checked live): `https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json` (14 MB), `https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip` (236 MB).
- Phase 6 idea: `scripts/extract_frames.py --every N` + the contact sheet is a quick way to pick the ~50 evaluation frames.

## Progress
- [x] Phase 1: setup + detection/segmentation on test images (committed 8088bc1, pushed)
- [x] Tears of Steel downloaded, frames extracted, Phase 1 checked on 4 movie frames
- [x] Phase 2: person segmentation, mask trimming (switchable), background removal + garment crops (committed and pushed)
- [x] Phase 3: catalog download, dedupe + garment groups, CLIP embeddings, FAISS index, search test with group filter
  (committed 2e85d16, pushed)
- [x] Phase 3 fixes: kidswear filter, skip small/fragmented garments, no-good-match cutoff, 14 more test frames
  (committed and pushed)
- [ ] Phase 4: CLIP zero-shot descriptions + Google Shopping link
- [ ] Phase 5: FastAPI backend + web player
- [ ] Phase 6: evaluation scripts + figures
