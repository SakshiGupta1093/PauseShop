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
- Demo video: Tears of Steel 720p (CC BY 3.0, Blender Foundation | mango.blender.org) at `data/videos/tears_of_steel_720p.mov`,
  plus the browser copy `tears_of_steel_720p.mp4` (H.264 + AAC, made by `scripts/convert_video.py`).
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
  config.py         all paths, model names, thresholds and on/off switches
  detection.py      Phase 1: ClothingDetector.detect() -> list[Detection]; draw_detections()
                    Phase 2: PersonSegmenter.segment() -> list of person masks
  garments.py       Phase 2: extract_garments() -> list[GarmentCrop] (cutout on white + plain box_crop,
                    wearer + worn_share, skip_reason incl. "not worn by a person")
  embeddings.py     Phase 3: ClipEmbedder.embed_images()/embed_texts() -> normalized 512-d vectors; pad_to_square()
  catalog.py        Phase 3: load_catalog(), embed_catalog(), build_index(); CatalogSearch.search(query_embedding, group),
                    best_image_score(); fuse_query(image, text, weight); is_good_match(best_image_score)
  describe.py       Phase 4: GarmentDescriber.describe(image_embedding, group) -> Description (type/colour/pattern,
                    text, shopping_url); embed_phrases(texts) / embed_description(text) for the fused query
  pipeline.py       Phase 5: PauseShopPipeline (loads all models once).analyze(frame) -> (list[GarmentResult], timings);
                    CLIP batched over all garments of a frame. Used by api.py and search_similar.py.
  api.py            Phase 5: FastAPI app: GET /api/videos, POST /api/analyze, POST /api/warmup; static /videos,
                    /catalog-images, / (frontend). Models loaded + warmed up in the lifespan handler.
  files.py          free_path(): never overwrite a figure (adds _2, _3, ...; also checks _part1 / _log.csv)
frontend/           Phase 5: index.html, style.css, app.js (plain JS, no libraries; SVG overlay for outlines;
                    own control bar under the video)
scripts/            download_assets.py, detect_image.py, extract_frames.py, crop_garments.py,
                    download_catalog.py, build_index.py,
                    search_similar.py (frames -> pipeline -> figure + log),
                    compare_text_weights.py (Phase 4 tuning on the tuning frames),
                    convert_video.py (.mov -> browser .mp4), run_demo.py (one command: server + browser)
data/index/         catalog.faiss, catalog_products.csv (row i = vector i), catalog_embeddings.npy  (git-ignored)
eval/               tuning frames + labels + tuning results (small, committed); Phase 6 eval data later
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

## Tuning frames vs evaluation frames (user rule)
- The 19 frames in `eval/tuning_frames.txt` are **tuning frames**: they were used to pick thresholds and settings
  (MIN_GARMENT_AREA, MAX_GARMENT_PIECES, NO_GOOD_MATCH_SCORE, and the Phase 4 text/image weight).
- **Phase 6 evaluation must use a separate set of frames that were not used for tuning.** Never report numbers on
  tuning frames as evaluation results.
- Evidence behind the thresholds: `eval/tuning_judgments.csv` (one row per garment: frame, garment #, detector label,
  size, pieces, image-only top-1 score, my good/bad judgment, note).
- `eval/tuning_garment_labels.csv`: reference labels per garment (true type, outerwear yes/no/unsure, acceptable catalog
  articleTypes, baseColours and patterns), read off the crop sheets. Used for automatic scoring in Phase 4.
  `scripts/compare_text_weights.py` asserts that the garment order still matches these rows.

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

## Phase 4: description, Google Shopping link, text+image search
- **Description** (`describe.py`): CLIP zero-shot, three separate questions: type (only types of the detector's group;
  for "top" now: t-shirt, shirt, polo shirt, blouse, sweater, sweatshirt, hoodie, jacket, leather jacket, blazer, coat;
  trousers: jeans, trousers, track pants, cargo pants; see the vocabulary cleanup below), colour (16 words),
  pattern (plain/striped/plaid/floral/printed; "plain" left
  out of the text). Each option is averaged over 3 prompt templates ("a photo of {}.", "a cropped photo of {}.",
  "a product photo of {}."), compared with the garment's image embedding (reused from search), softmax with scale 100.
  Text = "colour [pattern] type", e.g. "navy blue plaid shirt". Link = `https://www.google.com/search?tbm=shop&q=...`.
- **Shirt vs jacket fix:** the detector only decides the group; CLIP decides the kind of top. On the 23 tuning tops with
  a clear answer (20 jackets, 3 not): detector right 15/23 (jackets 13/20), CLIP right 20/23 (jackets 19/20, but only
  1 of the 3 non-jackets). The tuning set is too jacket-heavy to rule out a jacket bias, so checked on labelled catalog
  photos (adult tops, embeddings already on disk): CLIP calls 0.1% of 6,256 T-shirts, 1.2% of 2,848 shirts, 10-13% of
  sweaters/sweatshirts and 72% of 249 jackets outerwear. So no general jacket bias; the 2 errors were R11 (plaid shirt
  -> "denim jacket") and R32 (tee whose mask includes the jacket around it).
- Colour right 28/38 (e.g. Zidane's black jacket -> "olive green"); pattern right 33/38.
- **Vocabulary tuning:** "camouflage" was removed: CLIP picked it for 15/38 garments (patchy dark cut-outs); pattern
  accuracy 19/38 -> 33/38. (It slightly helped the fused search, 0.44 vs 0.38 both@5, within noise; honest
  descriptions won.) Removing "raincoat" was tried and rejected: jackets called outerwear 19/20 -> 17/20 and fused
  search a bit worse. A pattern confidence threshold didn't help. One template instead of three: no better.
- **Fusion** (switch `FUSE_TEXT_WITH_IMAGE`, `TEXT_WEIGHT`): `query = normalize((1-w)*image + w*text(description))`,
  so products are ranked by (1-w)*image similarity + w*text similarity. The "no good match" cutoff is still checked on
  the image-only best score (`CatalogSearch.best_image_score`), the score it was tuned on, so 24/14/2
  shown/no-good-match/skipped is unchanged.
- **Weight comparison** (`eval/text_weight_comparison.csv`, 38 garments = 40 minus 2 wrong detections; automatic
  scoring vs reference labels, stricter than my Phase 3 judgments):
  w=0 both@5 0.189 (type 0.40, colour 0.41), 4 lists with 3+/5 right, Hanes in 17 lists, Windrunner in 10;
  w=0.3 0.353; **w=0.4 0.384 (type 0.64, colour 0.60), 15 lists 3+/5, Hanes 5, Windrunner 8** (all 8 are jackets,
  incl. the navy jackets with yellow prints, so no longer a bad hub); w=0.5 0.363, Hanes 1; w=0.6 0.353;
  w=0.75 0.358; text only 0.274. Picked **0.4** (top of a flat 0.3-0.6 plateau; also best on the 24 shown garments,
  0.458 vs 0.267). Jacket type@5: 0.30 -> 0.63.
- Visible wins (`outputs/similar_products_phase4_part1-3.png`, tuning frames): open leather jacket R23 and brown
  military jacket R26 were T-shirts -> 5 dark jackets; red leather jacket R25 -> red/orange jackets; jeans R15 grey
  yoga pants -> black trousers/jeans. Still weak: R21 red patterned shirt ("maroon floral raincoat") -> women's floral
  kurtas; R19 dark trousers ("black leggings") -> yoga capris.
- Latency: describe + description text embedding ~160-210 ms per garment (mostly the text encoder on 3 sentences).
  Phase 5 batches all garments of a frame in one CLIP call (pipeline.py).
- **Vocabulary cleanup (user-requested after the Phase 4 commit, goes into the Phase 5 commit).** New label column
  `ok_clip_types` (acceptable type words per garment) gives type-word accuracy. Per word before (right/used): raincoat
  1/8, denim jacket 0/6, tank top 0/3, leggings 2/3, coat 1/1, cargo pants 0/1. Removed raincoat, denim jacket, tank top
  and leggings (the user asked for leggings + raincoat; leggings was actually right 2/3, those two now say "track pants",
  also acceptable). Kept coat (2/6 after the change; common in adult scenes; removing it too would give type 29/38 but
  outerwear 18/23). Before -> after: type word right 19/38 -> 26/38, whole description (type+colour+pattern) 12/38 ->
  19/38, jacket/not-jacket 20/23 -> 19/23, catalog T-shirts/shirts called outerwear unchanged (0.1% / 1.0%).
  Cost: fused search both@5 at w=0.4 0.384 -> 0.353 (within noise; 0.4 still the best weight), Hanes hub 5 -> 6 lists.

## Phase 5: web demo
- **Video:** `scripts/convert_video.py` makes `<name>.mp4` next to the original (never overwrites). The ToS .mov is
  H.264 Main yuv420p + MP3, so video is stream-copied and audio converted to AAC 192k, `+faststart` (48 s, 372 MB).
  ffmpeg is found on PATH or in `C:\msys64\ucrt64\bin`. The player lists .mp4/.webm; a .mov/.mkv/... without an .mp4
  twin is listed disabled as "needs conversion".
- **Backend** (`api.py`): POST `/api/analyze` (multipart field `frame`) returns `frame_size`, `timings_ms`
  (detection, people_and_cutouts, clip, search, total, server_total), `no_good_match_cutoff` and per garment: id,
  status (shown / no_good_match / skipped + skip_reason), detector label + confidence, group, box, outline (polygons
  from cv2.findContours + approxPolyDP at 0.4% of the perimeter, specks < 5% left out), description, shopping_url,
  details (type/colour/pattern + scores), best_image_score, thumbnail (cut-out JPEG data URL, 200 px), 5 products
  (name, article_type, colour, gender, score, image_url `/catalog-images/<id>.jpg`, Google Shopping URL for the name).
  Skipped garments have no description/products and are not drawn. One lock: frames are analyzed one at a time.
  Static: `/videos` (Starlette FileResponse supports Range -> 206, so seeking works), `/catalog-images`, `/` frontend.
- **Frontend:** pause -> canvas grab (scaled to <= 1280 px wide) -> JPEG -> POST; spinner while waiting; SVG overlay
  with viewBox = frame size (preserveAspectRatio meet = same as the video's letterboxing), one polygon per mask piece,
  number badge, dashed outline for no_good_match; only shapes take clicks (pointer-events), so the rest of the video
  still toggles play. Sidebar: thumbnail, description, type/colour/pattern chips, detector label, Shopping button, 5
  products (each links to a Shopping search for its name) or "No close match found" + Shopping link + a collapsed
  "show the closest catalog items anyway". "Shop this scene" cards under the video. Play/seek clears everything;
  seeking while paused analyzes the new frame; stale answers are ignored (request counter + AbortController).
  DOM built with an `el()` helper (no innerHTML).
- **Run:** `python -m scripts.run_demo [--no-browser] [--port N]`: checks the setup files exist, sets
  `HF_HUB_OFFLINE=1` and `YOLO_OFFLINE=1` before importing the libraries, starts uvicorn on 127.0.0.1:8000, loads +
  warms up the models (22-49 s), opens the browser. Tested with HTTP(S)_PROXY pointing at a dead port: loads and runs,
  so nothing needs the internet. Hides the harmless Windows asyncio ConnectionResetError tracebacks.
- **Per-pause time** (server, 1280x534 ToS frames, machine otherwise quiet): ~0.2-0.35 s with no clothing, 0.4-0.6 s
  for 1 garment, 0.8-1.0 s for 3, 1.2-1.8 s for 4 (CLIP step largest). In the browser add ~0.1-0.3 s (canvas JPEG +
  upload); measured 0.6-1.7 s for typical frames. While headless Chrome was decoding video on the same CPU: up to 2.4-3.7 s.
- **Slow first pause after idle = RAM paging (found while testing):** laptop has 7.8 GB RAM, ~0.9 GB free; the server
  has 3.7 GB private memory but Windows trimmed its working set to ~217 MB while idle (Memory Compression 1.4 GB). The
  next pause then took 7-20 s (every step slow: CLIP 16 s, search 1 s, detection 4.5 s). Fix: POST `/api/warmup`
  (runs the pipeline on the warm-up image) called by the player on page load and on every play (at most every 30 s),
  so the models are paged back in while the video plays. For the live demo: close heavy apps.
  Controlled re-test (headless Chrome, 150 s idle, play 5 s, pause): without warm-up 1.30 s, with warm-up 0.81 s;
  the 7-20 s paging did not recur in that test (it depends on memory pressure), so warm-up is a safeguard.
- **False positives on things nobody wears** (robot at 612 s in the credits, robots at 300/500 s, newspaper at 80 s
  as "skirt") were drawn as garments. Fixed by `REQUIRE_WEARER` (see "Demo fixes" below). Correction of an earlier
  note: 720/730 s are NOT empty credits but the last scene, a man sitting on a robot pile; the "long sleeved dress"
  there is his real jacket + trousers read as one garment (57% / 92% inside his person mask), so it stays.
- Screenshots: `outputs/phase5/*.png` (headless Chrome via the DevTools protocol, scratch script; not committed).

## Demo fixes (after Phase 5, before Phase 6)
a) **`REQUIRE_WEARER`** (config switch, default True): a garment must lie >= `MIN_PERSON_OVERLAP` (50%, unchanged
   from Phase 2) inside one person mask, else skip_reason "not worn by a person (N% inside a person < 50%)"; skipped
   garments are not drawn. `extract_garments` now finds the wearer whenever person masks are given (not only when
   trimming); `GarmentCrop.worn_share` = share inside the best person (logged as `worn_pct` by search_similar).
   The pipeline segments people if TRIM_MASKS_TO_PERSON or REQUIRE_WEARER is on.
   - Tuning frames: all 40 garments lie >= 76% inside a person, so none is lost. Regression run
     (`outputs/demo_fixes/tuning_check_*`): 24 shown / 14 no good match / 2 skipped, same statuses, and the 38
     searched garments have exactly the descriptions in `eval/tuning_descriptions.csv`.
   - Other 10 s frames (detection + person overlap only, no retrieval looked at): 5 of 23 detections skipped:
     robots 300 s (dress, 0 people), 500 s (trousers, 2%), 612 s (shorts, 0 people), newspaper 80 s (skirt, 9%),
     540 s "shirt" mask that was mostly holographic background (61% of the frame, 21% on the man; skipping is right,
     the cut-out would be mostly background). Lowest worn share of a real garment elsewhere: 57% (720 s outfit).
     No threshold was tuned on these frames. 500 s and 540 s are Phase 6 candidates: at 500 s the only detection is
     robots, so the frame has no garments to evaluate.
   - In the player: 80 / 300 / 612 s now say "0 garments found (1 skipped: not worn by a person)"; hovering the status
     line shows the full reasons and server timings.
b) **Own control bar under the video** (native `controls` removed): play/pause, time, seek bar (accent colour), mute.
   Clicking the picture (not a garment) and Space also play/pause. The overlay sits in `.stage` with only the video,
   so it covers the video exactly (checked: same rect) and never the bar. Before, the native bar covered the bottom
   ~50 px (trousers) and the overlay sat on top of the bar (clicking the seek bar over a garment selected it).
   Seeking while paused waits 250 ms after the last "seeked" before analyzing: one 12-step drag sent 1 request.
c) **Warm-up on page load never fired** (found while testing): `lastWarmUp = 0` and `performance.now()` starts at 0
   on page load, so every warm-up in the first 30 s was skipped (incl. the first play of a fresh page). Now
   `-Infinity`. Checked: page load now logs a warm-up (it took 7.7 s after ~2 min idle = the paging it exists for).
- Checked in headless Chrome (scratch script `demo_check.py`, DevTools protocol over `websockets`): real mouse
  clicks 5 px above the bottom of the video select the trousers at 40 s and the cargo pants at 30 s; play button,
  Space, click-on-video all toggle. Screenshots: `outputs/demo_fixes/*.png` (not committed). Before/after of the
  bar: `outputs/phase5/03_bridge_garment4.png` vs `outputs/demo_fixes/02_t040_lowest_garment_clicked.png`.
- Latency during this session was higher than in Phase 5: 4 garments 2.4-2.8 s server-side even with headless Chrome
  closed (one 8 s outlier, CLIP 6.9 s), with 0.8 GB of 7.8 GB RAM free and the user's Chrome open. Nothing in these
  fixes adds per-pause work (people were already segmented for trimming). Close heavy apps before presenting.

## Known issues and notes for later phases
- Class confusion between shirt and outwear (bus.jpg fleece, Tears of Steel military jacket and patterned jacket all
  labelled "long sleeved shirt"). Handled in Phase 4: CLIP's type is used in the description.
- In tight close-ups the person segmenter itself can assign a neighbour's arm to the wrong person (240 s frame: hand
  on shoulder stays in the plaid shirt's mask). Trimming can't fix that.
- When one person's arm crosses in front of another's garment, trimming removes that band (correct, but leaves a gap in the cut-out).
- Occluders such as bridge railings stay inside garment masks.
- `outputs/analysis/my_judgments.csv` is copied to `eval/tuning_judgments.csv` (committed with Phase 4).
- Phase 6: the description quality (type/colour/pattern) and the fusion on/off comparison need checking on the
  evaluation frames too; the tuning set is mostly dark jackets from one film.
- Catalog photos are tiny (60x80) and blurry after upscaling, while query crops are sharp: a domain gap. Matching relies
  on colour/shape/garment type more than fine texture.
- `kaggle==2.2.5` imports `six` without declaring it: `six` is pinned in requirements.txt.
- Hugging Face prints a symlink warning on Windows (no Developer Mode); harmless. `HF_HUB_DISABLE_SYMLINKS_WARNING=1` hides it.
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
- [x] Phase 4: CLIP zero-shot descriptions + Google Shopping link + text/image fusion (TEXT_WEIGHT 0.4)
  (committed 817c8b4, pushed)
- [x] Vocabulary cleanup + never-overwrite figures (user-requested; in the Phase 5 commit)
- [x] Phase 5: video conversion, pipeline.py, FastAPI backend, web player, run_demo (committed 39714f6, pushed)
- [x] Demo fixes: REQUIRE_WEARER, own control bar under the video, page-load warm-up bug (see "Demo fixes")
- [ ] Phase 6: evaluation scripts + figures

## Next steps (start here in a new session)
State on 2026-12-13 (later): Phases 1-5 committed and pushed; the demo fixes (REQUIRE_WEARER, own control bar,
page-load warm-up) are done, see "Demo fixes" above. Next: Phase 6, after the user's go-ahead.
Same rules as always: one step at a time, show results, wait for the user's yes before committing.
To see the demo: `.\.venv\Scripts\python.exe -m scripts.run_demo` (port 8000 must be free).

### 1. Demo issues still open (not planned as fixes)
Weak results that pass the cutoff (190 s blurry back view -> green T-shirt + Hanes hub; 570 s cargo pants -> grey
yoga pants); RAM paging on the 7.8 GB laptop (warm-up on page load + play; close heavy apps before presenting);
720/730 s outfit labelled "long sleeved dress" (jacket + trousers as one garment).

### 2. Phase 6: evaluation (after the user's go-ahead)
Rule: report numbers only on **evaluation frames that were not used for tuning** (never `eval/tuning_frames.txt`).
1. **Pick and freeze the evaluation frames (~50)** before looking at any results: `eval/eval_frames.txt`.
   Candidates: Tears of Steel frames with people at non-tuning times (from the Phase 5 sweep: 160, 190, 220, 250,
   320, 380, 400, 430, 500, 540, 560, 570 s), more from `extract_frames --every 5` + contact sheet (skip tuning times
   and near-duplicates of them), and Pexels clips if the user adds some (brighter scenes, casual tops: the tuning set
   is mostly dark jackets). Label every garment like `eval/tuning_garment_labels.csv` (type, outerwear, ok type words,
   ok article types, colours, patterns).
2. **Detection on Fashionpedia val** (links under Known issues; 14 MB annotations + 236 MB images, into data/):
   map Fashionpedia categories to our coarse groups (top / outerwear / trousers / shorts / skirt / dress), run the
   detector on a sample (e.g. 500-1,000 images, ~0.3 s each on CPU), report per-group precision / recall / AP@0.5
   (boxes, masks if time allows). Script e.g. `scripts/eval_detection.py`.
3. **Retrieval relevance on the evaluation frames** (the proposal's main experiment): manual top-5 judgment, same
   criterion as tuning ("good" = at least 3 of 5 plausible: same kind of garment, similar main colour), comparing
   - background removal: mask cut-out vs plain box crop (`GarmentCrop.box_crop`), the key comparison;
   - text+image fusion on vs off (`FUSE_TEXT_WITH_IMAGE`);
   - optionally person trimming, group filter, kidswear filter.
   Judge blind: figures with the configuration hidden/shuffled, key kept separately. Also the automatic both@5 score
   against the reference labels. Script e.g. `scripts/eval_retrieval.py` (makes judgment sheets, reads the judgments
   CSV, computes the tables).
4. **Description quality** on the evaluation frames: type / colour / pattern / whole-description accuracy; detector
   vs CLIP on shirt vs jacket.
5. **Re-check the "no good match" cutoff** (tuned margin was thin: 0.707 vs 0.70) and the skip thresholds.
6. **Latency**: per-pause time by number of garments (server log lines `Pause: ...`), cold start time.
7. Small result PNGs to `reports/figures/` (committed); tables (CSV) to `eval/` or `reports/`.
