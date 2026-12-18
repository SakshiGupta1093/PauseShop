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
                    CLIP batched over all garments of a frame. Used by api.py, search_similar.py, eval_speed.py.
                    timings keys: detection, person_segmentation, cutouts, clip_embedding, description, search, total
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
                    Phase 6: pick_eval_frames.py (candidate test frames, --mark, --freeze N),
                    eval_detection.py (Fashionpedia val COCO AP), eval_speed.py (latency per step + cold start),
                    eval_retrieval.py (prepare / labels-sheet / score / synthetic-judgments; blind judge.html)
                    Poster: make_poster_figures.py (assets from the results files; skips existing files),
                    render_poster.py (headless Chrome -> PDF + 2x PNG preview, free_path, checks 1 page)
                    IEEE report: make_report_figures.py (2 column-width vector charts drawn from
                    reports/figures/*.csv + pictures copied from the poster assets into reports/report/ieee/figures/;
                    skips existing files; asserts it never writes to reports/figures/)
data/index/         catalog.faiss, catalog_products.csv (row i = vector i), catalog_embeddings.npy  (git-ignored)
eval/               tuning frames + labels + tuning results (small, committed); Phase 6: eval_frames.txt (frozen
                    test frames), eval_frame_candidates.csv, retrieval_test/ (the judging run: CSVs committed;
                    judge.html, visuals/ and label_*.jpg git-ignored, regenerable with `prepare`)
reports/figures/    Phase 6: result CSVs + small PNGs (detection, latency; retrieval after judging), committed
reports/poster/     poster.html + poster.css (editable source), assets/, poster.pdf, poster_preview.png,
                    talk_script.txt (3-minute talk), committed
reports/report/     PauseShop_report.pdf: PDF export of the report (the editable original is a Claude Doc);
                    IEEE-conference-template-062824/ + IEEE*.bib/.bst/README: the official IEEE files (user's
                    download, never edited)
reports/report/ieee/ IEEE two-column version: main.tex, refs.bib, IEEEtran.cls/.bst (copies), figures/,
                    PauseShop_IEEE_report.pdf (8 pages). Self-contained (Overleaf-ready); LaTeX build files and
                    main.pdf are git-ignored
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
  (detection, person_segmentation, cutouts, clip_embedding, description, search, total, server_total; split into
  these steps in Phase 6, before that people_and_cutouts + clip), `no_good_match_cutoff` and per garment: id,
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

## Phase 6 (overnight 2026-12-13/14; part 1 committed 2026-12-14; test frames frozen 2026-12-15)
User decisions (2026-12-13): test frames from Tears of Steel only (no Pexels); I draft the reference labels from
crops and the user reviews them; keep the ~10 candidate shots that contain a Phase 5 sweep frame; pycocotools==2.0.11
added; stats simple (P@5, good-list rate, hit@5 per setting; bootstrap CIs/tests only if quick).
User decisions (2026-12-15):
- Accept the 32 frames that pass the torso rule (option a). **We planned ~50 test frames, but the torso rule left 32.**
- **Kids' products are NOT relevant**, even if type and colour fit (the scenario is shopping for what an adult on
  screen wears). On the judging page, and also in the automatic both@5 rule + the synthetic test judgments.
- **Outline covering two garments** (e.g. a tee + the jacket around it): judge it as the garment covering most of the
  outline; flag only if roughly half and half. On the judging page (guide + flag checkbox text).
- No pipeline results on the test frames may be shown to the user outside the blind judging page (no descriptions,
  statuses, scores, products, skip counts). Do not print/show garments.csv or lists.csv of eval/retrieval_test.
**Limitations to state in the report:**
- Small cast, repeated outfits: test frames are held-out *frames*, not held-out *garments*; the same characters'
  clothes appear in tuning and test frames (from other shots/angles).
- About 10 candidate shots contain a frame from the Phase 5 sweep (160-570 s) whose pipeline results I saw. Nothing
  was tuned on them and frames are chosen by a fixed rule, so they are kept (user decision).
Decisions made overnight (my calls, review them):
- End credits = 588.0-709.5 s (exact shot cuts); the scene after the credits (man on the robot pile, 709.5-734 s) is a
  film scene and may supply candidates. (The plan's count of 72 shots wrongly cut everything after 612 s and
  included a credits frame at 611 s.)
- scipy is not installed and was not added: stats use numpy only (bootstrap) + an exact sign test (math.comb).

### Step 1 done: test frames (frozen 2026-12-15: 32 frames in `eval/eval_frames.txt`)
`scripts/pick_eval_frames.py` (person model only; no clothing detector or search ran on these frames):
137 shots (ffmpeg scene > 0.3, cuts cached in data/frames/tears_of_steel_720p/shot_cuts.txt); samples every 2 s
at odd seconds from the .mov (same OpenCV seeking as the tuning frames); one frame per allowed shot (sample closest
to the shot middle; shots too short for a sample use their middle frame: that fix added 6 short shots).
-> **78 candidate shots** in `eval/eval_frame_candidates.csv` (frames saved to data/frames/tears_of_steel_720p/);
`eval/eval_frame_candidates_first_pass.csv` = the first run (72 shots, before the short-shot fix), kept.
**Torso rule marked by me: only 32 of 78 pass** (column torso_visible + note). Most failures are face close-ups
(the film is full of them); C01/C02 (11 s, 15 s) are rocket engines the person model took for people. 7 of the 32
contain a frame seen in Phase 5. Marked sheets: `outputs/phase6/eval_candidates_sheet{1..3}_4.jpg` + `sheet4_2.jpg`
(green = yes, red = no; earlier numbered sheets are older drafts).
**32 < the ~50 planned.** Options were: (a) accept 32 frames; (b) narrow the tuning window from +-5 s to +-3 s
(~8 more shots, but neighbouring shots of tuning scenes); (c) a 2nd frame from long shots (only C77/C78 >= 8 s).
**The user chose (a)** (2026-12-15), marks unchanged. Frozen with `python -m scripts.pick_eval_frames --freeze 50`:
all 32 passing candidates, no random draw; the file header says ~50 were planned and only 32 passed
(`freeze()` now adds that line whenever fewer pass than asked for).

### Step 2 done: detection on Fashionpedia val (`scripts/eval_detection.py`)
Downloaded val_test2020.zip (236 MB; there is no val-only archive), extracted only the 1,158 validation images to
`data/fashionpedia/val_images/` (`--prepare`), deleted the zip. Detector with the app's settings except
confidence 0.001 and max 100 detections (COCO standard); 0.33 s per image; detections cached in
`data/fashionpedia/detections_val.json` (4.6 MB). pycocotools COCO AP. Results `reports/figures/detection_fashionpedia.csv`
+ `detection_fashionpedia_pr.png`:
| group | GT | box AP | box AP50 | mask AP | mask AP50 | P / R at conf 0.25 |
|---|---|---|---|---|---|---|
| trousers (pants) | 314 | 0.624 | 0.841 | 0.459 | 0.781 | 0.61 / 0.90 |
| shorts | 106 | 0.483 | 0.733 | 0.309 | 0.584 | 0.64 / 0.78 |
| skirt | 162 | 0.407 | 0.519 | 0.314 | 0.490 | 0.58 / 0.61 |
| dress | 508 | 0.655 | 0.794 | 0.527 | 0.771 | 0.77 / 0.83 |
| **mean of 4 clean** | 1090 | **0.542** | **0.722** | **0.402** | **0.656** | 0.65 / 0.78 |
| top (approximate) | 921 | 0.546 | 0.667 | 0.323 | 0.592 | 0.74 / 0.68 |
| split: outerwear (jacket, coat) | 287 | 0.480 | 0.561 | 0.292 | 0.528 | 0.80 / 0.60 |
| split: shirt (shirt, top, sweater) | 600 | 0.426 | 0.528 | 0.254 | 0.451 | 0.58 / 0.59 |
"top" recall stops at ~0.77 (layers: Fashionpedia outlines jacket AND inner top). Masks score well below boxes
(DeepFashion2 vs Fashionpedia mask style + 640 px input). Split: cardigan/vest = ignore regions (iscrowd).
Domain: Fashionpedia is fashion photography (mostly full-body), not film frames.

### Step 3 done: speed benchmark (`scripts/eval_speed.py`)
`pipeline.py` timings are now split per step (keys: detection, person_segmentation, cutouts, clip_embedding,
description = zero-shot + description text embedding, search, total); api.py passes all keys through unchanged.
Frames: data/test_images/*.jpg + the 10 s video frames that lie in no candidate shot (47 frames, some of them tuning
frames: fine for speed, nothing is tuned on latency; candidate test shots left out so I see no pipeline output on
them). 3 runs per frame, round-robin, after a warm-up. **Clean conditions** (user closed Chrome and other apps; only
VS Code + Claude Code running): 7.8 GB RAM, free 1.21 GB at start, 0.68 GB after loading the models. torch 4 threads.
Results `reports/figures/latency_summary.csv`, `latency_runs.csv`, `latency_cold_start.csv`, `latency_by_step.png`,
`latency_conditions.txt`:
| garments searched | frames | runs | median total | IQR | max |
|---|---|---|---|---|---|
| 0 | 25 | 75 | 0.24 s | 0.21-0.29 | 0.54 |
| 1 | 8 | 24 | 0.59 s | 0.43-0.65 | 1.18 |
| 2 | 7 | 21 | 0.78 s | 0.65-0.90 | 2.45 |
| 3 | 4 | 12 | 0.87 s | 0.79-0.95 | 1.30 |
| 4 | 3 | 9 | 1.12 s | 1.03-1.35 | 1.70 |
141 runs: 2 over 1.5 s, none over 3 s. Share of time on frames with garments: description 34% (text encoder),
detection 19%, person segmentation 19%, CLIP image embedding 19%, cut-outs 7%, FAISS search 2%.
Cold start (fresh process to first answer, 3 runs): 41-57 s wall (imports 6-13 s, model + index loading 30-38 s,
warm-up 1.5-2.7 s). Slower than the 22-49 s seen in Phase 5 (memory-tight laptop; loading is mostly disk/paging).

### Step 4 done: blind judging tool + analysis, tested end to end on the TUNING frames (`scripts/eval_retrieval.py`)
Nothing here is a result: tuning frames, and the judgments were synthetic or random clicks.
- `prepare` on eval/tuning_frames.txt -> `outputs/phase6/retrieval_tuning_dryrun_2/` (use this one; `..._dryrun/`
  has the old judge.html with the keyboard bug below). 40 garments (2 skipped by the app, still judged), 651 unique
  garment+product pairs to judge (+164 in the 10 repeats) instead of 1,200; ~3 min. Checks passed: same 24/14/2
  statuses and the same 40 descriptions as `eval/tuning_descriptions.csv`; the `full` lists are identical to the live
  pipeline's (9/9 garments checked); kids' products only in `no_kids_filter` (89 of its 200 slots!), other-group
  products only in `no_group_filter` (77 of 200); a second prepare run gave byte-identical lists and judging order.
- judge.html (6.7 MB, self-contained) tested in headless Chrome (scratch `judge_check.py`): real mouse clicks on
  cards toggle, flag dims the grid, Next/Previous/arrow keys/Enter, progress survives a reload (localStorage), a
  simulated judge went through all 50 items, the real "Export CSV" download == buildCsv(), 815 rows = every product
  of every item, relevant count matches the page state, 0 JS errors; the page text shows no setting names/scores.
  **Bug found and fixed:** after ticking the flag checkbox the arrow keys stopped working (focus stayed on the
  checkbox and the key handler ignored inputs). Now the checkbox gives focus back; held-down keys are ignored;
  Enter on a focused Next button moves exactly one garment (tested).
- `score` tested with synthetic judgments (made from the labels) and with the random-click browser export: all tables,
  CIs, sign tests, trim subset, cutoff sweep + figure, skipped/flagged checks, self-agreement (5% flipped repeats ->
  0.94 agreement, kappa 0.84; random clicks -> kappa 0.09, as it should be), description accuracy, automatic both@5.
  Consistency with Phase 4: automatic both@5 of `full` 0.351 (Phase 4: 0.353), shirt vs jacket detector 15/23,
  CLIP 19/23 (same as Phase 4). Fixed a pandas 3 deprecation (join suffixes).
- Safety: judgment files with SYNTHETIC in the name get a "SYNTHETIC TEST DATA" watermark and header, and `score`
  refuses to write them to reports/figures. `score` refuses labels that fail the label check (next step).
- Judging guide on the page (in JUDGE_HTML; open by default since 2026-12-15): type families (T-shirt/polo/top;
  shirt/blouse; sweater/sweatshirt/hoodie/cardigan; jacket/coat/blazer; jeans/trousers; track pants; shorts; skirt;
  dress/jumpsuit), colour families, and the user's two rules of 2026-12-15 (kids' products never relevant; two-garment
  outlines judged as the majority garment, flagged only if about half/half). Main rule: same type + roughly the same
  colour + made for adults.
- Blinding limit (for the report): the judge never sees which setting found a product, but some products can only
  come from one setting (kids' names "Boys/Girls/Kids" -> no_kids_filter; another garment group -> no_group_filter).

### Step 5 done: reference labels for the tuning frames, as a format check only
`outputs/phase6/retrieval_tuning_dryrun_2/labels_draft_tuning.csv` (G001-G040, same columns as
`eval/tuning_garment_labels.csv`, which was NOT changed). Drafted from the label sheets with the *current* CLIP
vocabulary. New `check_labels()`: columns, one row per garment of the run, frame/garment match, is_outerwear yes/no/
unsure for tops and "-" otherwise, every word must be a CLIP type word of the garment's group, a catalog article type,
a catalog colour or a pattern word. `labels-sheet` prints the check and draws the review sheet (now with catalog types
+ note; label_review_*_3.jpg); `score --labels` stops if the check fails. The draft passes; the old tuning labels fail
on 4 words removed from the vocabulary ("leggings" x3, "raincoat"), which are harmless dead words there.
Draft vs old labels (not independent: I wrote both): types/outerwear/patterns identical; differences = those vocabulary
words, 1 hoodie dropped (G014), coat added (G035), Sweatshirts added (G027), 6 colour lists slightly wider
(Rust for the red shirts, Multi, Grey/Black).
The two open questions (kids' products; two-garment outlines) were answered by the user on 2026-12-15 (see the top of
"Phase 6").
Note: on the tuning dry run with this draft, automatic both@5 of `full` is 0.373; the 0.351 in step 4 was with the old
tuning labels (rechecked 2026-12-15: 0.351 with the old labels; the draft's colour lists are wider).

### Step 6 done (2026-12-15): judging page + draft reference labels for the 32 TEST frames
- `prepare --frames eval/eval_frames.txt --out eval/retrieval_test` (~3 min): **42 garments**, 819 unique
  garment+product pairs + 202 cards in the 10 repeats = 1,021 cards on 52 pages (fewer than the ~65 garments
  guessed). judge.html 6.8 MB. Its console output went to a scratch log; I only read the lines without app results
  (no skip count, nothing per frame). Page checked without displaying it: data = only garment ids, frame/crop
  images, product photos + names (no setting names, scores, descriptions); all products present; the new guide
  text is in it. The JS is unchanged since the step 4 browser tests.
- `eval/retrieval_test/labels_draft.csv` (42 rows): drafted by eye from label_sheet_*.jpg + the original frames,
  **blind**: from garments.csv I read only garment_id, frame_name, garment and the detector's group (needed: CLIP
  type words must belong to the group, and a group mismatch = wrong detection). Not read: status, skip reason,
  detector label, descriptions, scores, lists.csv. Label check OK. Review sheets: label_review_1..5.jpg (notes now
  wrap onto 2 lines instead of being cut at 85 characters).
- Judgment calls to review: G021 = wrong_detection (lower half of the old man's long coat, detected as a skirt);
  the dreadlocked scientist's white garment = "lab coat", outerwear unsure (could be a shirt); the man with glasses
  wears a hooded anorak under purple hologram light, so its colour list is wide (White/Grey/Lavender/Purple/Mauve);
  the old man's plaid garment (G006/G023/G041) = plaid shirt/coat, outerwear unsure; the patchwork coat allows
  plain|plaid; outlines that also cover something else are described in the note (G002/G031/G039 green console,
  G034 the gun, G038 the rope, G025 part of the tee) but I did not decide flags: that is the judge's call.
- Same characters across shots share one label definition (red leather jacket x9, 2 of them back views with a wider
  colour list; military jacket x5, lab coat x3,
  anorak x5, patchwork coat x3, black fur-collar jacket x4), so the labels are consistent across shots.
- **User review (2026-12-17) -> `eval/retrieval_test/labels.csv`** (the draft is kept; 7 rows differ): G002, G034,
  G039 = wrong_detection (outline mostly the green console / about half the white gun / head + console about as
  much as the anorak); patchwork coat G007/G011/G015 colours trimmed to Brown|Olive|Khaki|Coffee Brown|Multi;
  G027 kept: I checked the dark right part of its outline against the original frame: it is the shadowed right
  side of his own jacket (leather lapel, dark red knitted trim); the woman's olive jacket only touches the outline's
  edge. Everything else unchanged. Wrong detections now: G002, G021, G034, G039. Label check OK.
  "wrong_detection" only removes a garment from the description scores; the retrieval scores use the judge's flags,
  so the user should flag those outlines on the judging page too (consistent with the half/half rule).

### Step 7 done (2026-12-17): judging + scoring on the TEST frames (these are the evaluation results)
- Judgments: `eval/retrieval_test/judgments_retrieval_test.csv` (copied unchanged from Downloads). Checked complete:
  52/52 pages, 1,021 rows, every page's products match judging_items.csv, flags constant per page, 10 repeats.
  The user flagged G001, G002, G031 (labels.csv says wrong detection: G002, G021, G034, G039). Kept as judged
  (flags were made blind; changing them after seeing results would be post hoc). Sensitivity: also dropping the
  labelled wrong detections (33 garments) gives full P@5 0.103 and the same ranking of settings.
- App statuses on the 42 test garments: 18 shown, 19 no good match, 5 skipped. Retrieval scored on the 35 searched,
  unflagged garments. `score` -> reports/figures/: retrieval_settings.csv/.png, retrieval_per_garment.csv,
  retrieval_trim_subset.csv, cutoff_check.csv/.png, description_accuracy.csv, description_per_garment.csv,
  retrieval_summary.txt; plus (new in `score`, made for this run from retrieval_per_garment.csv without re-running
  everything) cutoff_shown_vs_hidden.csv + cutoff_scatter.png.
| setting | P@5 | good list | hit@5 | P@5 vs full (95% CI) | better/worse/same | sign p |
|---|---|---|---|---|---|---|
| full | 0.097 | 0.029 | 0.343 | | | |
| no_bg_removal | 0.097 | 0.057 | 0.314 | 0.000 [-0.057, 0.071] | 7/7/21 | 1.00 |
| no_trimming | 0.086 | 0.057 | 0.257 | -0.011 [-0.041, 0.032] | 2/5/28 | 0.45 |
| no_group_filter | 0.051 | 0.029 | 0.200 | -0.046 [-0.088, -0.013] | 1/8/26 | 0.039 |
| no_kids_filter | 0.034 | 0.029 | 0.114 | -0.063 [-0.100, -0.032] | 0/10/25 | 0.002 |
| image_only | 0.051 | 0.029 | 0.143 | -0.046 [-0.106, 0.006] | 3/10/22 | 0.092 |
- Only 1 good list (>= 3/5) of 35 for the full system, so the good-list rate says little; P@5 and hit@5 carry it.
  Low overall: most searched test garments are outerwear (26 of the 35 are tops labelled outerwear yes) while the
  catalog has ~300 outerwear items among 17.6k (mostly T-shirts/shirts/kurtas, 60x80 photos).
- Group and kids filters can only help by construction when the detector's group is right (unfiltered in-group /
  adult hits are a prefix of the filtered list); the one garment where no_group_filter won is G021 (coat bottom
  detected as a skirt). Trimming changed only 8 masks (full 0.10 vs no_trimming 0.05 P@5 on those, n.s.).
- Cutoff 0.70: hides 18 lists (0 good) and shows 17 (1 good), but the hidden lists held about as much relevant
  content (8 vs 9 relevant products, hit@5 0.39 vs 0.29); rank correlation score vs relevant count -0.08. The
  tuning-frame pattern (everything below 0.70 bad) does not carry over as a quality signal.
- Skipped: "too small" dropped G023 (4/5 relevant, the only other good list) and G042 (2/5); "not worn by a
  person" dropped G002 and G034, exactly the two outlines the user labelled mostly console / half gun.
- Self-agreement (10 repeats, 202 product labels): 97.5% identical, Cohen's kappa 0.77; flags 10/10 identical.
- Descriptions (35 real searched garments, labels.csv): type 24/35 (0.69), colour 27/35 (0.77), pattern 23/35
  (0.66), whole 16/35 (0.46). All 12 pattern errors are "printed"/"floral" on plain garments (hologram overlays,
  harness gear, knitted trim); type errors mostly the red leather jacket called coat/blouse/t-shirt. Outerwear: CLIP
  22/26 vs detector 5/26, but every clear-answer top is outerwear, so this measures jacket recall only.
- Automatic both@5 (kids not relevant): full 0.154, no_bg 0.154, no_trim 0.154, no_group 0.086, no_kids 0.086,
  image_only 0.040; agrees with the human labels on 94.3% of 650 pairs (more lenient than the judge).

## Poster (2026-12-17, for the 3-minute presentation on 2026-12-18)
User spec: one landscape letter page (11 x 8.5 in), PDF + editable HTML/CSS, ~70% visuals, short bullets only,
real numbers only, fresh demo screenshot with the current control bar, box crop vs cut-out vs trimmed, one good
result + one honest failure, results (detection AP50, retrieval per setting, speed, descriptions), limitations,
credits + QR to the repo, and a 3-minute talk script. Preview shown to the user before committing.
- Layout (1056 x 816 CSS px): header; Problem + 6-step pipeline band; 3 columns (demo screenshot + trimming
  comparison | good/failure examples + description numbers | retrieval, detection, speed charts); limitations +
  credits + QR. **"How it uses CV" is merged into the pipeline: each step's caption names its CV method** (saves a
  section; the user's six CV items are all there).
- Charts are SVG sized to their slot (CHART_SIZES in make_poster_figures.py, px / 96) so they show 1:1; legends are in
  the HTML next to each heading (matplotlib legends covered bars). Detection = horizontal paired bars with one
  "box / mask" label per row (two labels collided). Description accuracy = four big numbers instead of a chart.
- Demo screenshot: warm run of the live app at 301 s (G025 navy jacket selected, "2 garments found in 0.82 s");
  the first try after idle said 4.03 s (RAM paging) and was retaken. Taken with a scratch CDP script (not committed);
  its 5 products are the same as lists.csv for G025. The CSS crops the browser scrollbar.
- Examples: G025 (301 s, "navy blue jacket", 3/5 judged relevant) and G016 (215 s red leather jacket, "maroon
  floral blouse", 0/5, image score 0.80 so the cutoff showed it). **Checked before writing the caption: G016
  image_only was also 0/5 (T-shirts + Hanes hub), so the text is NOT what caused the failure**; the caption says
  "knitted trim likely read as floral; image-only search also 0/5". Trimming example: 203 s #2 (G011), 10.1% of
  the mask removed (the neighbour's hand).
- QR made with OpenCV's QRCodeEncoder (no new package) and decoded again from the asset, the preview and the PDF
  rendered at 300 dpi. The PDF was rasterized for checking with pypdfium2 installed into the scratchpad only (not a
  project dependency).
- Talk script: ~450 spoken words, every number in the talk is on the poster; Q&A notes at the end use
  reports/figures/retrieval_summary.txt.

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
  (committed f4ed3da, pushed)
- [ ] Phase 6: evaluation scripts + figures. Part 1 (committed + pushed 2026-12-14): test-frame candidates (not frozen),
  Fashionpedia detection eval, latency benchmark, judging tool + scoring tested on tuning frames, label check.
  Part 2 (2026-12-15): user decisions, 32 test frames frozen, judging page + draft labels for the test frames.
  Labels reviewed by the user, judging done, scored (2026-12-17, step 7; committed e34c8e1, pushed).
  Poster + talk script (2026-12-17, committed e305b6f, pushed). Report: first full draft (2026-12-17), waiting
  for the user's review.

## Next steps (start here in a new session)
State on 2026-12-17: Phases 1-5 + demo fixes + Phase 6 (incl. judged results, e34c8e1) committed and pushed.
Poster + talk script in reports/poster/ (e305b6f, pushed).
Same rules as always: one step at a time, show results, wait for the user's yes before committing.
Judging is finished, so the "no pipeline results on the test frames" rule no longer applies. Never re-judge or
change flags/labels after seeing results.
To see the demo: `.\.venv\Scripts\python.exe -m scripts.run_demo` (port 8000 must be free).

### 1. Next
1. Report: first full draft written 2026-12-17 as a Claude Doc on claude.ai (private to the user, titled
   "PauseShop: Identifying Outfits in a Paused Video Frame"; not in the repo). Sections: abstract, intro, related
   work, method, data, evaluation protocol, results (Tables 1-5, Figures 1-6), discussion + limitations,
   conclusion, references. Every number checked against reports/figures/. References checked against the
   official proceedings/journal pages on 2026-12-17 (two related-work sentences reworded to match the papers'
   abstracts; pages + links added). PDF copy (doc rev 35, 19 pages):
   reports/report/PauseShop_report.pdf, from the doc's PDF export (base64 decoded by a script). The export prints a
   LaTeX code block as raw TeX, so the fusion formula is plain text in the doc. After editing the doc, export again
   to a new file name (never overwrite).
   **Two reference errors remain in the Claude Doc / PauseShop_report.pdf** (found 2026-12-17 while making the IEEE
   version; fixed only there): DeepFashion2's CVPR 2019 paper has 5 authors (Ge, Zhang, Wang, Tang, Luo; L. Wu is
   only on the arXiv preprint, so the earlier "fix" that added him was wrong); FAISS is IEEE Trans. Big Data
   vol. 7 no. 3, **2021** (2019 = online date).
2. **IEEE version (2026-12-17, user-required format):** reports/report/ieee/ (see Layout). Built from the PDF
   (unchanged since 7b1165d) with the official template, `\documentclass[conference]{IEEEtran}` + IEEEtran.bst;
   MiKTeX pdflatex/bibtex/pdflatex/pdflatex, no errors, no overfull boxes, all fonts embedded. Abstract one
   paragraph, 199 words (wc). Changes vs the doc: added YOLO (CVPR 2016) and Mask R-CNN (ICCV 2017) refs (both
   checked on CVF), Dress Like a Star labelled ICCV 2017 Workshops in text + reference, page numbers for every
   proceedings paper (from the printed CVF PDFs / Springer), the two fixes above; a "Context from prior work (not
   directly comparable)" subsection (prose only, never in a table with our results): DeepFashion2 Match R-CNN
   top-20 < 0.7 with GT boxes, Mask R-CNN box AP 0.667 / mask AP 0.674 on DF2 val; Where to Buy It dresses top-10
   33.5% / top-1 15.6% (all read from the official PDFs); a description-accuracy table; method details for
   reproducibility (full vocab, catalog filters, class->group mapping, package versions). The reference-label
   sentence now says the drafter saw each garment's detected group (CLAUDE.md step 6), not "no pipeline output".
   Figures 1 (TikZ, in main.tex), 4 and 5 (scripts/make_report_figures.py) are redrawn; Fig. 3 uses
   demo_screenshot_cropped.jpg (scrollbar cut off at x = 1980). Open: the course's format/length rules (unknown).
3. **Demo video + submission (2026-12-18):** silent demo recorded with headless Chrome (scratch CDP script, not
   committed; pauses were slow, 4-17 s, because of RAM pressure during recording), sped up 2x with a "2x speed"
   label: outputs/demo_video/PauseShop_demo_2x.mp4 (git-ignored), on YouTube: https://youtu.be/NSagh9SATNE.
   README.md has a "Submission info" section (name, solo, project description, video URL, data links; the
   description was written by me from the project, the user may swap in the check-in text). Gradescope upload:
   the IEEE PDF, outputs/submission/PauseShop_code.zip (README, requirements, pauseshop/, frontend/, scripts/),
   README.md.

### 3. Demo issues still open (not planned as fixes)
Weak results that pass the cutoff (190 s blurry back view -> green T-shirt + Hanes hub; 570 s cargo pants -> grey
yoga pants); RAM paging on the 7.8 GB laptop (warm-up on page load + play; close heavy apps before presenting);
720/730 s outfit labelled "long sleeved dress" (jacket + trousers as one garment).
