"""
Central configuration for PauseShop.

Every path, model name and threshold lives here, so the rest of the code never
hard-codes them. Paths are built from the repository root, so the project works
wherever it is cloned.
"""
from pathlib import Path

# The repository root is the folder that contains this "pauseshop" package.
ROOT_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Folders. Everything below except the code is git-ignored (see .gitignore).
# ---------------------------------------------------------------------------
MODELS_DIR = ROOT_DIR / "models"            # downloaded model weights (.pt)
DATA_DIR = ROOT_DIR / "data"                # datasets, videos, test images
TEST_IMAGES_DIR = DATA_DIR / "test_images"  # single images for quick tests
VIDEOS_DIR = DATA_DIR / "videos"            # demo videos (added by hand)
OUTPUTS_DIR = ROOT_DIR / "outputs"          # debug images written by scripts

# ---------------------------------------------------------------------------
# Phase 1: clothing detector
# A YOLOv8-small *segmentation* model trained on DeepFashion2 (13 clothing
# classes), published in the Hugging Face repo "Bingsu/adetailer".
# We use the pretrained weights as-is: no training.
# ---------------------------------------------------------------------------
DETECTOR_HF_REPO = "Bingsu/adetailer"
DETECTOR_FILENAME = "deepfashion2_yolov8s-seg.pt"
DETECTOR_WEIGHTS = MODELS_DIR / DETECTOR_FILENAME

DETECTION_CONFIDENCE = 0.25  # drop detections the model is less sure about than this
                             # (0.35 missed real jackets in the test images; 0.25 is YOLO's default)
DETECTION_IOU = 0.5          # overlap threshold for non-maximum suppression (NMS)
DETECTION_AGNOSTIC_NMS = True  # NMS across classes: one label per garment. Without this the same
                               # jacket can come back twice, as "long sleeved shirt" AND "outwear".
DETECTION_IMAGE_SIZE = 640   # YOLO input size in pixels (the size it was trained at)

# ---------------------------------------------------------------------------
# Phase 2: person segmentation + garment cut-outs (background removal)
# ---------------------------------------------------------------------------
# ON/OFF switch for the report comparison:
#   True  -> find the person wearing each garment and remove the parts of the
#            garment mask that belong to someone else (e.g. a jacket mask that
#            spills onto the person standing next to the wearer)
#   False -> use the clothing detector's masks as they are
TRIM_MASKS_TO_PERSON = True

# Person segmentation model: YOLOv8-small seg, from the same HF repo as the clothing detector.
PERSON_FILENAME = "person_yolov8s-seg.pt"
PERSON_WEIGHTS = MODELS_DIR / PERSON_FILENAME
PERSON_CONFIDENCE = 0.30     # minimum confidence for a person detection

# A garment counts as "worn by" a person when at least this fraction of its mask
# lies inside that person's mask. Below that we leave the garment mask untouched
# (and skip the garment if REQUIRE_WEARER is on).
MIN_PERSON_OVERLAP = 0.5

# ON/OFF switch: skip garments that nobody wears.
#   True  -> a garment must lie mostly inside one person's mask (MIN_PERSON_OVERLAP), otherwise
#            it is skipped as "not worn by a person" and not drawn in the player. This removes
#            detections on things that only look like clothes: robots, a newspaper on a lap.
#   False -> keep every detection (Phase 1-5 behaviour)
# Checked on the 40 tuning garments: every one lies at least 76% inside a person, so none is lost.
# On the other 10 s Tears of Steel frames it skipped 5 of 23 detections: robots at 300, 500 and
# 612 s, a newspaper at 80 s, and a "shirt" mask at 540 s that was mostly background (21% on the man).
REQUIRE_WEARER = True

CROP_PADDING = 0.05                      # margin around each crop, as a fraction of the box size
CROP_BACKGROUND_BGR = (255, 255, 255)    # white, like the catalog's product photos

# Skip garments that are too small or too fragmented to search well. Skipped garments
# are still logged with the reason (counted in the report), but not searched.
# Chosen from 40 garments in 19 frames (see CLAUDE.md, "Phase 3 fixes"):
#   - below 1.5% of the frame: the 2 garments there were both bad (one was a mis-detection);
#     the next smallest (1.95%) gave good results, so we don't go higher.
#   - pieces: open jackets are naturally 2 pieces (left and right halves), and a limit of 1
#     would have skipped 2 good results, so we only skip 3 or more pieces.
MIN_GARMENT_AREA = 0.015     # minimum mask area as a fraction of the frame (0.015 = 1.5%); 0 disables
MAX_GARMENT_PIECES = 2       # maximum number of separate mask pieces; None disables
MIN_PIECE_SHARE = 0.05       # when counting pieces, ignore specks smaller than 5% of the garment's mask

# ---------------------------------------------------------------------------
# Phase 3: product catalog, CLIP embeddings, FAISS index
# ---------------------------------------------------------------------------
CATALOG_KAGGLE_DATASET = "paramaggarwal/fashion-product-images-small"
CATALOG_DIR = DATA_DIR / "catalog"
CATALOG_CSV = CATALOG_DIR / "styles.csv"      # one row per product: name, type, colour, ...
CATALOG_IMAGES_DIR = CATALOG_DIR / "images"   # <product id>.jpg (60x80 px photos on white)

# Keep only the kinds of clothing the DeepFashion2 detector can find: tops, bottoms, dresses.
# (The catalog also has shoes, bags, watches, innerwear, ... which we never detect.)
CATALOG_SUBCATEGORIES = ["Topwear", "Bottomwear", "Dress"]
# Items filed under those sub-categories that still aren't garments the detector finds.
CATALOG_EXCLUDED_ARTICLE_TYPES = ["Dupatta", "Suspenders", "Belts", "Stockings", "Tights", "Swimwear"]

# CLIP model (open_clip). ViT-B/32 with the original OpenAI weights: the classic CLIP,
# small enough to run comfortably on a CPU. Weights are cached in models/clip/.
# "-quickgelu": OpenAI trained CLIP with the QuickGELU activation, so the model
# definition must use it too (plain "ViT-B-32" gives slightly wrong embeddings).
CLIP_MODEL_NAME = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"
CLIP_CACHE_DIR = MODELS_DIR / "clip"
EMBED_BATCH_SIZE = 64          # catalog images embedded per CLIP forward pass

# Saved search index (built once by scripts/build_index.py).
INDEX_DIR = DATA_DIR / "index"
INDEX_FILE = INDEX_DIR / "catalog.faiss"                  # FAISS index of product embeddings
INDEX_PRODUCTS_CSV = INDEX_DIR / "catalog_products.csv"   # row i of this table = vector i of the index
INDEX_EMBEDDINGS = INDEX_DIR / "catalog_embeddings.npy"   # raw embeddings (handy for evaluation)
SEARCH_TOP_K = 5               # products shown per garment

# "No good match" cutoff on the best product's similarity: below it, we say "no close
# match" instead of showing poor products. None disables.
# From 38 judged garments in 19 frames: every result list whose top score was below 0.70
# was bad (13 of 25 bad lists) and no good list scored below 0.707. Above 0.70, good and
# bad overlap (bad lists reached 0.79), so this removes about half the bad lists, not all.
NO_GOOD_MATCH_SCORE = 0.70

# Garment-group filter. ON/OFF switch for the report comparison:
#   True  -> only return products of the same coarse group as the detected garment
#            (a jacket can match any top, but never shorts or jeans)
#   False -> search the whole catalog
# Without it, 4 of 5 test queries returned products from the wrong group
# (e.g. black shorts for a black jacket), because CLIP compares overall color/shape.
FILTER_SEARCH_BY_GARMENT_GROUP = True

# Kidswear filter. ON/OFF switch for the report comparison:
#   True  -> never return children's clothing (the demo videos show adults only)
#   False -> search adult and kids' items alike
# Applied when the index is loaded (no rebuild needed). Without it, one kids' T-shirt
# showed up in 7 of 13 test result lists.
EXCLUDE_KIDSWEAR = True

# Detector class -> coarse group. All six upper-body classes form one "top" group,
# because the detector often mixes up shirts and jackets (see Phase 1 notes).
DETECTOR_CLASS_TO_GROUP = {
    "short sleeved shirt": "top",
    "long sleeved shirt": "top",
    "short sleeved outwear": "top",
    "long sleeved outwear": "top",
    "vest": "top",
    "sling": "top",
    "shorts": "shorts",
    "trousers": "trousers",
    "skirt": "skirt",
    "short sleeved dress": "dress",
    "long sleeved dress": "dress",
    "vest dress": "dress",
    "sling dress": "dress",
}

# ---------------------------------------------------------------------------
# Phase 4: zero-shot description + text/image search
# ---------------------------------------------------------------------------
# Text+image search. ON/OFF switch for the report comparison:
#   True  -> search with a mix of the garment's image embedding and the CLIP text
#            embedding of its description ("navy blue jacket"):
#                query = (1 - TEXT_WEIGHT) * image + TEXT_WEIGHT * text   (then normalized)
#            Products are then ranked by the same mix of image similarity and text similarity.
#   False -> search with the image embedding only (Phase 3 behaviour)
FUSE_TEXT_WITH_IMAGE = True
# 0 = image only, 1 = text only. Chosen on the 38 tuning garments (scripts/compare_text_weights.py,
# eval/text_weight_comparison.csv): share of top-5 products with the right type AND colour
# went 0.19 (image only) -> 0.35 at 0.4, the best weight (0.3: 0.33, 0.5: 0.32; text only: 0.28).
# The image-only "hub" T-shirt (Hanes black 3-pack) dropped from 17 of 38 lists to 6.
TEXT_WEIGHT = 0.4

GOOGLE_SHOPPING_URL = "https://www.google.com/search?tbm=shop&q="   # + the description, URL-encoded

# ---------------------------------------------------------------------------
# Phase 5: web demo (FastAPI backend + plain HTML/JS frontend)
# ---------------------------------------------------------------------------
FRONTEND_DIR = ROOT_DIR / "frontend"
SERVER_HOST = "127.0.0.1"      # local only
SERVER_PORT = 8000
# Video files the browser can play. Others (e.g. .mov with MP3 audio) are listed as
# "needs conversion": run scripts/convert_video.py to make an .mp4.
BROWSER_VIDEO_EXTENSIONS = [".mp4", ".webm"]
OTHER_VIDEO_EXTENSIONS = [".mov", ".mkv", ".avi", ".m4v"]
# Image used to warm up every model at startup, so the first real pause is not slow.
WARMUP_IMAGE = TEST_IMAGES_DIR / "zidane.jpg"
OUTLINE_SIMPLIFY = 0.004       # garment outlines sent to the browser are simplified to within
                               # 0.4% of their perimeter (fewer points, same shape on screen)
