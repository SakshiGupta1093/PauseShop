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
# lies inside that person's mask. Below that we leave the garment mask untouched.
MIN_PERSON_OVERLAP = 0.5

CROP_PADDING = 0.05                      # margin around each crop, as a fraction of the box size
CROP_BACKGROUND_BGR = (255, 255, 255)    # white, like the catalog's product photos
