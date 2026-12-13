"""
Pipeline step (a): find every clothing item in a frame and segment it.

Model: YOLOv8-small segmentation, pretrained on DeepFashion2 (13 classes such as
"short sleeved shirt", "trousers", "long sleeved dress"). We use it as-is.

For each garment the detector gives us:
    - a bounding box  (x1, y1, x2, y2) in pixels: used for the clickable box in the UI
    - a class label   (one of the 13 DeepFashion2 categories)
    - a confidence    (0..1)
    - a binary mask   (True where a pixel belongs to the garment): used in Phase 2
                       to cut the garment out of its background

This module also has a PersonSegmenter (Phase 2). Its whole-person masks let us
trim a garment mask that spills onto someone standing next to the wearer.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pauseshop import config


@dataclass
class Detection:
    """One clothing item found in the image."""
    label: str                        # human-readable class, e.g. "long sleeved outwear"
    class_id: int                     # index of that class in the model (0..12)
    confidence: float                 # how sure the model is (0..1)
    box: tuple[int, int, int, int]    # (x1, y1, x2, y2) in image pixels
    mask: np.ndarray                  # bool array, same height and width as the image


class ClothingDetector:
    """Wraps the YOLOv8 DeepFashion2 model behind a single detect() call."""

    def __init__(
        self,
        weights_path: Path = config.DETECTOR_WEIGHTS,
        confidence: float = config.DETECTION_CONFIDENCE,
        iou: float = config.DETECTION_IOU,
        image_size: int = config.DETECTION_IMAGE_SIZE,
    ):
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Detector weights not found at {weights_path}.\n"
                "Download them first with:  python -m scripts.download_assets"
            )

        # Load the model once. This is the slow part (~1 s), so the web server
        # will create one ClothingDetector at startup and reuse it for every pause.
        self.model = YOLO(str(weights_path))
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size

        # The model stores class names like "short_sleeved_shirt"; make them readable.
        self.class_names = {
            class_id: name.replace("_", " ") for class_id, name in self.model.names.items()
        }

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        """
        Run detection + segmentation on one image.

        image_bgr: an H x W x 3 uint8 image in OpenCV's BGR channel order
                   (what cv2.imread / cv2.imdecode return).
        Returns one Detection per garment, most confident first.
        """
        results = self.model.predict(
            image_bgr,
            conf=self.confidence,     # confidence threshold
            iou=self.iou,             # NMS threshold: removes duplicate boxes for the same garment
            agnostic_nms=config.DETECTION_AGNOSTIC_NMS,  # compare boxes across classes too, so
                                                         # one garment never gets two labels
            imgsz=self.image_size,    # the image is resized to this for the network
            retina_masks=True,        # return masks at the ORIGINAL image resolution
            device="cpu",
            verbose=False,
        )
        result = results[0]  # we passed a single image, so there is a single result

        # No garments found: YOLO leaves masks empty.
        if result.masks is None:
            return []

        # Move the tensors to NumPy so the rest of the code doesn't need PyTorch.
        boxes = result.boxes.xyxy.cpu().numpy()          # (N, 4) floats
        confidences = result.boxes.conf.cpu().numpy()    # (N,)
        class_ids = result.boxes.cls.cpu().numpy().astype(int)  # (N,)
        # Masks come out as soft values in [0, 1]; threshold at 0.5 to get a binary mask.
        masks = result.masks.data.cpu().numpy() > 0.5    # (N, H, W) booleans

        detections = []
        for box, conf, class_id, mask in zip(boxes, confidences, class_ids, masks):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            detections.append(
                Detection(
                    label=self.class_names[class_id],
                    class_id=int(class_id),
                    confidence=float(conf),
                    box=(x1, y1, x2, y2),
                    mask=mask,
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


class PersonSegmenter:
    """
    Finds every person in the image and returns one mask per person.

    Model: YOLOv8-small segmentation with a single class, "person" (also from
    Bingsu/adetailer). Phase 2 uses these masks to keep each garment mask inside
    the person who wears it.
    """

    def __init__(
        self,
        weights_path: Path = config.PERSON_WEIGHTS,
        confidence: float = config.PERSON_CONFIDENCE,
        image_size: int = config.DETECTION_IMAGE_SIZE,
    ):
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Person model weights not found at {weights_path}.\n"
                "Download them first with:  python -m scripts.download_assets"
            )
        self.model = YOLO(str(weights_path))
        self.confidence = confidence
        self.image_size = image_size

    def segment(self, image_bgr: np.ndarray) -> list[np.ndarray]:
        """Return a list of boolean masks (H x W), one per person found."""
        result = self.model.predict(
            image_bgr,
            conf=self.confidence,
            imgsz=self.image_size,
            retina_masks=True,   # masks at the original image resolution
            device="cpu",
            verbose=False,
        )[0]
        if result.masks is None:
            return []
        return list(result.masks.data.cpu().numpy() > 0.5)


# ---------------------------------------------------------------------------
# Visualization: draw masks, boxes and labels so we can check results by eye.
# ---------------------------------------------------------------------------

# One color per DeepFashion2 class (BGR order, because OpenCV uses BGR).
CLASS_COLORS = [
    (0, 0, 220),      # red
    (0, 140, 255),    # orange
    (0, 170, 0),      # green
    (220, 120, 0),    # blue
    (180, 0, 180),    # purple
    (160, 160, 0),    # teal
    (40, 40, 160),    # brown-red
    (200, 60, 120),   # violet
    (0, 120, 120),    # olive
    (120, 0, 255),    # pink
    (100, 100, 100),  # gray
    (255, 0, 120),    # indigo
    (60, 160, 60),    # light green
]


def draw_detections(image_bgr: np.ndarray, detections: list[Detection], alpha: float = 0.45) -> np.ndarray:
    """Return a copy of the image with each garment's mask tinted, outlined, boxed and labelled."""
    canvas = image_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        color = CLASS_COLORS[det.class_id % len(CLASS_COLORS)]

        # 1) Tint the garment's pixels: blend the class color with the original pixels.
        tinted = alpha * np.array(color) + (1 - alpha) * canvas[det.mask]
        canvas[det.mask] = tinted.astype(np.uint8)

        # 2) Outline the mask so its exact boundary is visible.
        contours, _ = cv2.findContours(
            det.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, color, 2)

        # 3) Bounding box.
        x1, y1, x2, y2 = det.box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # 4) Label with confidence on a filled background above the box
        #    (or just inside it, if the box touches the top of the image).
        text = f"{det.label} {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(text, font, 0.5, 1)
        label_bottom = max(y1, text_h + baseline + 4)
        cv2.rectangle(canvas, (x1, label_bottom - text_h - baseline - 4), (x1 + text_w + 4, label_bottom), color, -1)
        cv2.putText(canvas, text, (x1 + 2, label_bottom - baseline - 2), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas
