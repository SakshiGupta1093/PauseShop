"""
Pipeline step (b): background removal and garment crops.

Input:  the frame, the Detections from detection.py, and (optionally) person masks.
Output: one GarmentCrop per garment, holding
    - cutout:   the garment alone on a white background, cropped to its box
    - box_crop: the same rectangle WITHOUT background removal
                (the baseline we compare against in Phase 6)

For each garment:
    1. find the person wearing it (the person whose mask contains most of the garment), then
       (optional, config.TRIM_MASKS_TO_PERSON) remove the parts of the garment mask that
       belong to other people, so a mask cannot spill onto a neighbor
    2. paint every pixel outside the mask white
    3. crop to the garment's box, plus a small margin
    4. check the garment is worth searching: worn by a person (optional, config.REQUIRE_WEARER),
       big enough and not too fragmented. If not, it gets a skip_reason (it is kept, so it
       can be logged and counted)

Why white? The catalog photos show each product on a plain white background.
Making our query crops look the same should help CLIP compare the garment itself,
not the street or room behind it. Phase 6 measures whether this actually helps.
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from pauseshop import config
from pauseshop.detection import Detection


@dataclass
class GarmentCrop:
    """One garment, ready for description and visual search."""
    detection: Detection        # label, confidence, box and mask (after trimming, if on)
    person_index: int | None    # which person wears it (index into person masks), None if nobody / unknown
    worn_share: float | None    # share of the garment mask inside the best-matching person's mask
                                # (0.9 = 90%); None if people were not segmented
    cutout: np.ndarray          # garment on a white background, cropped (BGR)
    box_crop: np.ndarray        # same rectangle with the original background (BGR)
    area_fraction: float        # mask area / frame area (0.05 = the garment covers 5% of the frame)
    pieces: int                 # number of separate mask pieces (specks ignored)
    skip_reason: str | None     # why this garment is not searched, or None if it is fine


# ---------------------------------------------------------------------------
# Step 1: find the person wearing each garment, and (optionally) trim the mask to them
# ---------------------------------------------------------------------------

def find_wearer(garment_mask: np.ndarray, person_masks: list[np.ndarray],
                min_overlap: float = config.MIN_PERSON_OVERLAP) -> tuple[int | None, float]:
    """
    Find the person wearing this garment. Returns two values:
        - the index of the person whose mask contains most of the garment, or None if
          even that person contains less than `min_overlap` of it (nobody wears it)
        - the share of the garment inside that person's mask (0.0 if there are no people)
    """
    garment_area = garment_mask.sum()
    if garment_area == 0 or len(person_masks) == 0:
        return None, 0.0

    # For each person: what fraction of the garment's pixels lie inside their mask?
    overlaps = [np.logical_and(garment_mask, person).sum() / garment_area for person in person_masks]
    best = int(np.argmax(overlaps))
    share = float(overlaps[best])
    return (best if share >= min_overlap else None), share


def box_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Tightest (x1, y1, x2, y2) box around the True pixels of a mask."""
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def trim_to_wearer(detection: Detection, wearer: int, person_masks: list[np.ndarray]) -> Detection:
    """
    Remove the parts of a garment mask that belong to someone other than its wearer
    (`wearer` = index of the wearer's mask in person_masks, from find_wearer).

    We only remove pixels that clearly belong to ANOTHER person (inside another
    person's mask and not the wearer's). We do NOT simply keep "garment AND wearer",
    because person masks are imperfect: where the wearer's mask falls short (e.g.
    behind a railing) that would cut real garment pixels away. In tests it removed
    14% of a correctly segmented jacket.
    """
    # Pixels covered by any other person...
    other_people = np.zeros_like(detection.mask)
    for i, person in enumerate(person_masks):
        if i != wearer:
            other_people |= person
    # ...but not by the wearer (where two people overlap, the wearer keeps the pixel).
    belongs_to_someone_else = other_people & ~person_masks[wearer]

    trimmed_mask = detection.mask & ~belongs_to_someone_else
    # Shrink the box to the trimmed mask, so the clickable box in the UI matches the garment.
    return replace(detection, mask=trimmed_mask, box=box_from_mask(trimmed_mask))


# ---------------------------------------------------------------------------
# Steps 2 + 3: background removal and cropping
# ---------------------------------------------------------------------------

def cut_out(image_bgr: np.ndarray, detection: Detection,
            padding: float = config.CROP_PADDING,
            background: tuple[int, int, int] = config.CROP_BACKGROUND_BGR) -> tuple[np.ndarray, np.ndarray]:
    """
    Crop the garment's box (plus a margin) and return two versions:
        cutout   - pixels outside the garment mask painted with `background`
        box_crop - the plain rectangle, original background left in
    """
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = detection.box

    # Grow the box by a small margin on each side, without leaving the image.
    pad_x = int((x2 - x1) * padding)
    pad_y = int((y2 - y1) * padding)
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)

    box_crop = image_bgr[y1:y2, x1:x2].copy()
    mask_crop = detection.mask[y1:y2, x1:x2]

    cutout = np.empty_like(box_crop)
    cutout[:] = background                    # start from a plain white canvas
    cutout[mask_crop] = box_crop[mask_crop]   # copy over only the garment's pixels
    return cutout, box_crop


# ---------------------------------------------------------------------------
# Step 4: is this garment worth searching?
# ---------------------------------------------------------------------------

def count_pieces(mask: np.ndarray, min_share: float = config.MIN_PIECE_SHARE) -> int:
    """
    Number of separate pieces in a mask (connected regions of True pixels).
    Specks smaller than `min_share` of the whole mask are not counted.
    """
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    piece_sizes = stats[1:, cv2.CC_STAT_AREA]  # row 0 describes the background, so skip it
    return int((piece_sizes >= min_share * piece_sizes.sum()).sum())


def find_skip_reason(area_fraction: float, pieces: int, worn_share: float | None = None) -> str | None:
    """
    Return why a garment should not be searched, or None if it is fine.
    worn_share: share of the garment inside a person (from find_wearer); None = don't check.
    """
    if worn_share is not None and worn_share < config.MIN_PERSON_OVERLAP:
        # Probably not clothing at all: a robot, a newspaper, a pattern on a wall.
        return (f"not worn by a person ({100 * worn_share:.0f}% inside a person "
                f"< {100 * config.MIN_PERSON_OVERLAP:.0f}%)")
    if area_fraction < config.MIN_GARMENT_AREA:
        return f"too small ({100 * area_fraction:.1f}% of frame < {100 * config.MIN_GARMENT_AREA:.1f}%)"
    if config.MAX_GARMENT_PIECES is not None and pieces > config.MAX_GARMENT_PIECES:
        return f"too fragmented ({pieces} pieces > {config.MAX_GARMENT_PIECES})"
    return None


def extract_garments(image_bgr: np.ndarray, detections: list[Detection],
                     person_masks: list[np.ndarray] | None = None,
                     trim_to_person: bool = config.TRIM_MASKS_TO_PERSON,
                     require_wearer: bool = config.REQUIRE_WEARER) -> list[GarmentCrop]:
    """
    Phase 2 entry point: turn the detector's output into clean garment crops.

    person_masks (from PersonSegmenter) are needed by both person switches:
        trim_to_person - remove the parts of each garment mask that belong to someone else
        require_wearer - skip garments that no person wears
    Without person masks (None), neither happens.
    Every detection comes back as a GarmentCrop; check `skip_reason` before searching it.
    """
    frame_area = image_bgr.shape[0] * image_bgr.shape[1]
    garments = []
    for detection in detections:
        wearer, worn_share = None, None
        if person_masks is not None:
            wearer, worn_share = find_wearer(detection.mask, person_masks)
            if trim_to_person and wearer is not None:
                detection = trim_to_wearer(detection, wearer, person_masks)
        cutout, box_crop = cut_out(image_bgr, detection)

        # Judge the final (trimmed) mask.
        area_fraction = float(detection.mask.sum()) / frame_area
        pieces = count_pieces(detection.mask)
        skip_reason = find_skip_reason(area_fraction, pieces, worn_share if require_wearer else None)

        garments.append(GarmentCrop(
            detection=detection, person_index=wearer, worn_share=worn_share,
            cutout=cutout, box_crop=box_crop,
            area_fraction=area_fraction, pieces=pieces, skip_reason=skip_reason,
        ))
    return garments
