"""
The whole PauseShop pipeline in one place: a paused frame in, one result per garment out.

    frame
      -> (a) detect + segment clothing                       detection.ClothingDetector
      -> (b) segment people, trim masks, cut garments out     detection.PersonSegmenter, garments.extract_garments
      -> (c) CLIP image embedding + zero-shot description     embeddings.ClipEmbedder, describe.GarmentDescriber
      -> (d) catalog search (image + description text)        catalog.CatalogSearch
      -> (e) Google Shopping link                             (part of the description)

Used by the web server (api.py) and scripts/search_similar.py. All models are loaded
once, when PauseShopPipeline is created; analyze() is then called for every pause.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from pauseshop import config
from pauseshop.catalog import CatalogSearch, fuse_query, is_good_match
from pauseshop.describe import Description, GarmentDescriber
from pauseshop.detection import ClothingDetector, PersonSegmenter
from pauseshop.embeddings import ClipEmbedder, bgr_to_pil
from pauseshop.garments import GarmentCrop, extract_garments


@dataclass
class GarmentResult:
    """Everything we know about one garment in the frame."""
    garment: GarmentCrop                # detection (label, box, mask), cut-out, size, skip_reason
    group: str                          # coarse group: top / trousers / shorts / skirt / dress
    status: str                         # "shown", "no_good_match" or "skipped"
    description: Description | None = None   # None for skipped garments
    best_image_score: float | None = None    # image-only similarity of the closest product photo
    products: list[dict] = field(default_factory=list)  # top-k products, best first


class PauseShopPipeline:
    """Loads every model once; analyze() then handles one paused frame."""

    def __init__(self):
        self.detector = ClothingDetector()
        self.person_segmenter = PersonSegmenter()
        self.embedder = ClipEmbedder()
        self.describer = GarmentDescriber(self.embedder)
        self.searcher = CatalogSearch()

    def analyze(self, frame_bgr: np.ndarray) -> tuple[list[GarmentResult], dict]:
        """
        Run the pipeline on one frame (BGR image).
        Returns one GarmentResult per detected garment, and the time each step took (seconds):
            detection, person_segmentation, cutouts, clip_embedding (CLIP image embeddings),
            description (zero-shot type/colour/pattern + text embedding of the description),
            search, total
        """
        timings = {}
        start = time.perf_counter()

        # (a): find the garments.
        detections = self.detector.detect(frame_bgr)
        timings["detection"] = time.perf_counter() - start

        # (b): segment the people (needed to trim garment masks and to check that someone
        # wears each garment), then cut each garment out.
        step = time.perf_counter()
        needs_people = config.TRIM_MASKS_TO_PERSON or config.REQUIRE_WEARER
        person_masks = self.person_segmenter.segment(frame_bgr) if needs_people else None
        timings["person_segmentation"] = time.perf_counter() - step

        step = time.perf_counter()
        garments = extract_garments(frame_bgr, detections, person_masks)
        timings["cutouts"] = time.perf_counter() - step

        results = [GarmentResult(garment=g, group=config.DETECTOR_CLASS_TO_GROUP[g.detection.label],
                                 status="skipped") for g in garments]
        to_search = [r for r in results if r.garment.skip_reason is None]

        # (c): one CLIP call for all garment crops of the frame (faster than one call each),
        # then describe each garment from its image embedding.
        step = time.perf_counter()
        if to_search:
            image_embeddings = self.embedder.embed_images([bgr_to_pil(r.garment.cutout) for r in to_search])
        timings["clip_embedding"] = time.perf_counter() - step

        step = time.perf_counter()
        if to_search:
            for result, embedding in zip(to_search, image_embeddings):
                result.description = self.describer.describe(embedding[None, :], result.group)
            if config.FUSE_TEXT_WITH_IMAGE:
                text_embeddings = self.describer.embed_phrases([r.description.text for r in to_search])
        timings["description"] = time.perf_counter() - step

        # (d): search the catalog for each garment.
        step = time.perf_counter()
        for i, result in enumerate(to_search):
            image_embedding = image_embeddings[i][None, :]
            if config.FUSE_TEXT_WITH_IMAGE:
                query = fuse_query(image_embedding, text_embeddings[i][None, :], config.TEXT_WEIGHT)
            else:
                query = image_embedding
            result.products = self.searcher.search(query, group=result.group)
            # The "no good match" cutoff is checked on the image-only score it was tuned on.
            result.best_image_score = self.searcher.best_image_score(image_embedding, result.group)
            result.status = "shown" if is_good_match(result.best_image_score) else "no_good_match"
        timings["search"] = time.perf_counter() - step

        timings["total"] = time.perf_counter() - start
        return results, timings
