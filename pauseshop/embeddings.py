"""
CLIP: one model that maps images AND text into the same 512-dimensional space,
where similar things end up close together. We use it twice:
    Phase 3: garment crop vs product photos             -> visual search
    Phase 4: garment crop vs "a photo of a red shirt"   -> zero-shot description

Every embedding is L2-normalized (scaled to length 1). The dot product of two
such vectors is then their cosine similarity: 1 = same direction, 0 = unrelated.
"""
import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

from pauseshop import config


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    """Convert an OpenCV image (BGR array) to a PIL image (RGB), which CLIP's preprocessing expects."""
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def pad_to_square(image: Image.Image, fill: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """
    Pad an image with white so it becomes square, keeping all of it visible.

    CLIP's preprocessing resizes the short side to 224 px and then CENTER-CROPS a
    224x224 square. On a tall image (trousers, or a catalog photo) that would cut
    off the top and bottom. Padding first means nothing gets cut.
    """
    width, height = image.size
    side = max(width, height)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


class ClipEmbedder:
    """Loads CLIP once and turns images or text into normalized embedding vectors."""

    def __init__(self, model_name: str = config.CLIP_MODEL_NAME, pretrained: str = config.CLIP_PRETRAINED):
        # Downloads the weights on first use (into models/clip/), then loads from disk.
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, cache_dir=str(config.CLIP_CACHE_DIR)
        )
        self.model.eval()  # inference mode (no dropout or other training-only behavior)
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @torch.inference_mode()  # no gradients needed: faster and uses less memory
    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return an (N, 512) float32 array: one normalized embedding per image."""
        batch = torch.stack([self.preprocess(pad_to_square(image.convert("RGB"))) for image in images])
        features = self.model.encode_image(batch)
        features = features / features.norm(dim=-1, keepdim=True)  # scale each vector to length 1
        return features.numpy().astype(np.float32)

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return an (N, 512) float32 array: one normalized embedding per text prompt."""
        tokens = self.tokenizer(texts)
        features = self.model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.numpy().astype(np.float32)
