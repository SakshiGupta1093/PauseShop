"""
Pipeline steps (c) and (e): describe each garment in words and build a Google Shopping link.

CLIP zero-shot classification: CLIP was never trained on our labels, but it maps images
and text into the same space. So to ask "is this garment black, navy or red?" we embed
a sentence for every option ("a photo of a black top.", "a photo of a navy blue top.", ...)
and pick the sentence whose embedding is closest to the garment's image embedding.

We ask three separate questions and join the answers into a short description:
    type     t-shirt / shirt / jacket / jeans / ...   (only types of the detector's group)
    colour   black / navy blue / red / ...
    pattern  plain / striped / plaid / ...            ("plain" is left out of the text)
    -> "navy blue plaid shirt"  -> Google Shopping search for that text

The type answer also fixes the detector's shirt-vs-jacket confusion: the detector often
calls a jacket "long sleeved shirt", but the detector only decides the coarse group
("top"), and CLIP decides which kind of top it is.
"""
from dataclasses import dataclass
from urllib.parse import quote_plus

import numpy as np

from pauseshop import config
from pauseshop.embeddings import ClipEmbedder

# Garment types CLIP chooses from, for each coarse group (see config.DETECTOR_CLASS_TO_GROUP).
# The value says whether the type is an outer layer (jacket, coat, ...).
# Removed after checking how often each word was right on the 38 tuning garments:
#   "raincoat" (right 1 of 8 times), "denim jacket" (0 of 6), "tank top" (0 of 3), and
#   "leggings" (2 of 3; those two now come out as "track pants", which also fits).
# "coat" was kept (2 of 6) because real coats are common in adult scenes.
GARMENT_TYPES = {
    "top": {
        "t-shirt": False, "shirt": False, "polo shirt": False, "blouse": False,
        "sweater": False, "sweatshirt": False, "hoodie": False,
        "jacket": True, "leather jacket": True, "blazer": True, "coat": True,
    },
    "trousers": {"jeans": False, "trousers": False, "track pants": False, "cargo pants": False},
    "shorts": {"shorts": False, "denim shorts": False},
    "skirt": {"skirt": False, "denim skirt": False},
    "dress": {"dress": False, "jumpsuit": False},
}

COLOURS = ["black", "white", "grey", "navy blue", "blue", "light blue", "red", "maroon", "pink",
           "orange", "yellow", "green", "olive green", "brown", "beige", "purple"]

# "camouflage" was tried and removed: CLIP chose it for 15 of 38 tuning garments, almost all
# plain dark jackets whose cut-outs are patchy (pattern correct 19/38 with it, 33/38 without).
PATTERNS = ["plain", "striped", "plaid", "floral", "printed"]

# A generic noun per group, used in the colour and pattern sentences ("a photo of a red top.").
GROUP_NOUNS = {"top": "top", "trousers": "trousers", "shorts": "shorts", "skirt": "skirt", "dress": "dress"}

# Each option is written into several sentences and their embeddings are averaged
# ("prompt ensembling", from the CLIP paper). This is more reliable than one sentence.
PROMPT_TEMPLATES = ["a photo of {}.", "a cropped photo of {}.", "a product photo of {}."]

# CLIP's own scale for turning similarities into probabilities (its "logit scale" is 100).
CLIP_LOGIT_SCALE = 100.0

# Words that are already plural and take no "a"/"an" ("a photo of jeans", not "a photo of a jeans").
PLURAL_ENDINGS = ("jeans", "trousers", "pants", "leggings", "shorts")


def with_article(phrase: str) -> str:
    """'red shirt' -> 'a red shirt', 'olive green top' -> 'an olive green top', 'blue jeans' -> 'blue jeans'."""
    if phrase.endswith(PLURAL_ENDINGS):
        return phrase
    return ("an " if phrase[0] in "aeiou" else "a ") + phrase


def google_shopping_url(description: str) -> str:
    """Google Shopping search for the description, e.g. '...&q=navy+blue+plaid+shirt'."""
    return config.GOOGLE_SHOPPING_URL + quote_plus(description)


@dataclass
class Description:
    """What CLIP says about one garment, with how sure it is (probability between 0 and 1)."""
    garment_type: str     # e.g. "jacket"
    type_score: float
    is_outerwear: bool    # True for jacket, coat, blazer, ...
    colour: str           # e.g. "navy blue"
    colour_score: float
    pattern: str          # e.g. "plaid" ("plain" when there is no clear pattern)
    pattern_score: float
    text: str             # e.g. "navy blue plaid jacket"
    shopping_url: str


class GarmentDescriber:
    """Zero-shot garment description with CLIP. All option sentences are embedded once, at startup."""

    def __init__(self, embedder: ClipEmbedder):
        self.embedder = embedder
        # For every group: the options and one averaged text embedding per option.
        self.type_options, self.colour_options, self.pattern_options = {}, {}, {}
        for group, noun in GROUP_NOUNS.items():
            types = list(GARMENT_TYPES[group])
            self.type_options[group] = (types, self.embed_phrases(types))
            colour_phrases = [f"{colour} {noun}" for colour in COLOURS]
            self.colour_options[group] = (COLOURS, self.embed_phrases(colour_phrases))
            pattern_phrases = [f"{pattern} {noun}" for pattern in PATTERNS]
            self.pattern_options[group] = (PATTERNS, self.embed_phrases(pattern_phrases))

    def embed_phrases(self, phrases: list[str]) -> np.ndarray:
        """One normalized text embedding per phrase: the average over all PROMPT_TEMPLATES."""
        sentences = [template.format(with_article(phrase)) for phrase in phrases for template in PROMPT_TEMPLATES]
        embeddings = self.embedder.embed_texts(sentences)
        embeddings = embeddings.reshape(len(phrases), len(PROMPT_TEMPLATES), -1).mean(axis=1)
        return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    @staticmethod
    def pick(image_embedding: np.ndarray, options: tuple[list[str], np.ndarray]) -> tuple[str, float]:
        """Return the option whose text is closest to the image, and its softmax probability."""
        names, text_embeddings = options
        similarities = text_embeddings @ image_embedding.ravel()    # cosine similarity per option
        logits = CLIP_LOGIT_SCALE * similarities
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        best = int(np.argmax(probabilities))
        return names[best], float(probabilities[best])

    def describe(self, image_embedding: np.ndarray, group: str) -> Description:
        """Describe a garment from its CLIP image embedding and its detector group."""
        garment_type, type_score = self.pick(image_embedding, self.type_options[group])
        colour, colour_score = self.pick(image_embedding, self.colour_options[group])
        pattern, pattern_score = self.pick(image_embedding, self.pattern_options[group])

        words = [colour] + ([pattern] if pattern != "plain" else []) + [garment_type]
        text = " ".join(words)
        return Description(
            garment_type=garment_type, type_score=type_score,
            is_outerwear=GARMENT_TYPES[group][garment_type],
            colour=colour, colour_score=colour_score,
            pattern=pattern, pattern_score=pattern_score,
            text=text, shopping_url=google_shopping_url(text),
        )

    def embed_description(self, text: str) -> np.ndarray:
        """CLIP text embedding of a description, shape (1, 512), for the text+image search query."""
        return self.embed_phrases([text])
