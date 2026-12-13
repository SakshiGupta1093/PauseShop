"""
Pipeline step (d): visual search over the product catalog.

Offline, once (scripts/build_index.py):
    1. read styles.csv and keep only garments our detector can find
       (tops, bottoms, dresses; no shoes, bags, watches, ...), drop duplicate photos,
       and tag every product with a coarse garment group (top / trousers / shorts / skirt / dress)
    2. embed every product photo with CLIP
    3. store the embeddings in a FAISS index; save it with the product table in data/index/

Online, on every pause (CatalogSearch.search):
    take the garment's CLIP embedding (optionally mixed with the text embedding of its
    description, see fuse_query) and ask FAISS for the 5 nearest product embeddings,
    optionally only among products of the same garment group as the detection and
    leaving out kidswear. is_good_match() says whether the closest product photo is close
    enough to show anything at all.
"""
import hashlib
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from pauseshop import config
from pauseshop.embeddings import ClipEmbedder

# Product details we keep (and show in the UI).
PRODUCT_COLUMNS = ["id", "productDisplayName", "gender", "articleType", "subCategory",
                   "baseColour", "usage", "garment_group"]


def product_image_path(product_id: int) -> Path:
    """Each product photo is stored as images/<product id>.jpg."""
    return config.CATALOG_IMAGES_DIR / f"{product_id}.jpg"


def catalog_garment_group(sub_category: str, article_type: str) -> str:
    """Put a catalog product in the same coarse groups the detector uses (see config.DETECTOR_CLASS_TO_GROUP)."""
    if sub_category == "Dress" or article_type == "Dresses":  # a couple of dresses are filed under Topwear
        return "dress"
    if sub_category == "Topwear":
        return "top"
    if article_type == "Shorts":
        return "shorts"
    if article_type == "Skirts":
        return "skirt"
    return "trousers"  # the rest of Bottomwear: jeans, trousers, track pants, leggings, capris, ...


# Words in a product name that mark children's clothing ("Kid's", "Boys", "Girl", "Teens", ...).
KIDSWEAR_NAME_PATTERN = r"\b(?:kids?|kid's|kidswear|boys?|boy's|girls?|girl's|teens?|infants?|baby)\b"


def is_kidswear(products: pd.DataFrame) -> pd.Series:
    """
    True for every children's product.

    The catalog's gender column alone is not enough: many kids' items are labeled
    "Men" or "Women" (e.g. "Levis Kids Boy's Dean White Black Kidswear" has gender "Men").
    So an item counts as kidswear if its gender is Boys/Girls OR its name contains a kids word.
    """
    kids_gender = products["gender"].isin(["Boys", "Girls"])
    kids_name = products["productDisplayName"].str.contains(KIDSWEAR_NAME_PATTERN, case=False, regex=True)
    return kids_gender | kids_name


# ---------------------------------------------------------------------------
# Offline: build the index
# ---------------------------------------------------------------------------

def load_catalog() -> pd.DataFrame:
    """Read styles.csv and return the clothing products that have a unique photo, one row per product."""
    # A few rows of styles.csv have stray commas in the product name and can't be parsed: skip them.
    products = pd.read_csv(config.CATALOG_CSV, on_bad_lines="skip")

    # Keep only the kinds of clothing our DeepFashion2 detector can find.
    products = products[products["masterCategory"] == "Apparel"]
    products = products[products["subCategory"].isin(config.CATALOG_SUBCATEGORIES)]
    products = products[~products["articleType"].isin(config.CATALOG_EXCLUDED_ARTICLE_TYPES)]

    # Drop products whose photo is missing from the download.
    has_photo = products["id"].map(lambda product_id: product_image_path(product_id).exists())
    products = products[has_photo]

    # Some products share the exact same photo (~700 of them). Keep only the first,
    # otherwise the same picture can fill several of the 5 result slots.
    photo_hash = products["id"].map(lambda product_id: hashlib.md5(product_image_path(product_id).read_bytes()).hexdigest())
    products = products[~photo_hash.duplicated()]

    # Tag each product with its coarse garment group, used to filter search results.
    products = products.assign(garment_group=[
        catalog_garment_group(sub, article) for sub, article in zip(products["subCategory"], products["articleType"])
    ])

    return products[PRODUCT_COLUMNS].reset_index(drop=True)


def embed_catalog(products: pd.DataFrame, embedder: ClipEmbedder,
                  batch_size: int = config.EMBED_BATCH_SIZE) -> np.ndarray:
    """CLIP-embed every product photo, a batch at a time. Returns an (N, 512) array; row i = product i."""
    batches = []
    for start in tqdm(range(0, len(products), batch_size), desc="Embedding catalog", unit="batch"):
        batch_ids = products["id"].iloc[start:start + batch_size]
        images = [Image.open(product_image_path(product_id)).convert("RGB") for product_id in batch_ids]
        batches.append(embedder.embed_images(images))
    return np.concatenate(batches)


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Exact nearest-neighbor index that compares vectors by inner product.

    The embeddings are normalized, so inner product = cosine similarity. With
    ~18k products an exact ("flat") search takes milliseconds, so we don't need
    an approximate index.
    """
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)  # vector i gets id i, matching row i of the product table
    return index


# ---------------------------------------------------------------------------
# Online: search the index
# ---------------------------------------------------------------------------

def fuse_query(image_embedding: np.ndarray, text_embedding: np.ndarray, text_weight: float) -> np.ndarray:
    """
    Mix a garment's image embedding with the text embedding of its description into one query.

        query = (1 - w) * image + w * text, scaled back to length 1

    The cosine similarity of this query with a product photo p is proportional to
        (1 - w) * cos(image, p) + w * cos(text, p)
    so products are ranked by a weighted sum of "looks like the crop" and "fits the description".
    """
    query = (1 - text_weight) * image_embedding + text_weight * text_embedding
    return (query / np.linalg.norm(query, axis=1, keepdims=True)).astype(np.float32)


class CatalogSearch:
    """Loads the saved index and answers: which products are closest to this query embedding?"""

    def __init__(self, filter_by_group: bool = config.FILTER_SEARCH_BY_GARMENT_GROUP,
                 exclude_kidswear: bool = config.EXCLUDE_KIDSWEAR):
        if not config.INDEX_FILE.exists():
            raise FileNotFoundError(
                f"No catalog index at {config.INDEX_FILE}.\n"
                "Build it first with:  python -m scripts.build_index"
            )
        self.filter_by_group = filter_by_group
        self.index = faiss.read_index(str(config.INDEX_FILE))
        self.products = pd.read_csv(config.INDEX_PRODUCTS_CSV)  # row i = vector i in the index

        # Which products may appear in results at all.
        allowed = pd.Series(True, index=self.products.index)
        if exclude_kidswear:
            allowed &= ~is_kidswear(self.products)

        # FAISS "ID selectors": lists of the products a search may return. Passing one to
        # index.search() makes FAISS consider only those products (exact filtering, no rebuild).
        #   "all"            -> every allowed product
        #   "top", "dress".. -> allowed products of that garment group
        self.selectors = {"all": faiss.IDSelectorBatch(np.flatnonzero(allowed).astype("int64"))}
        for group in self.products["garment_group"].unique():
            rows = np.flatnonzero(allowed & (self.products["garment_group"] == group))
            self.selectors[group] = faiss.IDSelectorBatch(rows.astype("int64"))

    def search(self, query: np.ndarray, group: str | None = None,
               k: int = config.SEARCH_TOP_K) -> list[dict]:
        """
        Return the k products closest to the query, best first, each as a dict with a 'similarity' score.

        query: a (1, 512) normalized embedding: the garment's image embedding, or its
               mix with the description's text embedding (see fuse_query).
        group: the detected garment's coarse group ("top", "trousers", ...). When given and the
               group filter is on, only products of that group are searched.
        """
        selector_name = group if (group is not None and self.filter_by_group) else "all"
        params = faiss.SearchParameters(sel=self.selectors[selector_name])
        scores, rows = self.index.search(query, k, params=params)  # shapes (1, k): similarities, row numbers

        results = []
        for score, row in zip(scores[0], rows[0]):
            product = self.products.iloc[row].to_dict()
            product["similarity"] = float(score)
            product["image_path"] = str(product_image_path(product["id"]))
            results.append(product)
        return results

    def best_image_score(self, image_embedding: np.ndarray, group: str | None = None) -> float:
        """
        Similarity between the garment crop and the single closest product PHOTO (image only).
        This is the score the "no good match" cutoff was tuned on, so is_good_match() uses it
        even when the shown results come from a text+image query.
        """
        return self.search(image_embedding, group, k=1)[0]["similarity"]


def is_good_match(best_image_score: float, cutoff: float | None = config.NO_GOOD_MATCH_SCORE) -> bool:
    """
    True if the closest product photo is similar enough to show (see config.NO_GOOD_MATCH_SCORE).
    Below the cutoff the results were almost always poor in our tests, so the UI should
    say "no close match" instead.
    """
    return cutoff is None or best_image_score >= cutoff
