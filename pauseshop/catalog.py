"""
Pipeline step (d): visual search over the product catalog.

Offline, once (scripts/build_index.py):
    1. read styles.csv and keep only garments our detector can find
       (tops, bottoms, dresses; no shoes, bags, watches, ...), drop duplicate photos,
       and tag every product with a coarse garment group (top / trousers / shorts / skirt / dress)
    2. embed every product photo with CLIP
    3. store the embeddings in a FAISS index; save it with the product table in data/index/

Online, on every pause (CatalogSearch.search):
    embed the garment crop with CLIP and ask FAISS for the 5 nearest product embeddings,
    optionally only among products of the same garment group as the detection and
    leaving out kidswear. is_good_match() then says whether the best one is close enough to show.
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

class CatalogSearch:
    """Loads the saved index and answers: which products look most like this garment?"""

    def __init__(self, embedder: ClipEmbedder,
                 filter_by_group: bool = config.FILTER_SEARCH_BY_GARMENT_GROUP,
                 exclude_kidswear: bool = config.EXCLUDE_KIDSWEAR):
        if not config.INDEX_FILE.exists():
            raise FileNotFoundError(
                f"No catalog index at {config.INDEX_FILE}.\n"
                "Build it first with:  python -m scripts.build_index"
            )
        self.embedder = embedder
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

    def search(self, image: Image.Image, group: str | None = None,
               k: int = config.SEARCH_TOP_K) -> list[dict]:
        """
        Return the k most similar products, best first, each as a dict with a 'similarity' score.

        group: the detected garment's coarse group ("top", "trousers", ...). When given and the
               group filter is on, only products of that group are searched.
        """
        query = self.embedder.embed_images([image])  # shape (1, 512)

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


def is_good_match(results: list[dict], cutoff: float | None = config.NO_GOOD_MATCH_SCORE) -> bool:
    """
    True if the best product is similar enough to show (see config.NO_GOOD_MATCH_SCORE).
    Below the cutoff the results were almost always poor in our tests, so the UI should
    say "no close match" instead.
    """
    if not results:
        return False
    if cutoff is None:
        return True
    return results[0]["similarity"] >= cutoff
