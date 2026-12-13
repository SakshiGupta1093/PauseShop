"""
Build the catalog search index (run once, after scripts.download_catalog):
    1. load the clothing products from styles.csv
    2. embed every product photo with CLIP (the slow part: several minutes on a CPU)
    3. save the FAISS index, the product table and the raw embeddings to data/index/

Usage (from the repo root, with the venv active):
    python -m scripts.build_index
"""
import time

import faiss
import numpy as np

from pauseshop import config
from pauseshop.catalog import build_index, embed_catalog, load_catalog
from pauseshop.embeddings import ClipEmbedder


def main() -> None:
    products = load_catalog()
    print(f"{len(products)} clothing products with a unique photo, by garment group:")
    print(products["garment_group"].value_counts().to_string(), "\n")

    print(f"Loading CLIP {config.CLIP_MODEL_NAME} ({config.CLIP_PRETRAINED}) ...")
    embedder = ClipEmbedder()

    start = time.perf_counter()
    embeddings = embed_catalog(products, embedder)
    elapsed = time.perf_counter() - start
    print(f"Embedded {len(embeddings)} images in {elapsed / 60:.1f} min "
          f"({len(embeddings) / elapsed:.0f} images/s), shape {embeddings.shape}")

    index = build_index(embeddings)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.INDEX_FILE))
    products.to_csv(config.INDEX_PRODUCTS_CSV, index=False)
    np.save(config.INDEX_EMBEDDINGS, embeddings)
    print(f"[ok] saved index ({index.ntotal} vectors), product table and embeddings to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
