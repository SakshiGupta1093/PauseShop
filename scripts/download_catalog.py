"""
Download the product catalog from Kaggle (run once):
    paramaggarwal/fashion-product-images-small  ->  data/catalog/
    (~44k small product photos from an online fashion store + styles.csv metadata)

Needs a Kaggle API key at C:\\Users\\<you>\\.kaggle\\kaggle.json
(kaggle.com -> Settings -> API -> Create New Token).

Usage (from the repo root, with the venv active):
    python -m scripts.download_catalog
"""
from kaggle.api.kaggle_api_extended import KaggleApi

from pauseshop import config


def main() -> None:
    if config.CATALOG_CSV.exists():
        print(f"[skip] catalog already at {config.CATALOG_DIR}")
        return

    api = KaggleApi()
    api.authenticate()  # reads ~/.kaggle/kaggle.json

    config.CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {config.CATALOG_KAGGLE_DATASET} to {config.CATALOG_DIR} (about 600 MB) ...")
    api.dataset_download_files(config.CATALOG_KAGGLE_DATASET, path=config.CATALOG_DIR, unzip=True, quiet=False)
    print("[ok] download finished")


if __name__ == "__main__":
    main()
