"""
PauseShop: pause a video, detect the clothes on screen, find similar products.

This package holds the computer-vision pipeline. Each module is one stage:
    config.py     - paths, model names and thresholds (one place to change them)
    detection.py  - Phase 1: find and segment clothing items (YOLOv8 + DeepFashion2),
                    plus whole-person masks (used in Phase 2)
    garments.py   - Phase 2: background removal, giving one clean crop per garment
    embeddings.py - Phase 3: CLIP model that turns images (and text) into vectors
    catalog.py    - Phase 3: product catalog, FAISS index, similar-product search
                    (Phase 4: optionally mixed with the description's text embedding)
    describe.py   - Phase 4: zero-shot description ("navy blue jacket") + Google Shopping link
    pipeline.py   - Phase 5: all steps together: frame in, one result per garment out
    api.py        - Phase 5: the web server (FastAPI) behind the web player in frontend/
    files.py      - helper so scripts never overwrite an earlier figure
"""
