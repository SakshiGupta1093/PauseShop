"""
PauseShop: pause a video, detect the clothes on screen, find similar products.

This package holds the computer-vision pipeline. Each module is one stage:
    config.py     - paths, model names and thresholds (one place to change them)
    detection.py  - Phase 1: find and segment clothing items (YOLOv8 + DeepFashion2),
                    plus whole-person masks (used in Phase 2)
    garments.py   - Phase 2: background removal, giving one clean crop per garment
"""
