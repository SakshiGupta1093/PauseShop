"""
Phase 5: the web server (FastAPI).

    GET  /                          the web player (frontend/index.html + app.js + style.css)
    GET  /api/videos                videos in data/videos/ the player can show
    POST /api/analyze               a paused frame (JPEG/PNG upload) -> the garments in it, as JSON
    POST /api/warmup                bring the models back into memory (called when a video starts playing)
    GET  /videos/<file>             the video files (supports seeking)
    GET  /catalog-images/<id>.jpg   catalog product photos

All models are loaded once and warmed up when the server starts (see lifespan below),
so every pause only pays for the actual work.

Start it with:  python -m scripts.run_demo
"""
import base64
import os
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from urllib.parse import quote, quote_plus

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from pauseshop import config
from pauseshop.pipeline import GarmentResult, PauseShopPipeline

pipeline: PauseShopPipeline | None = None
pipeline_lock = threading.Lock()   # the models work on one frame at a time
warmup_image: np.ndarray | None = None

THUMBNAIL_SIZE = 200               # longest side of the garment cut-out sent to the browser, in px


# ---------------------------------------------------------------------------
# Startup: load and warm up every model once
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, warmup_image
    start = time.perf_counter()
    print("Loading models and the catalog index ...", flush=True)
    pipeline = PauseShopPipeline()
    loaded = time.perf_counter() - start

    # The first frame through PyTorch is much slower (it sets up its internals).
    # Do that now with a test image, so the first real pause is as fast as the rest.
    warmup_image = cv2.imread(str(config.WARMUP_IMAGE))
    if warmup_image is not None:
        pipeline.analyze(warmup_image)
    url = f"http://{config.SERVER_HOST}:{config.SERVER_PORT}"
    print(f"Models loaded in {loaded:.0f} s, warm-up done after {time.perf_counter() - start:.0f} s.\n"
          f"PauseShop is ready: open {url}  (Ctrl+C to stop)", flush=True)
    if os.environ.get("PAUSESHOP_OPEN_BROWSER") == "1":
        webbrowser.open(url)
    yield


app = FastAPI(title="PauseShop", lifespan=lifespan)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.get("/api/videos")
def list_videos() -> dict:
    """
    The videos the player can offer. Browser-playable files get a URL; other formats are
    listed without one, unless an .mp4 version of them exists (then only the .mp4 is shown).
    """
    videos = []
    for path in sorted(config.VIDEOS_DIR.iterdir()):
        extension = path.suffix.lower()
        if extension in config.BROWSER_VIDEO_EXTENSIONS:
            videos.append({"name": path.name, "url": f"/videos/{quote(path.name)}"})
        elif extension in config.OTHER_VIDEO_EXTENSIONS and not path.with_suffix(".mp4").exists():
            videos.append({"name": path.name, "url": None,
                           "note": f"convert first: python -m scripts.convert_video --video \"{path}\""})
    return {"videos": videos}


@app.post("/api/analyze")
def analyze(frame: UploadFile = File(...)) -> dict:
    """Run the whole pipeline on one paused frame and describe every garment in it."""
    start = time.perf_counter()
    image = cv2.imdecode(np.frombuffer(frame.file.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    with pipeline_lock:
        results, timings = pipeline.analyze(image)
    garments = [garment_to_json(number, result) for number, result in enumerate(results, start=1)]

    timings_ms = {step: round(1000 * seconds) for step, seconds in timings.items()}
    timings_ms["server_total"] = round(1000 * (time.perf_counter() - start))  # + decoding and JSON
    height, width = image.shape[:2]
    counts = {status: sum(g["status"] == status for g in garments) for status in ("shown", "no_good_match", "skipped")}
    print(f"Pause: {width}x{height} frame, {len(garments)} garments ({counts['shown']} shown, "
          f"{counts['no_good_match']} no good match, {counts['skipped']} skipped) in "
          f"{timings_ms['server_total']} ms  {timings_ms}", flush=True)
    return {"frame_size": [width, height], "garments": garments, "timings_ms": timings_ms,
            "no_good_match_cutoff": config.NO_GOOD_MATCH_SCORE}


@app.post("/api/warmup")
def warmup() -> dict:
    """
    Run the pipeline once on the warm-up image, so the models are in memory before the next pause.

    The player calls this when the page opens and when a video starts playing. Why: on a laptop
    short of RAM, Windows moves the memory of an idle program out to disk. The first pause after a
    few idle minutes then waited 7-20 s while the models were read back in (normally ~1 s).
    Warming up while the video plays moves that wait to a moment nobody notices.
    """
    if warmup_image is None:
        return {"seconds": 0}
    start = time.perf_counter()
    with pipeline_lock:
        pipeline.analyze(warmup_image)
    seconds = time.perf_counter() - start
    print(f"Warm-up: {seconds:.2f} s", flush=True)
    return {"seconds": round(seconds, 2)}


# ---------------------------------------------------------------------------
# Turning pipeline results into JSON for the browser
# ---------------------------------------------------------------------------

def garment_to_json(number: int, result: GarmentResult) -> dict:
    """One garment as plain JSON values. Skipped garments get no description or products."""
    detection = result.garment.detection
    item = {
        "id": number,
        "status": result.status,                          # "shown" / "no_good_match" / "skipped"
        "skip_reason": result.garment.skip_reason,
        "detector_label": detection.label,
        "detector_confidence": round(detection.confidence, 3),
        "group": result.group,
        "box": [int(v) for v in detection.box],           # x1, y1, x2, y2 in frame pixels
        "outline": mask_outline(detection.mask),          # polygons in frame pixels
    }
    description = result.description
    if description is not None:
        item.update({
            "description": description.text,
            "shopping_url": description.shopping_url,
            "details": {
                "type": description.garment_type, "type_score": round(description.type_score, 2),
                "colour": description.colour, "colour_score": round(description.colour_score, 2),
                "pattern": description.pattern, "pattern_score": round(description.pattern_score, 2),
            },
            "best_image_score": round(result.best_image_score, 3),
            "thumbnail": thumbnail_data_url(result.garment.cutout),
            "products": [product_to_json(product) for product in result.products],
        })
    return item


def product_to_json(product: dict) -> dict:
    """A catalog product: name, details, its photo (served by this server) and a shopping search."""
    return {
        "id": int(product["id"]),
        "name": product["productDisplayName"],
        "article_type": product["articleType"],
        "colour": product["baseColour"],
        "gender": product["gender"],
        "score": round(product["similarity"], 3),
        "image_url": f"/catalog-images/{int(product['id'])}.jpg",
        "shopping_url": config.GOOGLE_SHOPPING_URL + quote_plus(product["productDisplayName"]),
    }


def mask_outline(mask: np.ndarray) -> list[list[list[int]]]:
    """
    The garment's outline as polygons ([[x, y], ...] in frame pixels), one per mask piece,
    simplified to a few dozen points each. Specks are left out, as when counting pieces.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = config.MIN_PIECE_SHARE * mask.sum()
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        simplified = cv2.approxPolyDP(contour, config.OUTLINE_SIMPLIFY * cv2.arcLength(contour, True), True)
        polygons.append(simplified.reshape(-1, 2).tolist())
    return polygons


def thumbnail_data_url(image_bgr: np.ndarray) -> str:
    """A small JPEG of the garment cut-out, embedded in the JSON as a data URL."""
    height, width = image_bgr.shape[:2]
    scale = min(1.0, THUMBNAIL_SIZE / max(height, width))
    small = cv2.resize(image_bgr, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Static files. Mounted last, so "/" (the player) doesn't hide the /api routes.
# ---------------------------------------------------------------------------
app.mount("/videos", StaticFiles(directory=config.VIDEOS_DIR), name="videos")
app.mount("/catalog-images", StaticFiles(directory=config.CATALOG_IMAGES_DIR), name="catalog-images")
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
