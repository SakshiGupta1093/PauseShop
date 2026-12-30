# PauseShop

**PauseShop** finds the clothes people are wearing in a paused video frame and shows similar products you can buy.

When you pause a show on Prime Video, X-Ray tells you who's on screen. I wanted it to tell me what they're wearing, so I built a version that outlines every garment in the frame, describes it, and finds lookalikes from a product catalog, all in about a second on a laptop.

Demo video : https://youtu.be/NSagh9SATNE

<!-- Demo GIF goes here:
![PauseShop demo](docs/demo.gif)
-->

## Quick start

You need Python 3.11, ffmpeg and a Kaggle API token for the product catalog
(kaggle.com → Settings → API → Create New Token, saved as `C:\Users\<you>\.kaggle\kaggle.json`).
Tested on Windows 11 with PowerShell, CPU only.

```powershell
git clone https://github.com/SakshiGupta1093/PauseShop.git
cd PauseShop
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m scripts.download_assets     # clothing detector + person segmenter weights
python -m scripts.download_catalog    # product photos (~600 MB)
python -m scripts.build_index         # CLIP embeddings + FAISS index (~20 min on CPU, once)

# Demo film: Tears of Steel (372 MB) and a browser-friendly .mp4 copy
curl.exe -L -o data\videos\tears_of_steel_720p.mov http://ftp.nluug.nl/pub/graphics/blender/demo/movies/ToS/tears_of_steel_720p.mov
python -m scripts.convert_video --video data\videos\tears_of_steel_720p.mov

python -m scripts.run_demo            # loads the models (about a minute), opens http://127.0.0.1:8000
```

Pick the video, play it and pause. Each garment gets a clickable outline. Click one to see its
description, five similar products and a Shopping link. A dashed outline means no close match was
found. Any `.mp4` you put in `data/videos/` also shows up in the player. Once set up, the demo runs
offline; only the Shopping links need the internet.

## How it works

1. **Grab the frame.** On pause, the player (plain HTML/JS) copies the frame to a canvas and sends
   it to a local FastAPI server.
2. **Detect clothing.** YOLOv8s-seg trained on DeepFashion2 (13 clothing classes) returns a box and
   a pixel mask for each garment.
3. **Cut it out.** A second YOLOv8 model segments the people. A garment must lie mostly inside one
   person, so a robot or a newspaper is skipped. Pixels that belong to another person are removed,
   and the garment is placed on a white background like a catalog photo.
4. **Describe it.** CLIP (ViT-B/32) picks the type, colour and pattern zero-shot from short word
   lists.
5. **Search the catalog.** The garment's CLIP image embedding is mixed 60/40 with the text
   embedding of its description and searched in a FAISS index of 17.6k product photos. The search
   only looks at the same garment group (top, trousers, shorts, skirt or dress) and at adult
   clothing. If the best image match is weak, the garment is marked "no close match".
6. **Show it.** The player draws the outlines over the paused frame. The sidebar shows the
   description, the top 5 products and a Google Shopping search for the description.

Thresholds and on/off switches for every step are in [pauseshop/config.py](pauseshop/config.py).

## Results

Measured on one laptop (Intel CPU, PyTorch with 4 threads, 8 GB RAM). Descriptions and product
matches were judged on 32 frames from the film that were not used to tune anything.

| What | How it was measured | Result |
|---|---|---|
| Clothing detection | Fashionpedia validation set (1,158 photos), box AP50 | 0.722 averaged over trousers, shorts, skirts and dresses; 0.667 for tops |
| Speed per pause | median of 141 runs on 47 frames | 0.24 s with no clothing, 1.12 s with 4 garments; no run over 3 s |
| Descriptions | 35 garments, compared with hand labels | type 69%, colour 77%, pattern 66%, all three right 46% |
| Similar products | 35 garments, top 5 judged by hand without knowing which setting found them | precision@5 0.097; a relevant product in the top 5 for 34% of garments |

A product counts as relevant if it is the same kind of garment, roughly the same colour and made
for adults. On the same 35 garments, turning off the kidswear filter (precision@5 0.034) or the
garment-group filter (0.051) made results significantly worse. Image-only search, without the
description, scored 0.051, but that drop is not statistically significant (p = 0.09). Background
removal and person trimming made no measurable difference.

Product search is the weak spot: 26 of the 35 test garments are jackets or coats, and the
catalog has only about 300 outerwear items among 17.6k products, most of them T-shirts and shirts.

The result tables are in [reports/figures/](reports/figures/), made by `scripts/eval_detection.py`,
`scripts/eval_speed.py` and `scripts/eval_retrieval.py`. A longer write-up is in
[reports/report/ieee/PauseShop_IEEE_report.pdf](reports/report/ieee/PauseShop_IEEE_report.pdf).

## Known limitations

- **Small catalog.** The product photos are 60x80 px and mostly T-shirts and shirts, so jackets and
  coats rarely find a good match.
- **Small evaluation.** 32 frames from one film, judged by one person. The cast is small, so the same
  outfits appear (from other shots and angles) in the frames used for tuning.
- **The "no close match" cutoff is unreliable.** On the test frames, the lists it hid held about as
  many relevant products as the lists it showed.
- **Pattern errors.** CLIP calls plain garments "printed" or "floral" when they have hologram light,
  straps or knitted trim on them. This caused all 12 pattern errors in the test set.
- **Shirts vs. jackets.** The detector often confuses the two, so it only decides the garment
  group; CLIP decides the type.
- **Imperfect masks.** Occluders such as railings or a hand stay inside a mask, and an arm crossing a
  garment cuts it into pieces.
- **Memory.** The server uses about 3.7 GB. On an 8 GB laptop, Windows can page it out while idle,
  and the next pause then takes several seconds. The player sends warm-up requests on page load
  and on play to reduce this.
- Only tested on Windows, CPU only.

## Credits

- **Film:** *Tears of Steel*, (CC) Blender Foundation | [mango.blender.org](https://mango.blender.org),
  licensed CC BY 3.0.
- **Product catalog:** [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
  by Param Aggarwal, Kaggle.
- **Detection evaluation:** [Fashionpedia](https://fashionpedia.github.io/home/) validation set
  (Jia et al., ECCV 2020), scored with [pycocotools](https://github.com/cocodataset/cocoapi).
- **Clothing detector:** `deepfashion2_yolov8s-seg.pt` from
  [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer), trained on
  [DeepFashion2](https://github.com/switchablenorms/DeepFashion2).
- **Person segmenter:** `person_yolov8s-seg.pt` from the same repository.
- **CLIP:** [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/32 weights via
  [open_clip](https://github.com/mlfoundations/open_clip).
- **Built with** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics),
  [FAISS](https://github.com/facebookresearch/faiss) and [FastAPI](https://fastapi.tiangolo.com/).
