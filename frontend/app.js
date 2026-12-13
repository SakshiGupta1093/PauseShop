// PauseShop web player.
//
// When the video is paused: grab the current frame with a canvas, send it to the server
// (POST /api/analyze), and draw a clickable outline around every garment it finds.
// Clicking a garment shows its description, similar products and a Google Shopping link.
// Pressing play (or seeking) clears everything; playing also asks the server to warm up.

const MAX_FRAME_WIDTH = 1280;  // bigger frames are scaled down before upload (faster, same detections)
const COLOURS = ["#ff4d6d", "#3fa7ff", "#ffb703", "#2ec4b6", "#b388ff", "#ff8c42", "#06d6a0", "#f15bb5"];

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const loading = document.getElementById("loading");
const statusText = document.getElementById("status");
const videoSelect = document.getElementById("video-select");
const sceneList = document.getElementById("scene-list");
const sceneEmpty = document.getElementById("scene-empty");
const sidebarEmpty = document.getElementById("sidebar-empty");
const details = document.getElementById("garment-details");
const canvas = document.getElementById("capture");

let garments = [];          // garments of the current paused frame (skipped ones left out)
let noGoodMatchCutoff = null;
let requestNumber = 0;      // increases on every pause/play, so late answers for old frames are ignored
let abortController = null; // lets us cancel an analysis when the user presses play

// ---------------------------------------------------------------------------
// Small helper: create an element with attributes and children (text is never parsed as HTML).
// ---------------------------------------------------------------------------
function el(tag, attributes = {}, ...children) {
  const isSvg = ["svg", "g", "polygon", "rect", "circle", "text", "title"].includes(tag);  // only used inside the overlay
  const node = isSvg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name === "onclick") node.addEventListener("click", value);
    else if (value !== null && value !== undefined) node.setAttribute(name, value);
  }
  for (const child of children) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

// ---------------------------------------------------------------------------
// Videos
// ---------------------------------------------------------------------------
async function loadVideoList() {
  const response = await fetch("/api/videos");
  const { videos } = await response.json();
  videoSelect.replaceChildren();
  for (const v of videos) {
    // Videos the browser can't play are listed but disabled, with a hint on how to convert them.
    const label = v.url ? v.name : `${v.name} (needs conversion)`;
    videoSelect.append(el("option", { value: v.url || "", disabled: v.url ? null : "", title: v.note || "" }, label));
  }
  const firstPlayable = videos.find((v) => v.url);
  if (firstPlayable) {
    videoSelect.value = firstPlayable.url;
    video.src = firstPlayable.url;
  } else {
    setStatus("No playable video in data/videos/ (see README).");
  }
}

videoSelect.addEventListener("change", () => {
  clearResults();
  video.src = videoSelect.value;
});

// ---------------------------------------------------------------------------
// Pause -> analyze, play -> clear
// ---------------------------------------------------------------------------
video.addEventListener("pause", () => { if (!video.seeking) analyzeFrame(); });
video.addEventListener("seeked", () => { if (video.paused) analyzeFrame(); });  // scrubbing while paused
video.addEventListener("seeking", clearResults);
video.addEventListener("play", () => { clearResults(); warmUpServer(); });

// While the video plays, ask the server to bring its models back into memory (at most every
// 30 s). On a laptop short of RAM, the first pause after an idle spell is otherwise slow.
let lastWarmUp = 0;
function warmUpServer() {
  if (performance.now() - lastWarmUp < 30000) return;
  lastWarmUp = performance.now();
  fetch("/api/warmup", { method: "POST" }).catch(() => {});  // fire and forget
}

function clearResults() {
  requestNumber += 1;                       // any answer still on its way is now out of date
  if (abortController) abortController.abort();
  garments = [];
  overlay.replaceChildren();
  sceneList.replaceChildren();
  sceneEmpty.hidden = false;
  details.hidden = true;
  sidebarEmpty.hidden = false;
  showLoading(false);
  setStatus("Pause the video to shop the scene.");
}

function captureFrame() {
  // Draw the paused video frame onto the hidden canvas and turn it into a JPEG.
  const scale = Math.min(1, MAX_FRAME_WIDTH / video.videoWidth);
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
}

async function analyzeFrame() {
  if (!video.videoWidth) return;            // no video loaded yet
  clearResults();
  const myRequest = requestNumber;
  abortController = new AbortController();
  showLoading(true);
  setStatus("Finding clothes...");
  const started = performance.now();

  try {
    const form = new FormData();
    form.append("frame", await captureFrame(), "frame.jpg");
    const response = await fetch("/api/analyze", { method: "POST", body: form, signal: abortController.signal });
    if (!response.ok) throw new Error(`server answered ${response.status}`);
    const result = await response.json();
    if (myRequest !== requestNumber) return; // the user pressed play or paused elsewhere meanwhile
    showResults(result, (performance.now() - started) / 1000);
  } catch (error) {
    if (error.name !== "AbortError" && myRequest === requestNumber) {
      setStatus(`Could not analyze the frame (${error.message}). Is the server running?`);
    }
  } finally {
    if (myRequest === requestNumber) showLoading(false);
  }
}

// ---------------------------------------------------------------------------
// Results: outlines on the frame + "Shop this scene" list
// ---------------------------------------------------------------------------
function showResults(result, seconds) {
  const [width, height] = result.frame_size;
  overlay.setAttribute("viewBox", `0 0 ${width} ${height}`);  // draw in frame pixel coordinates
  noGoodMatchCutoff = result.no_good_match_cutoff;

  const skipped = result.garments.filter((g) => g.status === "skipped").length;
  garments = result.garments.filter((g) => g.status !== "skipped");
  garments.forEach((g, i) => { g.colour = COLOURS[i % COLOURS.length]; g.number = i + 1; });

  for (const garment of garments) {
    overlay.append(drawGarment(garment, width));
    sceneList.append(sceneItem(garment));
  }
  sceneEmpty.hidden = garments.length > 0;
  if (garments.length === 0) sceneEmpty.textContent = "No clothing found in this frame.";

  const found = garments.length === 1 ? "1 garment" : `${garments.length} garments`;
  const skippedNote = skipped ? ` (+${skipped} too small to search)` : "";
  setStatus(`${found} found${skippedNote} in ${seconds.toFixed(2)} s`);
  statusText.title = `server: ${JSON.stringify(result.timings_ms)} ms`;
}

function drawGarment(garment, frameWidth) {
  // One SVG group per garment: its outline (one polygon per mask piece) and a number badge.
  const group = el("g", { class: "garment" + (garment.status === "no_good_match" ? " weak" : ""),
                          "data-id": garment.id, onclick: () => selectGarment(garment.id) });
  const style = { fill: garment.colour, stroke: garment.colour, class: "shape" };
  if (garment.outline.length) {
    for (const polygon of garment.outline) {
      group.append(el("polygon", { ...style, points: polygon.map(([x, y]) => `${x},${y}`).join(" ") }));
    }
  } else {
    const [x1, y1, x2, y2] = garment.box;
    group.append(el("rect", { ...style, x: x1, y: y1, width: x2 - x1, height: y2 - y1 }));
  }
  // Badge at the top-left corner of the garment's box, sized relative to the frame.
  const radius = Math.max(12, frameWidth / 70);
  const [x1, y1] = garment.box;
  const cx = x1 + radius, cy = y1 + radius;
  group.append(el("circle", { cx, cy, r: radius, fill: garment.colour }));
  group.append(el("text", { x: cx, y: cy, class: "badge-text", "font-size": radius * 1.2 }, String(garment.number)));
  group.append(el("title", {}, garment.description));  // tooltip on hover
  return group;
}

function sceneItem(garment) {
  const weak = garment.status === "no_good_match";
  return el("li", { class: "scene-item", "data-id": garment.id, style: `--item-colour: ${garment.colour}`,
                    onclick: () => selectGarment(garment.id) },
    el("span", { class: "number" }, String(garment.number)),
    el("img", { src: garment.thumbnail, alt: "" }),
    el("div", { class: "text" },
      el("div", { class: "title" }, capitalize(garment.description)),
      el("div", { class: "subtitle" + (weak ? " weak" : "") },
         weak ? "No close match found" : `${garment.products.length} similar products`)));
}

// ---------------------------------------------------------------------------
// Sidebar: one garment in detail
// ---------------------------------------------------------------------------
function selectGarment(id) {
  const garment = garments.find((g) => g.id === id);
  if (!garment) return;
  for (const node of document.querySelectorAll(".garment, .scene-item")) {
    node.classList.toggle("selected", Number(node.dataset.id) === id);
  }

  const d = garment.details;
  const header = el("div", { class: "details-header" },
    el("img", { class: "details-thumb", src: garment.thumbnail, alt: "garment cut-out" }),
    el("div", {},
      el("div", { class: "eyebrow" }, `Garment ${garment.number} · ${garment.group}`),
      el("h2", { class: "description" }, garment.description),
      el("div", { class: "chips" },
        el("span", { class: "chip" }, `${d.type} ${percent(d.type_score)}`),
        el("span", { class: "chip" }, `${d.colour} ${percent(d.colour_score)}`),
        el("span", { class: "chip" }, `${d.pattern} ${percent(d.pattern_score)}`)),
      el("div", { class: "small muted" },
         `Detector: ${garment.detector_label} (${garment.detector_confidence.toFixed(2)})`)));

  const shopButton = el("a", { class: "shop-button", href: garment.shopping_url, target: "_blank", rel: "noopener" },
    `Search "${garment.description}" on Google Shopping ↗`);

  const parts = [header, shopButton];
  if (garment.status === "no_good_match") {
    parts.push(el("div", { class: "no-match" },
      el("strong", {}, "No close match found"),
      el("p", {}, `Nothing in our catalog looks close enough to this garment (best photo similarity ` +
                  `${garment.best_image_score.toFixed(2)}, cutoff ${noGoodMatchCutoff}). ` +
                  `Try the Google Shopping search above.`)));
    parts.push(el("details", {}, el("summary", {}, "Show the closest catalog items anyway"), productList(garment)));
  } else {
    parts.push(el("h2", {}, "Similar products"), productList(garment));
  }
  details.replaceChildren(...parts);
  details.hidden = false;
  sidebarEmpty.hidden = true;
}

function productList(garment) {
  return el("ul", { class: "products" }, ...garment.products.map((p) =>
    el("li", {},
      el("a", { class: "product", href: p.shopping_url, target: "_blank", rel: "noopener",
                title: "Search this product on Google Shopping" },
        el("img", { src: p.image_url, alt: p.name, loading: "lazy" }),
        el("div", {},
          el("div", { class: "name" }, p.name),
          el("div", { class: "meta" }, `${p.article_type} · ${p.colour} · ${p.gender}`),
          el("div", { class: "score" },
            el("div", { class: "score-bar" }, el("div", { style: `width: ${Math.round(p.score * 100)}%` })),
            `match ${p.score.toFixed(2)}`))))));
}

// ---------------------------------------------------------------------------
// Little helpers
// ---------------------------------------------------------------------------
function showLoading(on) { loading.hidden = !on; }
function setStatus(text) { statusText.textContent = text; statusText.title = ""; }
function percent(x) { return `${Math.round(x * 100)}%`; }
function capitalize(text) { return text.charAt(0).toUpperCase() + text.slice(1); }

loadVideoList();
warmUpServer();
