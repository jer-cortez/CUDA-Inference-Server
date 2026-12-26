// The page is static so it still works while the GPU server is switched off.
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const API = LOCAL ? "http://localhost:8123" : "https://api.inferbatch.dev";
const STATUS_TIMEOUT_MS = 5_000;
const PREDICT_TIMEOUT_MS = 30_000;
const RECHECK_MS = 60_000;
// The model looks at 224 pixels, so nothing useful is lost at this size.
const SHORT_SIDE = 512;
const LONG_SIDE = 2_048;

const $ = (id) => document.getElementById(id);
const stage = $("stage"), photo = $("photo"), guesses = $("guesses"), message = $("message");
const source = $("source"), timing = $("timing"), statusLine = $("status");
const choose = $("choose"), file = $("file");
const samples = [...document.querySelectorAll("[data-sample]")];

let online = false;
let saved = {};
let current = 0; // Only the newest photo may update the page.
let photoUrl = null;

function setStatus(state) {
  online = state === "online";
  statusLine.dataset.state = state;
  statusLine.textContent = online
    ? "Server is on"
    : "Server is off right now. Samples show saved results.";
  choose.disabled = !online;
}

async function checkServer() {
  try {
    const response = await fetch(`${API}/demo/status`, {
      signal: AbortSignal.timeout(STATUS_TIMEOUT_MS), cache: "no-store",
    });
    setStatus(response.ok ? "online" : "offline");
  } catch {
    setStatus("offline");
  }
}

function showGuesses(predictions, from, note = "") {
  message.hidden = true;
  source.textContent = from;
  timing.textContent = note;
  guesses.replaceChildren(...predictions.map(({ label, percent }) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    name.className = "label";
    name.textContent = label;
    const value = document.createElement("span");
    value.className = "percent";
    value.textContent = percent < 0.1 ? "<0.1%" : `${percent.toFixed(1)}%`;
    const bar = document.createElement("meter");
    bar.max = 100;
    bar.value = percent;
    bar.setAttribute("aria-hidden", "true");
    row.append(name, value, bar);
    return row;
  }));
}

function showProblem(text) {
  guesses.replaceChildren();
  source.textContent = "";
  timing.textContent = "";
  message.textContent = text;
  message.hidden = false;
}

function showPhoto(url, alt, sample = null) {
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = url.startsWith("blob:") ? url : null;
  photo.src = url;
  photo.alt = alt;
  for (const button of samples) {
    button.setAttribute("aria-pressed", String(button.dataset.sample === sample));
  }
}

// Redrawing also drops the camera's hidden data, such as where it was taken.
async function shrink(original) {
  const bitmap = await createImageBitmap(original);
  const { width, height } = bitmap;
  const scale = Math.min(1, SHORT_SIDE / Math.min(width, height), LONG_SIDE / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const context = canvas.getContext("2d");
  context.fillStyle = "#fff"; // JPEG has no transparency.
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
  if (!blob) throw new Error("could not encode");
  return blob;
}

function problemFor(response) {
  if (response.status === 429) {
    const seconds = Number(response.headers.get("retry-after")) || 60;
    return `That's the limit for now. Try again in ${seconds} second${seconds === 1 ? "" : "s"}.`;
  }
  if (response.status === 503) return "The server is busy with other photos. Try again in a moment.";
  if ([400, 413, 415].includes(response.status)) return "The server couldn't read that photo. Try a different JPG or PNG.";
  return "The server couldn't finish that one. Try again.";
}

async function predict(blob, turn) {
  stage.dataset.busy = "";
  guesses.replaceChildren();
  message.hidden = true;
  timing.textContent = "";
  source.textContent = "Looking…";
  const started = performance.now();
  try {
    const response = await fetch(`${API}/demo/predict`, {
      method: "POST", body: blob, headers: { "content-type": "image/jpeg" },
      signal: AbortSignal.timeout(PREDICT_TIMEOUT_MS),
    });
    const result = response.ok ? await response.json() : null;
    if (turn !== current) return;
    if (!result) return showProblem(problemFor(response));
    const total = Math.round(performance.now() - started);
    showGuesses(result.predictions, "Live result",
      `${Math.round(result.latency_ms)} ms on the server, ${total} ms including the trip there and back`);
  } catch {
    if (turn !== current) return;
    showProblem("The server didn't answer. It may have just been switched off.");
    checkServer();
  } finally {
    if (turn === current) delete stage.dataset.busy;
  }
}

async function useFile(original) {
  if (!original || !online) return;
  const turn = ++current;
  delete stage.dataset.busy;
  let small;
  try {
    small = await shrink(original);
  } catch {
    if (turn === current) showProblem("Your browser couldn't open that file. Try a JPG or PNG photo.");
    return;
  }
  if (turn !== current) return;
  showPhoto(URL.createObjectURL(small), "Your photo");
  await predict(small, turn);
}

function showSaved(name) {
  delete stage.dataset.busy;
  if (saved[name]) showGuesses(saved[name].predictions, "Saved result", "Recorded earlier from the same model on the GPU server");
  else showProblem("The saved result for this sample didn't load. Reload the page to try again.");
}

async function useSample(name) {
  const turn = ++current;
  const url = `samples/${name}.jpg`;
  showPhoto(url, `Sample photo: ${name}`, name);
  if (!online) return showSaved(name);
  try {
    const blob = await (await fetch(url)).blob();
    if (turn === current) await predict(blob, turn);
  } catch {
    if (turn === current) showSaved(name);
  }
}

choose.addEventListener("click", () => file.click());
file.addEventListener("change", () => {
  useFile(file.files[0]);
  file.value = ""; // So choosing the same photo again still counts.
});
for (const button of samples) button.addEventListener("click", () => useSample(button.dataset.sample));

// Dropping anywhere works; otherwise a near miss would open the file instead.
let depth = 0;
const hasFiles = (event) => event.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (event) => {
  if (hasFiles(event) && online) { depth += 1; stage.dataset.drag = ""; }
});
addEventListener("dragleave", (event) => {
  if (hasFiles(event) && online && --depth <= 0) { depth = 0; delete stage.dataset.drag; }
});
addEventListener("dragover", (event) => { if (hasFiles(event)) event.preventDefault(); });
addEventListener("drop", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  depth = 0;
  delete stage.dataset.drag;
  if (online) useFile(event.dataTransfer.files[0]);
});
addEventListener("paste", (event) => useFile(event.clipboardData?.files[0]));

try {
  saved = await (await fetch("samples/results.json")).json();
} catch { /* showSaved explains it. */ }
if (current === 0) showSaved("cat");
await checkServer();
setInterval(() => { if (!document.hidden) checkServer(); }, RECHECK_MS);
