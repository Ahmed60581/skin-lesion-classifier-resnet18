const drop = document.getElementById("drop");
const fileInput = document.getElementById("file");
const preview = document.getElementById("preview");
const runButton = document.getElementById("run");
const clearButton = document.getElementById("clear");
const statusEl = document.getElementById("status");
const banner = document.getElementById("banner");
const bannerText = document.getElementById("banner-text");
const emptyState = document.getElementById("empty");
const resultEl = document.getElementById("result");
const verdictEl = document.getElementById("verdict");
const scoreText = document.getElementById("score-text");
const gaugeFill = document.getElementById("gauge-fill");
const gaugeMark = document.getElementById("gauge-mark");
const gaugeThreshold = document.getElementById("gauge-threshold");
const explanationEl = document.getElementById("explanation");
const shot = document.getElementById("shot");
const shotCaption = document.getElementById("shot-caption");
const metaScore = document.getElementById("meta-score");
const metaThreshold = document.getElementById("meta-threshold");
const metaAnswer = document.getElementById("meta-answer");
const tabs = Array.from(document.querySelectorAll(".tab"));

const state = { file: null, objectUrl: null, heatmap: null, answer: null };

function setStatus(text, kind) {
  statusEl.textContent = text || "";
  statusEl.className = "status" + (kind ? " is-" + kind : "");
}

function showBanner(text) {
  bannerText.textContent = text;
  banner.hidden = false;
}

function setImage(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus("That file is not an image.", "error");
    return;
  }
  state.file = file;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = URL.createObjectURL(file);
  preview.src = state.objectUrl;
  preview.hidden = false;
  drop.classList.add("has-image");
  drop.querySelector(".drop-inner").hidden = true;
  runButton.disabled = false;
  clearButton.disabled = false;
  setStatus("Ready. Press Analyse.");
  resultEl.hidden = true;
  emptyState.hidden = false;
}

function clearAll() {
  state.file = null;
  state.heatmap = null;
  state.answer = null;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = null;
  fileInput.value = "";
  preview.removeAttribute("src");
  preview.hidden = true;
  drop.classList.remove("has-image");
  drop.querySelector(".drop-inner").hidden = false;
  runButton.disabled = true;
  clearButton.disabled = true;
  resultEl.hidden = true;
  emptyState.hidden = false;
  setStatus("");
}

function setView(view) {
  tabs.forEach((tab) => {
    const on = tab.dataset.view === view;
    tab.classList.toggle("is-on", on);
    tab.setAttribute("aria-selected", String(on));
  });
  if (view === "original") {
    shot.src = state.objectUrl;
    shot.alt = "Uploaded dermoscopic image";
    shotCaption.textContent = "The image as uploaded.";
  } else if (state.heatmap) {
    shot.src = state.heatmap;
    shot.alt = "Grad-CAM heat map over the uploaded image";
    shotCaption.textContent = "Grad-CAM on the last convolutional block. Warmer means more influence on the answer.";
  }
}

function render(data) {
  const malignant = data.answer === "malignant";
  state.heatmap = data.heatmap;
  state.answer = data.answer;
  verdictEl.textContent = data.answer;
  verdictEl.className = "verdict " + (malignant ? "is-malignant" : "is-benign");
  const percent = Math.round(data.score * 1000) / 10;
  scoreText.textContent = percent.toFixed(1) + "% malignant";
  gaugeFill.style.width = Math.max(2, percent) + "%";
  gaugeFill.className = "gauge-fill" + (malignant ? " is-malignant" : "");
  gaugeMark.style.left = data.threshold * 100 + "%";
  gaugeThreshold.textContent = "threshold " + data.threshold.toFixed(2);
  explanationEl.textContent = data.explanation;
  metaScore.textContent = data.score.toFixed(4);
  metaThreshold.textContent = data.threshold.toFixed(2);
  metaAnswer.textContent = data.answer;
  emptyState.hidden = true;
  resultEl.hidden = false;
  setView("heatmap");
}

async function analyse() {
  if (!state.file) return;
  runButton.disabled = true;
  setStatus("Scoring…", "busy");
  const body = new FormData();
  body.append("file", state.file);
  try {
    const response = await fetch("predict", { method: "POST", body });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = data && data.detail ? data.detail : "The server returned " + response.status + ".";
      setStatus(detail, "error");
      showBanner(detail);
      return;
    }
    render(data);
    setStatus("Scored.");
  } catch (error) {
    const message =
      location.protocol === "file:"
        ? "This page is open from disk, so it has no API to call. Start it with: uvicorn main:app --port 8000 and open http://127.0.0.1:8000."
        : "The API did not answer. Check that the server is running and reload.";
    setStatus("Backend not reachable.", "error");
    showBanner(message);
  } finally {
    runButton.disabled = !state.file;
  }
}

drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => setImage(fileInput.files[0]));
["dragenter", "dragover"].forEach((name) =>
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("is-over");
  })
);
["dragleave", "drop"].forEach((name) =>
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("is-over");
  })
);
drop.addEventListener("drop", (event) => {
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (file) setImage(file);
});
runButton.addEventListener("click", analyse);
clearButton.addEventListener("click", clearAll);
tabs.forEach((tab) => tab.addEventListener("click", () => setView(tab.dataset.view)));

if (location.protocol === "file:") {
  showBanner("This page is open from disk, so there is no API behind it. Start the app with uvicorn main:app --port 8000 and open http://127.0.0.1:8000.");
}
