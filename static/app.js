const dropzone = document.getElementById("dropzone");
const xrayInput = document.getElementById("xrayInput");
const dropzoneEmpty = document.getElementById("dropzoneEmpty");
const previewWrapper = document.getElementById("previewWrapper");
const previewImage = document.getElementById("previewImage");
const previewFileName = document.getElementById("previewFileName");
const analyzeBtn = document.getElementById("analyzeBtn");
const resetBtn = document.getElementById("resetBtn");
const predictAlert = document.getElementById("predictAlert");

const outputEmptyState = document.getElementById("outputEmptyState");
const outputLoading = document.getElementById("outputLoading");
const resultContent = document.getElementById("resultContent");
const diagnosisBanner = document.getElementById("diagnosisBanner");
const diagnosisLabel = document.getElementById("diagnosisLabel");
const diagnosisDesc = document.getElementById("diagnosisDesc");
const confidenceValue = document.getElementById("confidenceValue");
const decisionScore = document.getElementById("decisionScore");
const probSection = document.getElementById("probSection");
const probNormalText = document.getElementById("probNormalText");
const probTbText = document.getElementById("probTbText");
const probNormalBar = document.getElementById("probNormalBar");
const probTbBar = document.getElementById("probTbBar");
const segStatusText = document.getElementById("segStatusText");
const lungAreaText = document.getElementById("lungAreaText");

const visualsSection = document.getElementById("visualsSection");
const imgOriginal = document.getElementById("imgOriginal");
const imgClahe = document.getElementById("imgClahe");
const imgMask = document.getElementById("imgMask");
const imgOverlay = document.getElementById("imgOverlay");

const glcmSection = document.getElementById("glcmSection");
const glcmTableBody = document.getElementById("glcmTableBody");

const modelStatusDot = document.getElementById("modelStatusDot");
const modelStatusText = document.getElementById("modelStatusText");

let selectedFile = null;

function showAlert(el, message, type) {
  el.textContent = message;
  el.className = `alert ${type}`;
  el.classList.remove("hidden");
}

function hideAlert(el) {
  el.classList.add("hidden");
  el.textContent = "";
}

async function refreshModelStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.model_loaded) {
      modelStatusDot.className = "status-dot ready";
      modelStatusText.textContent = "Model SVM Siap";
    } else {
      modelStatusDot.className = "status-dot missing";
      modelStatusText.textContent = "Model Belum Tersedia";
    }
  } catch {
    modelStatusDot.className = "status-dot missing";
    modelStatusText.textContent = "Status Server Error";
  }
}

function handleSelectedImage(file) {
  if (!file) return;
  selectedFile = file;
  hideAlert(predictAlert);

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewFileName.textContent = `${file.name} (${Math.round(file.size / 1024)} KB)`;
    dropzoneEmpty.classList.add("hidden");
    previewWrapper.classList.remove("hidden");
    analyzeBtn.disabled = false;
    resetBtn.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

dropzone.addEventListener("click", () => xrayInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    xrayInput.click();
  }
});

xrayInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleSelectedImage(e.target.files[0]);
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    handleSelectedImage(e.dataTransfer.files[0]);
  }
});

resetBtn.addEventListener("click", () => {
  selectedFile = null;
  xrayInput.value = "";
  previewImage.src = "";
  dropzoneEmpty.classList.remove("hidden");
  previewWrapper.classList.add("hidden");
  analyzeBtn.disabled = true;
  resetBtn.classList.add("hidden");
  hideAlert(predictAlert);

  resultContent.classList.add("hidden");
  outputEmptyState.classList.remove("hidden");
  visualsSection.classList.add("hidden");
  glcmSection.classList.add("hidden");
});

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  hideAlert(predictAlert);
  outputEmptyState.classList.add("hidden");
  resultContent.classList.add("hidden");
  outputLoading.classList.remove("hidden");
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Gagal menganalisis citra.");
    }
    renderPredictionResult(data);
  } catch (err) {
    outputEmptyState.classList.remove("hidden");
    showAlert(predictAlert, err.message, "error");
  } finally {
    outputLoading.classList.add("hidden");
    analyzeBtn.disabled = false;
  }
});

function renderPredictionResult(data) {
  resultContent.classList.remove("hidden");
  visualsSection.classList.remove("hidden");
  glcmSection.classList.remove("hidden");

  if (data.prediction) {
    const pred = data.prediction;
    const isTb = pred.prediction === 1;
    diagnosisBanner.className = `diagnosis-banner ${isTb ? "tb" : "normal"}`;
    diagnosisLabel.textContent = isTb ? "TERINDIKASI TBC" : "TIDAK TBC (NORMAL)";
    diagnosisDesc.textContent = isTb
      ? "Pola tekstur GLCM pada ROI paru menunjukkan kecenderungan Tuberkulosis."
      : "Pola tekstur GLCM pada ROI paru berada dalam kategori Normal (Tidak TBC).";
    confidenceValue.textContent = `${pred.confidence}%`;
    decisionScore.textContent = `Skor SVM: ${pred.decision_score}`;

    probSection.classList.remove("hidden");
    probNormalText.textContent = `${pred.probability_normal}%`;
    probTbText.textContent = `${pred.probability_tb}%`;
    probNormalBar.style.width = `${pred.probability_normal}%`;
    probTbBar.style.width = `${pred.probability_tb}%`;
  } else {
    diagnosisBanner.className = "diagnosis-banner pending-model";
    diagnosisLabel.textContent = "Model SVM Belum Tersedia";
    diagnosisDesc.textContent =
      "Jalankan train_model.py atau taruh file model ke folder model/ untuk mengaktifkan klasifikasi TBC / Tidak TBC.";
    confidenceValue.textContent = "-";
    decisionScore.textContent = "Skor SVM: -";
    probSection.classList.add("hidden");
  }

  segStatusText.textContent = data.segmentation.status;
  lungAreaText.textContent = `${data.segmentation.lung_area_percent}% dari citra`;

  imgOriginal.src = data.images.original_resized;
  imgClahe.src = data.images.clahe;
  imgMask.src = data.images.mask;
  imgOverlay.src = data.images.overlay;

  const props = [
    ["Contrast", "contrast"],
    ["Correlation", "correlation"],
    ["Energy", "energy"],
    ["Homogeneity", "homogeneity"],
  ];

  glcmTableBody.innerHTML = props
    .map(([title, key]) => {
      const f = data.features;
      return `
        <tr>
          <td><strong>${title}</strong></td>
          <td>${Number(f[`${key}_d1`]).toFixed(6)}</td>
          <td>${Number(f[`${key}_d2`]).toFixed(6)}</td>
          <td>${Number(f[`${key}_d3`]).toFixed(6)}</td>
        </tr>
      `;
    })
    .join("");
}

refreshModelStatus();
