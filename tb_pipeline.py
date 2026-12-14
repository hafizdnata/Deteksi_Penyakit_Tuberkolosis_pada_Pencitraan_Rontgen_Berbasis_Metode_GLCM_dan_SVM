"""
Pipeline Deteksi Tuberkulosis (TBC) pada Citra Rontgen Dada.
Mengikuti pipeline notebook:
  Resize (256x256) -> CLAHE -> GaussianBlur -> Segmentasi Paru (Otsu + Morfologi)
  -> Ekstraksi Fitur GLCM (12 fitur) -> StandardScaler + SVM
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops
from skimage.segmentation import clear_border

IMG_SIZE = 256
LEVELS = 32
DISTS = [1, 2, 3]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
PROPS = ["contrast", "correlation", "energy", "homogeneity"]
FEATURE_NAMES = [f"{p}_d{d}" for p in PROPS for d in DISTS]


@dataclass
class LoadedModel:
    """Wrapper untuk model SVM (dari .joblib/.pkl atau .json)."""

    kind: str
    model: Any
    source_name: str
    metadata: dict[str, Any]

    def predict_with_score(self, features: dict[str, float]) -> dict[str, Any]:
        """Menghitung prediksi kelas (0=Normal, 1=TBC), skor keputusan, dan probabilitas."""
        ordered = [float(features[name]) for name in FEATURE_NAMES]
        df = pd.DataFrame([ordered], columns=FEATURE_NAMES)

        if self.kind == "json_linear":
            mean = np.asarray(self.metadata["scaler_mean"], dtype=np.float64)
            scale = np.asarray(self.metadata["scaler_scale"], dtype=np.float64)
            coef = np.asarray(self.metadata["svm_coef"], dtype=np.float64)
            intercept = float(self.metadata["svm_intercept"])
            x_scaled = (np.asarray(ordered, dtype=np.float64) - mean) / np.where(scale == 0, 1.0, scale)
            score = float(np.dot(x_scaled, coef) + intercept)
            pred = 1 if score >= 0.0 else 0
            prob_tb = _sigmoid(score)
        else:
            pred = int(self.model.predict(df)[0])
            if hasattr(self.model, "decision_function"):
                raw = self.model.decision_function(df)
                score = float(np.ravel(raw)[0])
            else:
                score = 1.0 if pred == 1 else -1.0

            if hasattr(self.model, "predict_proba"):
                try:
                    proba = self.model.predict_proba(df)[0]
                    prob_tb = float(proba[1])
                except Exception:
                    prob_tb = _sigmoid(score)
            else:
                prob_tb = _sigmoid(score)

        prob_normal = 1.0 - prob_tb
        confidence = prob_tb if pred == 1 else prob_normal
        return {
            "prediction": pred,
            "label": "TBC" if pred == 1 else "Normal",
            "decision_score": round(score, 4),
            "probability_tb": round(prob_tb * 100.0, 2),
            "probability_normal": round(prob_normal * 100.0, 2),
            "confidence": round(confidence * 100.0, 2),
        }


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def load_model_file(model_path: Path) -> LoadedModel:
    """Memuat model terlatih dari .json atau .joblib/.pkl."""
    suffix = model_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        required = {"scaler_mean", "scaler_scale", "svm_coef", "svm_intercept"}
        if not required.issubset(payload.keys()):
            missing = ", ".join(sorted(required - set(payload.keys())))
            raise ValueError(f"Format JSON model tidak lengkap. Field hilang: {missing}")
        return LoadedModel(
            kind="json_linear",
            model=payload,
            source_name=model_path.name,
            metadata=payload,
        )

    obj = joblib.load(model_path)
    meta: dict[str, Any] = {}
    if isinstance(obj, dict) and "model" in obj:
        meta = {k: v for k, v in obj.items() if k != "model"}
        obj = obj["model"]
    if not hasattr(obj, "predict"):
        raise ValueError("File model tidak memiliki metode predict().")
    return LoadedModel(
        kind="sklearn",
        model=obj,
        source_name=model_path.name,
        metadata=meta,
    )


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode byte citra menjadi array grayscale OpenCV."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("File gambar tidak dapat dibaca. Gunakan format PNG, JPG, atau JPEG.")
    return img


def preprocess(img_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize ke 256x256, tingkatkan kontras dengan CLAHE, dan haluskan dengan GaussianBlur."""
    img = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
    enh = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    blur = cv2.GaussianBlur(enh, (5, 5), 0)
    return img, enh, blur


def segment_lung(blur: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return (mask, ok). Paru = area gelap -> Otsu, buang background tepi, ambil 2 komponen terbesar."""
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = blur < t
    m = clear_border(m)
    m = ndi.binary_opening(m, structure=np.ones((5, 5)), iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return np.ones_like(blur, dtype=bool), False
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = np.argsort(sizes)[::-1][:2] + 1
    m = np.isin(lab, keep)
    m = ndi.binary_closing(m, structure=np.ones((7, 7)), iterations=2)
    m = ndi.binary_fill_holes(m)
    frac = float(m.mean())
    if not (0.10 < frac < 0.60):
        return np.ones_like(blur, dtype=bool), False
    return m, True


def glcm_features(enh: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Ekstraksi 12 fitur tekstur GLCM pada ROI paru."""
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    roi, mk = enh[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    q = (roi.astype(np.float32) / 256.0 * (LEVELS - 1)).astype(np.uint8) + 1
    q[~mk] = 0
    g = graycomatrix(q, DISTS, ANGLES, levels=LEVELS, symmetric=True, normed=False)
    g = g[1:, 1:].astype(np.float64)
    g /= g.sum(axis=(0, 1), keepdims=True) + 1e-12
    f: dict[str, float] = {}
    for p in PROPS:
        v = graycoprops(g, p)
        for i, d in enumerate(DISTS):
            f[f"{p}_d{d}"] = float(v[i].mean())
    return f


def _encode_png_data_url(img_bgr_or_gray: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr_or_gray)
    if not ok:
        raise RuntimeError("Gagal mengkodekan gambar hasil pemrosesan.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_overlay(enh: np.ndarray, mask: np.ndarray, seg_ok: bool) -> tuple[np.ndarray, np.ndarray]:
    """Buat visualisasi mask biner dan overlay ROI paru berwarna pada citra CLAHE."""
    mask_u8 = (mask.astype(np.uint8) * 255)
    overlay = cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)
    tint = overlay.copy()
    if seg_ok:
        tint[mask] = (230, 175, 45)  # biru/cyan lembut untuk ROI paru
        overlay = cv2.addWeighted(overlay, 0.68, tint, 0.32, 0)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 215, 255), 2)
    else:
        tint[:, :] = (60, 170, 240)
        overlay = cv2.addWeighted(overlay, 0.85, tint, 0.15, 0)
    return mask_u8, overlay


def analyze_xray(image_bytes: bytes, loaded_model: LoadedModel | None) -> dict[str, Any]:
    """Jalankan seluruh pipeline deteksi TBC dari bytes citra rontgen."""
    raw_gray = decode_image_bytes(image_bytes)
    img, enh, blur = preprocess(raw_gray)
    mask, seg_ok = segment_lung(blur)
    features = glcm_features(enh, mask)
    mask_u8, overlay = _build_overlay(enh, mask, seg_ok)

    lung_area_pct = round(float(mask.mean()) * 100.0, 2)
    result: dict[str, Any] = {
        "segmentation": {
            "ok": seg_ok,
            "status": "Segmentasi Paru Berhasil" if seg_ok else "Fallback Seluruh Citra (Kontras Rendah/Mask di Luar 10%-60%)",
            "lung_area_percent": lung_area_pct,
        },
        "features": {k: round(v, 6) for k, v in features.items()},
        "images": {
            "original_resized": _encode_png_data_url(img),
            "clahe": _encode_png_data_url(enh),
            "mask": _encode_png_data_url(mask_u8),
            "overlay": _encode_png_data_url(overlay),
        },
        "model_loaded": loaded_model is not None,
        "model_source": loaded_model.source_name if loaded_model else None,
    }

    if loaded_model is not None:
        result["prediction"] = loaded_model.predict_with_score(features)
    else:
        result["prediction"] = None

    return result
