"""
Web Server Flask untuk Deteksi Tuberkulosis (TBC) pada Citra Rontgen Dada
menggunakan Segmentasi Paru, Ekstraksi Fitur GLCM, dan Klasifikasi SVM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from tb_pipeline import LoadedModel, analyze_xray, load_model_file

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
ALLOWED_MODEL_EXTS = {".json", ".joblib", ".pkl"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB max

_ACTIVE_MODEL: Optional[LoadedModel] = None


def discover_initial_model() -> Optional[LoadedModel]:
    """Cari file model terlatih otomatis di folder model/ atau root proyek."""
    search_dirs = [MODEL_DIR, BASE_DIR]
    candidates: list[Path] = []
    for folder in search_dirs:
        for ext in (".json", ".joblib", ".pkl"):
            candidates.extend(sorted(folder.glob(f"*{ext}")))

    for path in candidates:
        if path.name.lower().startswith("package"):
            continue
        try:
            return load_model_file(path)
        except Exception:
            continue
    return None


_ACTIVE_MODEL = discover_initial_model()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    return jsonify(
        {
            "model_loaded": _ACTIVE_MODEL is not None,
            "model_source": _ACTIVE_MODEL.source_name if _ACTIVE_MODEL else None,
            "model_kind": _ACTIVE_MODEL.kind if _ACTIVE_MODEL else None,
        }
    )


@app.post("/api/upload-model")
def api_upload_model():
    global _ACTIVE_MODEL
    if "model" not in request.files:
        return jsonify({"error": "File model tidak ditemukan pada request."}), 400

    file = request.files["model"]
    if not file.filename:
        return jsonify({"error": "Nama file model kosong."}), 400

    filename = secure_filename(file.filename)
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_MODEL_EXTS:
        return (
            jsonify({"error": "Format model harus .json, .joblib, atau .pkl."}),
            400,
        )

    dest = MODEL_DIR / filename
    file.save(dest)
    try:
        loaded = load_model_file(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        return jsonify({"error": f"Gagal memuat model: {exc}"}), 400

    _ACTIVE_MODEL = loaded
    return jsonify(
        {
            "message": f"Model '{loaded.source_name}' berhasil dimuat dan diaktifkan.",
            "model_loaded": True,
            "model_source": loaded.source_name,
            "model_kind": loaded.kind,
        }
    )


@app.post("/api/predict")
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "Silakan pilih file gambar rontgen terlebih dahulu."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Nama file gambar kosong."}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        return (
            jsonify({"error": "Format gambar tidak didukung. Gunakan PNG, JPG, JPEG, BMP, atau WEBP."}),
            400,
        )

    image_bytes = file.read()
    if not image_bytes:
        return jsonify({"error": "File gambar kosong."}), 400

    try:
        result = analyze_xray(image_bytes, _ACTIVE_MODEL)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Terjadi kesalahan saat memproses citra: {exc}"}), 500

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
