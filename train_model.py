"""
Script training lokal opsional yang mengikuti persis pipeline notebook Colab.
Gunakan jika ingin melatih ulang model di komputer lokal (membutuhkan kagglehub & koneksi internet,
atau folder dataset lokal dengan subfolder Normal/ dan Tuberculosis/).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tb_pipeline import FEATURE_NAMES, glcm_features, preprocess, segment_lung

SEED = 42
N_PER_CLASS = 700


def collect_dataset(dataset_dir: Path | None) -> tuple[list[str], list[int]]:
    if dataset_dir is None:
        import kagglehub

        root = Path(kagglehub.dataset_download("tawsifurrahman/tuberculosis-tb-chest-xray-dataset"))
    else:
        root = dataset_dir

    normal = sorted(glob.glob(str(root / "**" / "Normal" / "*.png"), recursive=True))
    tb = sorted(glob.glob(str(root / "**" / "Tuberculosis" / "*.png"), recursive=True))
    if not normal or not tb:
        raise FileNotFoundError(f"Dataset Normal/Tuberculosis tidak ditemukan di {root}")

    rng = np.random.default_rng(SEED)
    n = min(N_PER_CLASS, len(normal), len(tb))
    normal = list(rng.choice(normal, n, replace=False))
    tb = list(rng.choice(tb, n, replace=False))
    paths = normal + tb
    labels = [0] * len(normal) + [1] * len(tb)
    return paths, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Training lokal model Deteksi TBC GLCM + SVM")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Path dataset lokal (opsional)")
    parser.add_argument("--out-dir", type=Path, default=Path("model"), help="Folder output model")
    args = parser.parse_args()

    paths, labels = collect_dataset(args.dataset_dir)
    print(f"Total citra digunakan: {len(paths)}")

    rows = []
    n_fallback = 0
    for idx, (p, y) in enumerate(zip(paths, labels), start=1):
        raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            continue
        _, enh, blur = preprocess(raw)
        mask, ok = segment_lung(blur)
        n_fallback += int(not ok)
        feat = glcm_features(enh, mask)
        feat["label"] = y
        rows.append(feat)
        if idx % 200 == 0 or idx == len(paths):
            print(f"Ekstraksi fitur: {idx}/{len(paths)}")

    df = pd.DataFrame(rows)
    print(f"Segmentasi fallback: {n_fallback} dari {len(df)}")

    x_data = df[FEATURE_NAMES]
    y_data = df["label"]
    x_tr, x_te, y_tr, y_te = train_test_split(
        x_data, y_data, test_size=0.2, stratify=y_data, random_state=SEED
    )

    pipe = Pipeline([("sc", StandardScaler()), ("svm", SVC(class_weight="balanced"))])
    grid = {
        "svm__kernel": ["rbf", "linear"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale", 0.01, 0.1],
    }
    gs = GridSearchCV(
        pipe,
        grid,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="f1",
        n_jobs=-1,
    )
    gs.fit(x_tr, y_tr)
    print("Best params:", gs.best_params_)
    print("Best CV F1 :", round(gs.best_score_, 4))

    y_pred = gs.predict(x_te)
    print("Accuracy :", round(accuracy_score(y_te, y_pred), 4))
    print("Precision:", round(precision_score(y_te, y_pred), 4))
    print("Recall   :", round(recall_score(y_te, y_pred), 4))
    print("F1-score :", round(f1_score(y_te, y_pred), 4))
    print(classification_report(y_te, y_pred, target_names=["Normal", "TBC"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_pipe = gs.best_estimator_
    joblib.dump(best_pipe, args.out_dir / "model_tbc_glcm_svm.joblib")

    svm = best_pipe.named_steps["svm"]
    scaler = best_pipe.named_steps["sc"]
    if svm.kernel == "linear":
        payload = {
            "feature_names": FEATURE_NAMES,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "svm_coef": svm.coef_[0].tolist(),
            "svm_intercept": float(svm.intercept_[0]),
            "best_params": gs.best_params_,
            "best_cv_f1": float(gs.best_score_),
        }
        (args.out_dir / "model_tbc_glcm_svm.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    print(f"Model tersimpan di {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
