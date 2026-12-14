# Tambahkan cell ini di bagian paling bawah notebook Google Colab Anda
# setelah cell GridSearchCV (gs.fit(X_tr, y_tr)) selesai dijalankan.

import json
import joblib
from google.colab import files

best_pipe = gs.best_estimator_
scaler = best_pipe.named_steps["sc"]
svm = best_pipe.named_steps["svm"]

if svm.kernel == "linear":
    payload = {
        "feature_names": list(X.columns),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "svm_coef": svm.coef_[0].tolist(),
        "svm_intercept": float(svm.intercept_[0]),
        "best_params": gs.best_params_,
        "best_cv_f1": float(gs.best_score_),
    }
    with open("model_tbc_glcm_svm.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    files.download("model_tbc_glcm_svm.json")
else:
    joblib.dump(best_pipe, "model_tbc_glcm_svm.joblib")
    files.download("model_tbc_glcm_svm.joblib")
