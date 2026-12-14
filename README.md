# Website Deteksi Tuberkulosis (TBC) pada Citra Rontgen Dada

Implementasi web dari pipeline notebook [deteksi_tbc_glcm_svm (1).ipynb](deteksi_tbc_glcm_svm%20%281%29.ipynb) (Universitas Airlangga — FTMM — TRKB).

## Alur Metode
1. **Preprocessing**: Resize `256×256`, konversi grayscale, peningkatan kontras **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8,8)`), dan **Gaussian Blur** `(5,5)`.
2. **Segmentasi Paru**: Threshold **Otsu** (`blur < t`), `clear_border`, morphological opening, memilih 2 komponen terbesar, morphological closing, `binary_fill_holes`, serta fallback ke seluruh citra bila area mask di luar `10%–60%`.
3. **Ekstraksi Fitur GLCM**: 12 fitur (`contrast`, `correlation`, `energy`, `homogeneity`) pada jarak `d = [1, 2, 3]`, rata-rata 4 arah (`0°`, `45°`, `90°`, `135°`), 32 gray levels.
4. **Klasifikasi SVM**: `StandardScaler` + `SVC(class_weight="balanced")`.

## Cara Menjalankan Website
1. Pastikan dependensi terpasang:
   ```powershell
   python -m pip install -r requirements.txt
   ```
2. Jalankan server:
   - Klik dua kali `start_web.bat`, **atau**
   - Jalankan di terminal:
     ```powershell
     python app.py
     ```
3. Buka browser di `http://127.0.0.1:5000`.

## Menghubungkan Model Terlatih dari Google Colab
Notebook Colab belum menyimpan file bobot model ke disk. Agar website langsung mengeluarkan klasifikasi **Normal / TBC**:
1. Buka notebook Colab Anda, tambahkan isi file `colab_export_snippet.py` di cell paling bawah, lalu jalankan untuk mengunduh `model_tbc_glcm_svm.json` (atau `.joblib`).
2. Unggah file tersebut langsung melalui panel **Koneksi Model SVM dari Google Colab** di website (atau letakkan ke folder `model/`).

## Training Lokal (Opsional)
Jika ingin melatih model langsung di komputer lokal:
```powershell
python train_model.py
```
(atau dengan folder dataset lokal: `python train_model.py --dataset-dir path/ke/dataset`)
