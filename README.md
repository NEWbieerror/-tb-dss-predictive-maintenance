# SPK Predictive Maintenance — FMEA-AI Dashboard

> **Tugas Besar Sistem Pendukung Keputusan**  
> Dataset: AI4I 2020 Predictive Maintenance (UCI Machine Learning Repository)

---

## 📁 Struktur File Proyek

```
Tugas DSS/
├── app.py                  ← Aplikasi utama Streamlit
├── ai4i2020.csv            ← Dataset sensor mesin (WAJIB ADA)
├── requirements.txt        ← Daftar library Python yang dibutuhkan
├── Laporan_TB_DSS.md       ← Laporan teknis lengkap
├── Presentasi_TB_DSS.html  ← Slide presentasi (buka di browser)
└── README.md               ← Panduan ini
```

---

## ⚙️ Cara Menjalankan Aplikasi (Reproducible Setup)

### Prasyarat
- **Python 3.10 atau lebih baru** — unduh dari https://python.org
- **pip** (biasanya sudah ikut Python)

### Langkah 1 — Clone / Salin folder proyek
Pastikan folder berisi file `app.py` dan `ai4i2020.csv` berada **di lokasi yang sama**.

### Langkah 2 — Install dependencies
Buka terminal (Command Prompt / PowerShell) di folder proyek, lalu jalankan:

```bash
pip install -r requirements.txt
```

> **Tips:** Jika ingin lingkungan terisolasi (direkomendasikan):
> ```bash
> python -m venv venv
> venv\Scripts\activate        # Windows
> pip install -r requirements.txt
> ```

### Langkah 3 — Jalankan aplikasi
```bash
streamlit run app.py
```

Browser akan otomatis terbuka di `http://localhost:8501`

---

## 🗂️ Deskripsi Modul Aplikasi

| Tab | Nama | Fungsi |
|-----|------|--------|
| 1 | 📊 Pemantauan Telemetry | Simulasi real-time sensor mesin dari CSV |
| 2 | 🧠 Performa Model ML | Evaluasi Decision Tree vs Random Forest |
| 3 | ⚙️ Analisis FMEA & Pareto | Kalkulator RPN & diagram Pareto kritis |
| 4 | 🛠️ Mitigasi & Validasi | Validasi keputusan Human-in-the-Loop |
| 5 | 💰 Kelayakan Ekonomi | Simulasi ROI & Payback Period |
| 6 | 📖 Panduan | Ringkasan & panduan penggunaan modul |

---

## 📦 Versi Library yang Digunakan

| Library | Versi |
|---------|-------|
| streamlit | 1.54.0 |
| pandas | 2.3.3 |
| numpy | 2.1.2 |
| plotly | 6.5.2 |

---

## 📊 Dataset

**Nama:** AI4I 2020 Predictive Maintenance Dataset  
**Sumber:** UCI Machine Learning Repository  
**DOI:** https://doi.org/10.24432/C5HS5Q  
**Ukuran:** 10.000 baris × 14 kolom  
**Format:** CSV dengan separator `;` (semicolon)

> ⚠️ File `ai4i2020.csv` **harus berada di folder yang sama dengan `app.py`**.  
> Jika file tidak ditemukan, unggah manual melalui sidebar aplikasi.

---

## 🖥️ Presentasi

Buka file `Presentasi_TB_DSS.html` di browser apapun (Chrome/Edge/Firefox).  
Gunakan tombol `←` `→` atau keyboard untuk navigasi antar slide.

---

## 👤 Informasi Mahasiswa

- **Nama:** Muhammad Farhan  
- **NIM:** 2210933014  
- **Mata Kuliah:** Sistem Pendukung Keputusan  
- **Tahun:** 2025/2026
