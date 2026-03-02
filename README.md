# 📈 Smart Chart Analyzer PRO (Offline & Hybrid AI)

Sistem analisis chart trading tingkat lanjut yang menggabungkan kekuatan **Computer Vision**, **Machine Learning**, dan **Generative AI** untuk memberikan rekomendasi investasi yang profesional dan akurat bagi pasar modal Indonesia (IDX).

## 🚀 Fitur Unggulan

- **Hybrid AI Vision**: Menggunakan **Gemini 1.5 Flash API** (Utama) dan **Ollama/Llava** (Lokal) untuk mendeteksi simbol saham, nama perusahaan, dan pola chart secara otomatis.
- **Analisis "Chief Strategist"**: Laporan teknikal mendalam yang mencakup Psikologi Candlestick, Analisis Volume, Support/Resistance, dan Action Plan profesional.
- **Dataset ML Builder**: Sistem otomatis yang menyimpan:
  - 📸 Gambar asli chart ke `data/ml_images/`.
  - 📊 Data teknikal (OHLCV + Indicators) ke `data/processed/`.
  - 📝 Label validasi user (Ground Truth) untuk training model masa depan.
- **Admin & Monitoring Dashboard**: Pantau akurasi model secara real-time, ekspor data training ke CSV, dan jalankan backup tahunan terenkripsi.
- **Backtesting Engine**: Uji strategi Anda pada data historis 5 tahun terakhir untuk memvalidasi tingkat kemenangan (Win Rate).
- **Auto-Sync IDX**: Sinkronisasi otomatis antara deteksi gambar dengan data riil dari Yahoo Finance.

## 🛠️ Teknologi yang Digunakan

- **Frontend**: Streamlit (Dashboard interaktif)
- **AI Engines**: Google Gemini API, Ollama (Llava/Llama3)
- **Deep Learning**: PyTorch (LSTM untuk prediksi harga), ResNet50 (CNN untuk fitur visual)
- **Data Science**: Pandas, Pandas-TA (Analisis teknikal), Plotly (Visualisasi)
- **Data Provider**: yfinance (Real-time & Historical data)

## 📋 Persyaratan Sistem

- Python 3.9 - 3.11
- Koneksi internet (untuk Gemini API & yfinance)
- **Ollama** (Opsional, jika ingin menjalankan model lokal sepenuhnya)

## ⚙️ Instalasi & Persiapan

1. **Clone Repository**:
   ```bash
   git clone <repository-url>
   cd "analisis chart"
   ```

2. **Setup Virtual Environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install Dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Konfigurasi API**:
   Buka `config/config.yaml` dan masukkan API Key Gemini Anda:
   ```yaml
   gemini:
     api_key: "YOUR_API_KEY_HERE"
     model: "gemini-1.5-flash"
   ```

## 🚀 Cara Penggunaan

Jalankan aplikasi melalui terminal: 
```bash
streamlit run app.py
.venv\Scripts\streamlit.exe run app.py
```

1. **Tab Analisis**: Upload gambar chart trading Anda.
2. **Jalankan AI**: Klik "Jalankan Analisis AI Vision" untuk mendapatkan laporan profesional.
3. **Validasi**: Berikan feedback (Benar/Salah) untuk membantu sistem mengumpulkan data training ML.
4. **Dashboard Admin**: Gunakan tab Admin untuk memantau performa dan mengelola dataset.

## 📁 Struktur Proyek Terorganisir

- `app.py`: Entry point aplikasi Streamlit.
- `core/`: Logika inti AI (Gemini, Ollama, ML Manager, Signal Generator).
- `data/`:
  - `ml_images/`: Koleksi gambar untuk training ML.
  - `processed/`: Koleksi data teknikal CSV yang sudah diproses.
  - `ml_training_data.csv`: Database utama dataset ML.
- `utils/`: Provider data, visualizer, dan logger.
- `backtest/`: Mesin pengujian strategi historis.

## ⚠️ Disclaimer

Aplikasi ini adalah alat bantu analisis berbasis AI. Segala keputusan investasi tetap menjadi tanggung jawab penuh pengguna. Selalu gunakan manajemen risiko yang bijak dalam trading.
