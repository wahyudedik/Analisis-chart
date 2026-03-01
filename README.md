# Automated Trading Chart Analysis System

Sistem analisis chart perdagangan otomatis berbasis Python yang menggunakan Machine Learning (CNN, LSTM) dan integrasi Ollama Local untuk analisis teknis dan visual.

## Fitur Utama
- **Ekstraksi Fitur Visual**: Menggunakan ResNet50 (CNN) untuk mengenali pola visual pada chart.
- **Prediksi Harga**: Menggunakan LSTM untuk analisis time series data harga historis.
- **Analisis AI Lokal**: Integrasi dengan Ollama (Llama3-Vision) untuk analisis berbasis Natural Language Processing dan Computer Vision.
- **Manajemen Risiko**: Otomatisasi Stop Loss (SL) dan Take Profit (TP).
- **Backtesting Engine**: Mensimulasikan strategi pada data historis.
- **Reporting**: Export hasil analisis ke format PDF dan Excel.
- **Visualisasi**: Grafik harga dengan sinyal Buy/Sell yang informatif.

## Struktur Proyek
- `core/`: Modul utama untuk pemrosesan gambar, time series, dan integrasi AI.
- `config/`: File konfigurasi parameter trading dan model.
- `backtest/`: Engine untuk pengujian strategi.
- `utils/`: Utilitas untuk logging, visualisasi, dan ekspor data.
- `tests/`: Unit testing untuk memastikan kualitas kode.

## Cara Penggunaan
1. Pastikan Ollama sudah terinstal dan berjalan secara lokal.
2. Install dependensi: `pip install -r requirements.txt`
3. Sesuaikan parameter di `config/config.yaml`.
4. Jalankan aplikasi utama: `python main.py`

## Persyaratan Sistem
- Python 3.8+
- PyTorch / TensorFlow
- OpenCV
- Ollama (dengan model llama3-vision)
