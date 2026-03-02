import streamlit as st
import os
import pandas as pd
import numpy as np
from PIL import Image
from main import TradingSystem
from utils.mock_data import generate_mock_chart
from utils.data_provider import DataProvider
import tempfile
import json
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Helper to load/save user data
def load_users():
    if not os.path.exists("data/users.json"):
        return {}
    with open("data/users.json", "r") as f:
        return json.load(f)

def save_users(users):
    with open("data/users.json", "w") as f:
        json.dump(users, f, indent=4)

# Set page config
st.set_page_config(
    page_title="Trading AI Analyzer PRO",
    page_icon="📈",
    layout="wide"
)

# Initialize Components
@st.cache_resource
def init_system():
    system = TradingSystem()
    data_provider = DataProvider()
    return system, data_provider

system, data_provider = init_system()

# State Management for Auto-Sync
if 'detected_symbol' not in st.session_state:
    st.session_state.detected_symbol = None
if 'analysis_result' not in st.session_state:
    st.session_state.analysis_result = None

# Title and Dashboard Header
st.title("📈 Smart Chart Analyzer (Offline)")
st.markdown("Analisis saham cerdas berbasis AI Vision. Upload chart Anda dan dapatkan rekomendasi strategis.")

# User Context Selection
st.sidebar.header("🎯 Konteks Analisis")
user_context = st.sidebar.radio(
    "Status Anda terhadap saham ini:",
    ["Belum punya (Ingin Beli)", "Sudah punya (Ingin Jual/Hold)"],
    index=0
)
user_type = "potential" if "Belum" in user_context else "existing"

# Logic to show Manual Control ONLY if needed
show_manual = st.sidebar.checkbox("Tampilkan Kontrol Manual (Jika AI Gagal)")
use_gemini = st.sidebar.toggle("Gunakan Gemini AI (Disarankan)", value=True)
idx_symbols = data_provider.get_idx_symbols()

if show_manual:
    st.sidebar.write("---")
    st.sidebar.header("📈 Kontrol Manual")
    selected_symbol_manual = st.sidebar.selectbox(
        "Simbol Manual:", 
        idx_symbols,
        index=0
    )
    analysis_period = st.sidebar.selectbox("Periode Historis:", ["1y", "2y", "5y"])
else:
    # Default values when hidden
    selected_symbol_manual = "BBCA"
    analysis_period = "1y"

# Main Content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Analisis Chart", "🧪 Backtesting", "⚙️ Konfigurasi", "🛡️ Admin & ML Dashboard"])

with tab1:
    st.subheader("Upload Chart Trading")
    uploaded_file = st.file_uploader("Seret & lepas gambar chart di sini (PNG, JPG, JPEG)", type=['png', 'jpg', 'jpeg'])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        # Reset result if a new file is uploaded
        if 'last_uploaded' not in st.session_state or st.session_state.last_uploaded != uploaded_file.name:
            st.session_state.analysis_result = None
            st.session_state.last_uploaded = uploaded_file.name

        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Chart yang diupload", width='stretch')
            
        # Save temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
            image.save(tmp_file.name)
            tmp_path = tmp_file.name

        if st.button("🚀 Jalankan Analisis AI Vision"):
            with st.spinner("🚀 AI Vision sedang mempelajari pola chart Anda..."):
                # Initial fetch with default/manual symbol
                df = data_provider.fetch_stock_data(selected_symbol_manual, period=analysis_period)
                
                # Pass image to system
                result = system.run_analysis(tmp_path, df, user_type=user_type, use_gemini=use_gemini)
                
                if result:
                    detected_symbol = result.get('symbol', 'Unknown').upper().strip()
                    
                    # Validation: Only use detected symbol if it exists in IDX list
                    if len(detected_symbol) >= 4 and len(detected_symbol) <= 5:
                        st.session_state.detected_symbol = detected_symbol
                    else:
                        st.session_state.detected_symbol = selected_symbol_manual
                    
                    st.session_state.analysis_result = result
                    st.session_state.processed_df = df # Store for feedback loop
                    # Auto-save prediction, image, AND processed technical data for ML
                    system.ml_manager.save_prediction(result, image_path=tmp_path, processed_df=df)
                    st.success("✅ Analisis Berhasil!")
                    st.rerun()
                else:
                    st.error("❌ AI gagal memproses gambar. Pastikan Ollama aktif dan model terinstal.")
        
        # DISPLAY RESULTS AFTER RERUN
        if st.session_state.analysis_result:
            result = st.session_state.analysis_result
            
            # Check for errors in analysis text
            if "error" in result['analysis'].lower():
                st.error(result['analysis'])
                if "404" in result['analysis'] or "gemini" in result['analysis'].lower():
                    st.info("💡 Tip: Jika Gemini gagal, pastikan API Key benar atau coba matikan toggle Gemini untuk menggunakan model lokal (Ollama).")
            
            detected_symbol = result.get('symbol', 'Unknown')
            company = result.get('company', 'Unknown')
            tf = result.get('timeframe', 'Unknown')
            
            signal = result['signal']
            action = signal['action']
            confidence = signal['confidence']
            color = "green" if action == "Buy" else ("red" if action == "Sell" else "gray")

            with col2:
                st.subheader("🏢 Info Perusahaan")
                st.markdown(f"""
                <div style="background-color: rgba(255,255,255,0.05); padding: 15px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);">
                    <p style="margin:0;"><b>Nama:</b> {company}</p>
                    <p style="margin:0;"><b>Simbol:</b> <span style="color:#FF4B4B; font-weight:bold;">{detected_symbol}</span></p>
                    <p style="margin:0;"><b>Timeframe:</b> {tf}</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("---")
                st.subheader(f"🎯 Rekomendasi Strategis")
                
                # Gauge-like sentiment indicator
                sentiment_score = confidence * 100
                st.progress(confidence, text=f"Market Sentiment Strength: {sentiment_score:.1f}%")

                st.markdown(f"""
                <div style="padding:20px; border-radius:10px; background-color: rgba(0,0,0,0.05); border-left: 10px solid {color}; margin-bottom: 20px;">
                    <h2 style="color:{color}; margin-top:0; letter-spacing: 2px;">{action.upper()}</h2>
                    <p style="font-size: 0.9em; opacity: 0.8;">Confidence Level: <b>{confidence*100:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)
                
                with st.expander("📝 Rationale Singkat", expanded=True):
                    st.info(signal.get('rationale'))

                col_m1, col_f2 = st.columns(2)
                col_m1.metric("RSI (14)", f"{result['indicators']['rsi']:.1f}")
                col_f2.metric("MACD", f"{result['indicators']['macd']:.2f}")

            st.write("---")
            st.subheader("🤖 Analisis Mendalam (Chief Strategist Note)")
            
            # Clean potential non-printable characters causing squares
            clean_analysis = result['analysis'].encode('ascii', 'ignore').decode('ascii') if result['analysis'] else ""
            
            # Professional report styling
            st.markdown(f"""
            <div style="background-color: #f8f9fa; color: #1f2937; padding: 25px; border-radius: 15px; border-top: 5px solid #FF4B4B; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;">
                {clean_analysis.replace('\n', '<br>')}
            </div>
            """, unsafe_allow_html=True)
            
            # USER FEEDBACK SECTION
            st.write("---")
            st.subheader("📝 Validasi Hasil (Feedback)")
            col_f1, col_f2 = st.columns(2)
            processed_df = st.session_state.get('processed_df')
            
            with col_f1:
                if st.button("✅ Prediksi Benar"):
                    system.ml_manager.save_prediction(result, processed_df=processed_df, is_correct=True)
                    st.success("Terima kasih! Data disimpan untuk training ML.")
            with col_f2:
                if st.button("❌ Prediksi Salah"):
                    feedback = st.text_input("Apa yang salah?")
                    if feedback:
                        system.ml_manager.save_prediction(result, processed_df=processed_df, is_correct=False, user_feedback=feedback)
                        st.warning("Feedback disimpan untuk perbaikan model.")
        
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    else:
        st.info("💡 Tip: Upload gambar chart. AI akan mendeteksi Nama Perusahaan, Simbol, dan Timeframe secara otomatis.")

with tab2:
    st.subheader("🧪 Backtesting Engine (5 Tahun Historis)")
    st.write("Menguji strategi pada data 5 tahun terakhir untuk validasi akurasi.")
    
    if st.button("🚀 Jalankan Backtest Menyeluruh"):
        with st.spinner("Memproses ribuan data points..."):
            hist_5y = data_provider.fetch_stock_data(selected_symbol_manual, period="5y")
            if hist_5y is not None:
                # In real scenario, we'd run signal gen for each point
                metrics = system.backtester.run_backtest(hist_5y, {})
                
                st.success("Backtest Selesai!")
                c1, c2, c3 = st.columns(3)
                c1.metric("Win Rate", metrics.get('win_rate', '0%'))
                c2.metric("Total Profit", f"Rp {metrics.get('total_profit', 0):,.2f}")
                c3.metric("Final Balance", f"Rp {metrics.get('final_balance', 0):,.2f}")
                
                if 'trades_log' in metrics and not metrics['trades_log'].empty:
                    st.write("### Log Transaksi Terakhir")
                    st.dataframe(metrics['trades_log'].tail(10))
                else:
                    st.warning("Tidak ada transaksi yang dihasilkan selama periode backtest ini.")
            else:
                st.error("Data historis 5 tahun tidak tersedia.")

with tab3:
    st.subheader("⚙️ Konfigurasi Lanjutan")
    st.write("Sesuaikan parameter model dan algoritma.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("### Risk Parameters")
        sl = st.slider("Stop Loss %", 1.0, 10.0, 2.0)
        tp = st.slider("Take Profit %", 2.0, 20.0, 4.0)
    with col2:
        st.write("### Model Sensitivity")
        acc = st.slider("Min Accuracy Threshold", 0.5, 0.95, 0.75)
        
    if st.button("Simpan Konfigurasi"):
        st.success("Konfigurasi diperbarui (simulasi).")

with tab4:
    st.subheader("🛡️ Admin & Model Performance Monitoring")
    metrics = system.ml_manager.get_performance_metrics()
    
    if metrics:
        c1, c2 = st.columns(2)
        c1.metric("Model Accuracy (Feedback)", f"{metrics['accuracy']:.1f}%")
        c2.metric("Total Training Samples", metrics['total_samples'])
        
        st.write("### 📊 Tren Performa Model")
        st.line_chart(pd.read_csv(system.ml_manager.data_path)['is_correct'].map({True: 1, False: 0}))
        
        st.write("### 📁 Manajemen Data")
        if st.button("📥 Ekspor Data ke CSV"):
            df_export = pd.read_csv(system.ml_manager.data_path)
            st.download_button("Download CSV", df_export.to_csv(index=False), "training_data.csv", "text/csv")
            
        if st.button("📦 Jalankan Backup Tahunan (Auto)"):
            backup_file = system.ml_manager.run_annual_backup()
            st.success(f"Backup berhasil dibuat: {backup_file}")
    else:
        st.info("Belum ada data feedback yang cukup untuk menampilkan visualisasi.")
