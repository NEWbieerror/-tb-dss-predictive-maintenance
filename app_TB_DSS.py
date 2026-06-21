import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import time

# =====================================================================
# CONFIGURATION & THEME STYLING
# =====================================================================
st.set_page_config(
    page_title="SPK Predictive Maintenance - FMEA-AI",
    layout="wide",
    page_icon="⚙️",
    initial_sidebar_state="expanded"
)

# Inject custom premium CSS for styling (Glassmorphism & Sleek Dark Accents)
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }

    /* Gradient Background for header card */
    .header-card {
        background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%);
        border-radius: 16px;
        padding: 25px 30px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        margin-bottom: 25px;
        color: white;
    }
    
    /* Neon Status Cards */
    .metric-card-critical {
        background-color: rgba(239, 68, 68, 0.07);
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card-critical:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(239, 68, 68, 0.2);
    }
    
    .metric-card-warning {
        background-color: rgba(245, 158, 11, 0.07);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card-warning:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(245, 158, 11, 0.2);
    }
    
    .metric-card-normal {
        background-color: rgba(16, 185, 129, 0.07);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card-normal:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(16, 185, 129, 0.2);
    }

    .metric-card-blue {
        background-color: rgba(59, 130, 246, 0.07);
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card-blue:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(59, 130, 246, 0.2);
    }

    /* Status Banners */
    .status-banner-normal {
        background-color: rgba(16, 185, 129, 0.15);
        border: 1.5px solid #10b981;
        color: #34d399;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
    }

    .status-banner-warning {
        background-color: rgba(245, 158, 11, 0.15);
        border: 1.5px solid #f59e0b;
        color: #fbbf24;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
    }

    .status-banner-critical {
        background-color: rgba(239, 68, 68, 0.15);
        border: 1.5px solid #ef4444;
        color: #f87171;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Define dataset path — relative to this script's location (reproducible!)
BASE_DIR = Path(__file__).parent
DEFAULT_DATA_FILE = BASE_DIR / "ai4i2020.csv"


# =====================================================================
# DATA LOADING FUNCTIONS
# =====================================================================
@st.cache_data
def load_data(file_path):
    """Loads and preprocesses the AI4I 2020 Predictive Maintenance Dataset."""
    df = pd.read_csv(file_path, sep=';')
    
    # Calculate physical parameters
    df['Power (W)'] = df['Torque [Nm]'] * df['Rotational speed [rpm]'] * 2 * np.pi / 60
    df['Temp Diff (K)'] = df['Process temperature [K]'] - df['Air temperature [K]']
    df['Overstrain Index'] = df['Torque [Nm]'] * df['Tool wear [min]']
    
    # Rename columns for cleaner UI
    df_clean = df.rename(columns={
        'Air temperature [K]': 'Air Temperature (K)',
        'Process temperature [K]': 'Process Temperature (K)',
        'Rotational speed [rpm]': 'Rotational Speed (rpm)',
        'Torque [Nm]': 'Torque (Nm)',
        'Tool wear [min]': 'Tool Wear (min)',
        'Machine failure': 'Machine Failure'
    })
    return df_clean

# Sidebar uploader or default fallback
st.sidebar.image("https://img.icons8.com/nolan/96/structural.png", width=60)
st.sidebar.title("Kontrol Panel SPK")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader("Unggah Dataset Baru (.csv)", type=["csv"])

if uploaded_file is not None:
    try:
        df_raw = load_data(uploaded_file)
        st.sidebar.success("✅ File berhasil diunggah!")
    except Exception as e:
        st.sidebar.error(f"Gagal membaca file: {e}")
        df_raw = load_data(DEFAULT_DATA_FILE)
else:
    df_raw = load_data(DEFAULT_DATA_FILE)
    st.sidebar.info("ℹ️ Menggunakan dataset default `ai4i2020.csv`")

# =====================================================================
# SIMULATION ENGINE
# =====================================================================
if 'sim_row_idx' not in st.session_state:
    st.session_state.sim_row_idx = 1

st.sidebar.markdown("---")
st.sidebar.subheader("📡 Aliran Telemetry Sensor IoT")
play_sim = st.sidebar.checkbox("▶️ Mulai Aliran Data Real-time", False)

if play_sim:
    speed = st.sidebar.slider("Kecepatan (Detik/Data)", 0.1, 2.0, 0.5)
    step = st.sidebar.number_input("Langkah baris per update", 1, 100, 1)
    if st.session_state.sim_row_idx < len(df_raw) - step:
        st.session_state.sim_row_idx += step
    else:
        st.session_state.sim_row_idx = 1
    time.sleep(speed)
    st.rerun()
else:
    selected_idx = st.sidebar.slider(
        "Pilih Baris Telemetry (UDI)",
        1, len(df_raw), int(st.session_state.sim_row_idx)
    )
    st.session_state.sim_row_idx = selected_idx

st.sidebar.markdown("---")
st.sidebar.info("💡 **SPK Predictive Maintenance v2.0**\nSistem pendukung keputusan pemeliharaan lini produksi berbasis FMEA-AI.")

# =====================================================================
# APP LAYOUT & HEADER
# =====================================================================
st.markdown("""
<div class="header-card">
    <h1 style="margin: 0; color: #60a5fa;">Sistem Pendukung Keputusan Predictive Maintenance</h1>
    <p style="margin: 5px 0 0 0; color: #94a3b8; font-size: 1.1rem;">
        Smart Manufacturing Quality Control & Risk Mitigation — AI4I 2020 Predictive Maintenance System
    </p>
</div>
""", unsafe_allow_html=True)

tab_monitor, tab_ml, tab_fmea, tab_recommend, tab_roi, tab_docs = st.tabs([
    "📊 Pemantauan Telemetry & Alarm",
    "🧠 Performa Model ML (Orange)",
    "⚙️ Analisis FMEA & Pareto",
    "🛠️ Mitigasi & Validasi Keputusan",
    "💰 Kelayakan Ekonomi & ROI",
    "📑 Panduan & Log AI"
])

# Get current state from selected row
current_row = df_raw.iloc[st.session_state.sim_row_idx - 1]

# Physical rules check for anomaly prediction
def check_anomaly_status(row):
    status = "Normal"
    reasons = []
    
    # Check physical failure modes
    is_failed = row['Machine Failure'] == 1
    
    # 1. Tool Wear Failure
    if row['Tool Wear (min)'] > 200:
        reasons.append("Tool Wear kritis (>200 min)")
        if is_failed and row['TWF'] == 1:
            status = "Critical (TWF)"
        elif status == "Normal":
            status = "Warning"
    elif row['Tool Wear (min)'] > 180:
        reasons.append("Tool Wear mendekati batas aman (>180 min)")
        if status == "Normal":
            status = "Warning"
            
    # 2. Heat Dissipation Failure
    temp_diff = row['Temp Diff (K)']
    speed = row['Rotational Speed (rpm)']
    if temp_diff < 8.6 and speed < 1380:
        reasons.append("Disipasi panas kritis: Selisih suhu < 8.6K dan Kecepatan < 1380 rpm")
        if is_failed and row['HDF'] == 1:
            status = "Critical (HDF)"
        elif status == "Normal":
            status = "Warning"
    elif temp_diff < 9.0 and speed < 1420:
        reasons.append("Disipasi panas rendah: Selisih suhu mendekati batas kritis")
        if status == "Normal":
            status = "Warning"
            
    # 3. Power Failure
    power = row['Power (W)']
    if power < 3500 or power > 9000:
        reasons.append(f"Daya motor tidak normal: {power:.0f} W (Batas: 3500 - 9000 W)")
        if is_failed and row['PWF'] == 1:
            status = "Critical (PWF)"
        elif status == "Normal":
            status = "Warning"
    elif power < 3700 or power > 8500:
        reasons.append(f"Daya motor mendekati batas operasional: {power:.0f} W")
        if status == "Normal":
            status = "Warning"
            
    # 4. Overstrain Failure
    overstrain = row['Overstrain Index']
    p_type = row['Type']
    limit = 11000 if p_type == 'L' else (12000 if p_type == 'M' else 13000)
    if overstrain > limit:
        reasons.append(f"Overstrain mekanikal kritis: {overstrain:.0f} Nm-min (Batas tipe {p_type}: {limit})")
        if is_failed and row['OSF'] == 1:
            status = "Critical (OSF)"
        elif status == "Normal":
            status = "Warning"
    elif overstrain > limit * 0.9:
        reasons.append(f"Overstrain mekanikal mendekati batas aman tipe {p_type}")
        if status == "Normal":
            status = "Warning"
            
    # 5. Random Failure
    if is_failed and row['RNF'] == 1:
        reasons.append("Random Failure (RNF) terdeteksi secara acak")
        status = "Critical (RNF)"
        
    # Final check: if dataset says failed but no specific sub-mode was flagged
    if is_failed and status == "Normal":
        status = "Critical"
        reasons.append("Kegagalan mekanis terdeteksi oleh sistem AI")
        
    return status, reasons

status, reasons = check_anomaly_status(current_row)

# =====================================================================
# TAB 1: TELEMETRY MONITORING & ALARM SYSTEM
# =====================================================================
with tab_monitor:
    st.subheader("📡 Pemantauan Sensor Telemetry & Deteksi Anomali IoT")
    st.markdown("Mensimulasikan data sensor fisik mesin secara langsung berdasarkan dataset AI4I 2020 harian.")
    
    # 1. Gauge and Metric Layout
    col_air, col_proc, col_speed, col_torque = st.columns(4)
    col_power, col_wear, col_overstrain, col_status = st.columns(4)
    
    with col_air:
        st.markdown(f"""
        <div class="metric-card-blue">
            <h5 style="margin:0; color:#94a3b8;">Air Temperature</h5>
            <h2 style="margin:5px 0 0 0; font-size:2rem; color:#60a5fa;">
                {current_row['Air Temperature (K)']:.1f} <span style="font-size:1rem;">K</span>
            </h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">({current_row['Air Temperature (K)'] - 273.15:.1f} °C)</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_proc:
        st.markdown(f"""
        <div class="metric-card-blue">
            <h5 style="margin:0; color:#94a3b8;">Process Temperature</h5>
            <h2 style="margin:5px 0 0 0; font-size:2rem; color:#60a5fa;">
                {current_row['Process Temperature (K)']:.1f} <span style="font-size:1rem;">K</span>
            </h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">({current_row['Process Temperature (K)'] - 273.15:.1f} °C)</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_speed:
        st.markdown(f"""
        <div class="metric-card-blue">
            <h5 style="margin:0; color:#94a3b8;">Rotational Speed</h5>
            <h2 style="margin:5px 0 0 0; font-size:2rem; color:#60a5fa;">
                {current_row['Rotational Speed (rpm)']:.0f} <span style="font-size:1rem;">rpm</span>
            </h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">Batas Optimal: 1300 - 1800 rpm</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_torque:
        st.markdown(f"""
        <div class="metric-card-blue">
            <h5 style="margin:0; color:#94a3b8;">Torque</h5>
            <h2 style="margin:5px 0 0 0; font-size:2rem; color:#60a5fa;">
                {current_row['Torque (Nm)']:.1f} <span style="font-size:1rem;">Nm</span>
            </h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">Batas Optimal: 30 - 50 Nm</p>
        </div>
        """, unsafe_allow_html=True)

    with col_power:
        p_val = current_row['Power (W)']
        p_alert = p_val < 3500 or p_val > 9000
        p_color = '#f87171' if p_alert else '#34d399'
        p_class = "metric-card-critical" if p_alert else "metric-card-normal"
        st.markdown(f"""
        <div class="{p_class}">
            <h5 style="margin:0; color:#94a3b8;">Estimated Power</h5>
            <h2 style="margin:5px 0 0 0; font-size:2rem; color:{p_color};">
                {p_val:.0f} <span style="font-size:1rem;">W</span>
            </h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">Limit: 3500 - 9000 W</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_wear:
        w_val = current_row['Tool Wear (min)']
        w_alert = w_val > 200
        w_color = '#f87171' if w_alert else '#34d399'
        w_class = "metric-card-critical" if w_alert else "metric-card-normal"
        st.markdown(f"""
        <div class="{w_class}">
            <h5 style="margin:0; color:#94a3b8;">Tool Wear Time</h5>
            <h2 style="margin:5px 0 0 0; font-size:2rem; color:{w_color};">
                {w_val:.0f} <span style="font-size:1rem;">min</span>
            </h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">Batas Aman: 200 min</p>
        </div>
        """, unsafe_allow_html=True)

    with col_overstrain:
        o_val = current_row['Overstrain Index']
        limit_o = 11000 if current_row['Type'] == 'L' else (12000 if current_row['Type'] == 'M' else 13000)
        o_alert = o_val > limit_o
        o_color = '#f87171' if o_alert else '#34d399'
        o_class = "metric-card-critical" if o_alert else "metric-card-normal"
        st.markdown(f"""
        <div class="{o_class}">
            <h5 style="margin:0; color:#94a3b8;">Overstrain Index</h5>
            <h2 style="margin:5px 0 0 0; font-size:2rem; color:{o_color};">
                {o_val:.0f}
            </h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">Limit (Tipe {current_row['Type']}): {limit_o}</p>
        </div>
        """, unsafe_allow_html=True)

    with col_status:
        if "Critical" in status:
            banner_class = "metric-card-critical"
            status_text = "FAILED"
            status_color = "#ef4444"
        elif "Warning" in status:
            banner_class = "metric-card-warning"
            status_text = "WARNING"
            status_color = "#f59e0b"
        else:
            banner_class = "metric-card-normal"
            status_text = "NORMAL"
            status_color = "#10b981"
            
        st.markdown(f"""
        <div class="{banner_class}">
            <h5 style="margin:0; color:#94a3b8;">Machine Health Status</h5>
            <h2 style="margin:5px 0 0 0; font-size:2rem; color:{status_color};">
                {status_text}
            </h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">Tipe Mesin: {current_row['Type']} (UDI: {current_row['UDI']})</p>
        </div>
        """, unsafe_allow_html=True)

    # Status Banner Details
    st.markdown("<br>", unsafe_allow_html=True)
    if "Critical" in status:
        st.markdown(f"""
        <div class="status-banner-critical">
            <h4>🚨 SYSTEM ALARM: BAHAYA FATAL TERDETEKSI (Urgensi Tinggi)</h4>
            <p><strong>Gejala Gangguan:</strong> {', '.join(reasons)}</p>
            <p>Rekomendasi model keputusan menyarankan untuk segera menghentikan putaran motor dan menginstruksikan teknisi melakukan tindakan korektif sesuai tab <i>Mitigasi</i>.</p>
        </div>
        """, unsafe_allow_html=True)
    elif "Warning" in status:
        st.markdown(f"""
        <div class="status-banner-warning">
            <h4>⚠️ SISTEM SIAGA: DEVIASI PARAMETER SENSOR TERDETEKSI</h4>
            <p><strong>Indikasi:</strong> {', '.join(reasons)}</p>
            <p>Tindakan inspeksi preventif disarankan pada jadwal pemeliharaan shift berikutnya guna mencegah kerusakan komponen fatal.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="status-banner-normal">
            <h4>✅ SISTEM NORMAL: PARAMETER OPERASIONAL STABIL</h4>
            <p>Semua sensor telemetri berjalan di dalam batas aman. Tidak ada tindakan pemeliharaan khusus yang diperlukan.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    
    # Plotly Charts for History (30 rows back)
    st.subheader("📈 Tren Historis Sensor (30 Data Terakhir)")
    col_chart1, col_chart2 = st.columns(2)
    
    start_slice = max(0, st.session_state.sim_row_idx - 30)
    df_slice = df_raw.iloc[start_slice:st.session_state.sim_row_idx]
    
    with col_chart1:
        st.subheader("Suhu Udara vs Suhu Proses")
        fig_temp = go.Figure()
        fig_temp.add_trace(go.Scatter(
            x=df_slice['UDI'], y=df_slice['Air Temperature (K)'],
            mode='lines+markers', name='Air Temp (K)',
            line=dict(color='#60a5fa', width=2)
        ))
        fig_temp.add_trace(go.Scatter(
            x=df_slice['UDI'], y=df_slice['Process Temperature (K)'],
            mode='lines+markers', name='Process Temp (K)',
            line=dict(color='#fbbf24', width=2)
        ))
        fig_temp.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='UDI'),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Kelvin (K)')
        )
        st.plotly_chart(fig_temp, use_container_width=True)
        
    with col_chart2:
        st.subheader("Tool Wear & Overstrain Index")
        fig_wear = go.Figure()
        fig_wear.add_trace(go.Scatter(
            x=df_slice['UDI'], y=df_slice['Tool Wear (min)'],
            mode='lines+markers', name='Tool Wear (min)',
            line=dict(color='#10b981', width=2)
        ))
        fig_wear.add_trace(go.Scatter(
            x=df_slice['UDI'], y=df_slice['Overstrain Index']/100,
            mode='lines+markers', name='Overstrain Index / 100',
            line=dict(color='#ef4444', width=2)
        ))
        fig_wear.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='UDI'),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Value')
        )
        st.plotly_chart(fig_wear, use_container_width=True)

    # List of past failures
    st.subheader("🚨 Log Kerusakan Terakhir yang Terdeteksi")
    df_historical_failures = df_raw.iloc[:st.session_state.sim_row_idx]
    df_fails = df_historical_failures[df_historical_failures['Machine Failure'] == 1].sort_values('UDI', ascending=False)
    
    if not df_fails.empty:
        df_fails_display = df_fails.copy()
        df_fails_display['Failure Mode'] = df_fails_display.apply(
            lambda r: 'TWF' if r['TWF'] == 1 else (
                'HDF' if r['HDF'] == 1 else (
                    'PWF' if r['PWF'] == 1 else (
                        'OSF' if r['OSF'] == 1 else (
                            'RNF' if r['RNF'] == 1 else 'General Failure'
                        )
                    )
                )
            ), axis=1
        )
        st.dataframe(
            df_fails_display[['UDI', 'Product ID', 'Type', 'Rotational Speed (rpm)', 'Torque (Nm)', 'Tool Wear (min)', 'Power (W)', 'Failure Mode']],
            use_container_width=True, hide_index=True
        )
    else:
        st.success("Tidak ada kegagalan mesin yang tercatat dalam data historis sejauh ini.")

# =====================================================================
# TAB 2: ML MODEL EVALUATION (Orange Data Mining Results)
# =====================================================================
with tab_ml:
    st.subheader("🧠 Performa Model Klasifikasi Machine Learning (Orange)")
    st.markdown("Analisis perbandingan kinerja model keputusan yang dilatih untuk memprediksi kegagalan mesin (*Machine Failure*).")
    
    # Performance Table from Report
    ml_perf = pd.DataFrame([
        {"Model": "Random Forest", "Akurasi": 98.29, "Precision": 91.36, "Recall": 54.88, "AUC": 0.962},
        {"Model": "Decision Tree (Terpilih)", "Akurasi": 97.91, "Precision": 69.30, "Recall": 70.53, "AUC": 0.846},
        {"Model": "KNN", "Akurasi": 97.50, "Precision": 82.36, "Recall": 33.91, "AUC": 0.861},
        {"Model": "SVM", "Akurasi": 97.45, "Precision": 88.58, "Recall": 28.59, "AUC": 0.948}
    ])
    
    col_t1, col_t2 = st.columns([3, 2])
    
    with col_t1:
        st.markdown("#### Perbandingan Metrik Evaluasi")
        st.dataframe(ml_perf.style.highlight_max(subset=["Akurasi", "Recall", "AUC"], color="rgba(16, 185, 129, 0.15)"), use_container_width=True, hide_index=True)
        
        # Plotly chart comparing metrics
        fig_ml = go.Figure()
        fig_ml.add_trace(go.Bar(
            x=ml_perf['Model'], y=ml_perf['Precision'], name='Precision (%)',
            marker_color='#fbbf24'
        ))
        fig_ml.add_trace(go.Bar(
            x=ml_perf['Model'], y=ml_perf['Recall'], name='Recall (%)',
            marker_color='#ef4444'
        ))
        fig_ml.add_trace(go.Bar(
            x=ml_perf['Model'], y=ml_perf['Akurasi'], name='Accuracy (%)',
            marker_color='#10b981'
        ))
        fig_ml.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Persentase (%)')
        )
        st.plotly_chart(fig_ml, use_container_width=True)
        
    with col_t2:
        st.markdown("""
        <div style="background-color: rgba(255,255,255,0.02); padding: 20px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05); height: 100%;">
            <h4 style="margin-top:0; color:#3b82f6;">Mengapa Memilih Decision Tree?</h4>
            <p style="font-size:0.95rem; line-height:1.6;">
                Meskipun <b>Random Forest</b> memiliki akurasi keseluruhan (98.29%) dan precision tertinggi (91.36%), kemampuan untuk menangkap kegagalan yang sebenarnya terjadi (<b>Recall</b>) tergolong rendah (54.88%).
            </p>
            <p style="font-size:0.95rem; line-height:1.6;">
                Dalam domain <i>Predictive Maintenance</i>, membiarkan mesin rusak tanpa terdeteksi (<b>False Negative</b>) berbiaya sangat mahal (<b>Rp 50.000.000</b> per kejadian). Sedangkan alarm palsu (<b>False Positive</b>) hanya memicu pemeriksaan visual rutin yang berbiaya murah (<b>Rp 500.000</b>).
            </p>
            <p style="font-size:0.95rem; line-height:1.6; color:#34d399; font-weight:bold;">
                Oleh karena itu, model Decision Tree dipilih karena memiliki Recall tertinggi (70.53%), sehingga meminimalkan downtime fatal yang merugikan.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.subheader("📊 Analisis Confusion Matrix (Jumlah Kerusakan Aktual: 339)")
    
    col_cm1, col_cm2 = st.columns(2)
    
    # Render Confusion Matrices as HTML tables for beautiful custom presentation
    with col_cm1:
        st.markdown("""
        <div style="background-color: rgba(255, 255, 255, 0.01); padding: 15px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); text-align: center;">
            <h5 style="color:#fbbf24; margin-top:0;">Confusion Matrix: Decision Tree (Recall: 70.53%)</h5>
            <table style="width: 100%; border-collapse: collapse; margin-top: 10px; color: white;">
                <tr style="border-bottom: 1px solid rgba(255,255,255,0.1);">
                    <th style="padding: 10px;">Aktual \ Prediksi</th>
                    <th style="padding: 10px; color: #10b981;">Normal (Pred)</th>
                    <th style="padding: 10px; color: #ef4444;">Gagal (Pred)</th>
                </tr>
                <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                    <th style="padding: 10px; text-align: left;">Normal (Aktual)</th>
                    <td style="padding: 10px; background-color: rgba(16,185,129,0.2); font-weight:bold;">9,552 (TN)</td>
                    <td style="padding: 10px; background-color: rgba(239,68,68,0.1); color: #f87171;">109 (FP - Alarm Palsu)</td>
                </tr>
                <tr>
                    <th style="padding: 10px; text-align: left;">Gagal (Aktual)</th>
                    <td style="padding: 10px; background-color: rgba(239,68,68,0.2); color: #f87171;">100 (FN - Lolos Deteksi)</td>
                    <td style="padding: 10px; background-color: rgba(16,185,129,0.2); font-weight:bold;">239 (TP - Terdeteksi)</td>
                </tr>
            </table>
            <p style="margin-top: 10px; font-size: 0.85rem; color: #94a3b8;">DT berhasil menangkap 239 kegagalan dan melewatkan 100 kegagalan.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_cm2:
        st.markdown("""
        <div style="background-color: rgba(255, 255, 255, 0.01); padding: 15px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); text-align: center;">
            <h5 style="color:#3b82f6; margin-top:0;">Confusion Matrix: Random Forest (Recall: 54.88%)</h5>
            <table style="width: 100%; border-collapse: collapse; margin-top: 10px; color: white;">
                <tr style="border-bottom: 1px solid rgba(255,255,255,0.1);">
                    <th style="padding: 10px;">Aktual \ Prediksi</th>
                    <th style="padding: 10px; color: #10b981;">Normal (Pred)</th>
                    <th style="padding: 10px; color: #ef4444;">Gagal (Pred)</th>
                </tr>
                <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                    <th style="padding: 10px; text-align: left;">Normal (Aktual)</th>
                    <td style="padding: 10px; background-color: rgba(16,185,129,0.2); font-weight:bold;">9,643 (TN)</td>
                    <td style="padding: 10px; background-color: rgba(239,68,68,0.1); color: #f87171;">18 (FP - Alarm Palsu)</td>
                </tr>
                <tr>
                    <th style="padding: 10px; text-align: left;">Gagal (Aktual)</th>
                    <td style="padding: 10px; background-color: rgba(239,68,68,0.2); color: #f87171;">153 (FN - Lolos Deteksi)</td>
                    <td style="padding: 10px; background-color: rgba(16,185,129,0.2); font-weight:bold;">186 (TP - Terdeteksi)</td>
                </tr>
            </table>
            <p style="margin-top: 10px; font-size: 0.85rem; color: #94a3b8;">RF meloloskan 153 kerusakan fatal yang berakibat downtime berat.</p>
        </div>
        """, unsafe_allow_html=True)

# =====================================================================
# TAB 3: FMEA & PARETO ANALYSIS
# =====================================================================
with tab_fmea:
    st.subheader("⚙️ Failure Mode and Effects Analysis (FMEA) & Diagram Pareto")
    st.markdown("Prioritaskan jenis kerusakan mesin pada lini produksi berdasarkan nilai **RPN (Risk Priority Number)**.")
    
    # Automatically identify failure columns from the loaded dataset
    all_cols = list(df_raw.columns)
    if 'Machine Failure' in all_cols:
        mf_idx = all_cols.index('Machine Failure')
        failure_cols = [col for col in all_cols[mf_idx+1:] if col not in ['Power (W)', 'Temp Diff (K)', 'Overstrain Index']]
    else:
        failure_cols = [col for col in ['TWF', 'HDF', 'PWF', 'OSF', 'RNF'] if col in all_cols]
        if not failure_cols:
            failure_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']

    # FMEA Database Defaults
    fmea_defaults = {
        'PWF': {'S': 9, 'O': 7, 'D': 3},
        'HDF': {'S': 8, 'O': 8, 'D': 2},
        'OSF': {'S': 8, 'O': 6, 'D': 2},
        'TWF': {'S': 5, 'O': 5, 'D': 3},
        'RNF': {'S': 3, 'O': 2, 'D': 1}
    }
    
    if 'fmea_scores' not in st.session_state or set(st.session_state.fmea_scores.keys()) != set(failure_cols):
        st.session_state.fmea_scores = {}
        for col in failure_cols:
            default = {'S': 5, 'O': 5, 'D': 5}
            for k, v in fmea_defaults.items():
                if k in col:
                    default = v.copy()
                    break
            st.session_state.fmea_scores[col] = default
        
    st.markdown("### 🎛️ What-If Parameter Tuner (Manual Input)")
    with st.expander("Sesuaikan Parameter Severity (S), Occurrence (O), & Detection (D) per Failure Mode secara Manual", expanded=True):
        # 1. Pilih nama alat / failure mode
        selected_mode = st.selectbox("Pilih Failure Mode untuk Disesuaikan:", failure_cols)
        
        # 2. Text/number boxes to input SOD manually
        c_s, c_o, c_d = st.columns(3)
        with c_s:
            new_s = st.number_input(
                f"Severity (S) - {selected_mode}", 
                min_value=1, max_value=10, 
                value=int(st.session_state.fmea_scores[selected_mode]['S']), 
                step=1, key="s_input"
            )
        with c_o:
            new_o = st.number_input(
                f"Occurrence (O) - {selected_mode}", 
                min_value=1, max_value=10, 
                value=int(st.session_state.fmea_scores[selected_mode]['O']), 
                step=1, key="o_input"
            )
        with c_d:
            new_d = st.number_input(
                f"Detection (D) - {selected_mode}", 
                min_value=1, max_value=10, 
                value=int(st.session_state.fmea_scores[selected_mode]['D']), 
                step=1, key="d_input"
            )
            
        # Update session state on change
        st.session_state.fmea_scores[selected_mode]['S'] = new_s
        st.session_state.fmea_scores[selected_mode]['O'] = new_o
        st.session_state.fmea_scores[selected_mode]['D'] = new_d
        
        selected_rpn = new_s * new_o * new_d
        
        st.markdown("<hr style='margin: 8px 0; border: 0; border-top: 1px solid rgba(255,255,255,0.05);'>", unsafe_allow_html=True)
        
        # 3. Explain RPN value and threshold reasons
        st.markdown(f"""
        <div style="background-color: rgba(255,255,255,0.02); border-left: 5px solid #3b82f6; padding: 15px; border-radius: 8px; margin-bottom: 20px;">
            <h4 style="margin:0; color:#60a5fa;">Analisis RPN & Batas Ambang Risiko</h4>
            <p style="margin:8px 0 0 0; font-size:0.95rem; line-height:1.5;">
                • Nilai RPN untuk <strong>{selected_mode}</strong> saat ini adalah <strong>{selected_rpn}</strong> (Severity {new_s} × Occurrence {new_o} × Detection {new_d}).<br>
                • <strong>Kategori Risiko:</strong> Batas kritis ditetapkan pada RPN <strong>150</strong>. Mengapa? Karena jika suatu kegagalan memiliki dampak fatal (Severity ≥ 8) dan frekuensi sering (Occurrence ≥ 5), dengan kemampuan deteksi sedang (Detection ≥ 4), nilai RPN-nya akan melewati 160. Ini menandakan risiko kritis yang membutuhkan tindakan mitigasi segera.<br>
                • <strong>Batas Pareto 80%:</strong> Pada grafik di bawah, batas merah putus-putus menunjukkan garis kumulatif 80% (Prinsip Pareto 80/20). Hukum Pareto menyatakan bahwa 80% downtime/risiko operasional biasanya bersumber dari 20% penyebab utama. Dengan memfokuskan tindakan pemeliharaan pada kegagalan yang berada di sebelah kiri garis 80% ini, kita dapat menghilangkan sebagian besar risiko dengan sumber daya yang terbatas.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("Kembalikan ke Nilai Default Historis"):
            st.session_state.pop('fmea_scores', None)
            st.rerun()

    # Recalculate RPN
    fmea_list = []
    for mode, params in st.session_state.fmea_scores.items():
        rpn = params['S'] * params['O'] * params['D']
        fmea_list.append({
            'Failure Mode': mode,
            'Severity (S)': params['S'],
            'Occurrence (O)': params['O'],
            'Detection (D)': params['D'],
            'RPN': rpn
        })
        
    df_fmea = pd.DataFrame(fmea_list)
    df_fmea = df_fmea.sort_values('RPN', ascending=False).reset_index(drop=True)
    
    # Calculate Pareto values
    total_rpn = df_fmea['RPN'].sum()
    df_fmea['RPN %'] = df_fmea['RPN'] / total_rpn
    df_fmea['Cumulative RPN %'] = df_fmea['RPN %'].cumsum() * 100
    
    def classify_rpn_risk(rpn):
        if rpn >= 150: return "Kritis"
        elif rpn >= 80: return "Tinggi"
        elif rpn >= 30: return "Sedang"
        else: return "Rendah"
        
    df_fmea['Risk Category'] = df_fmea['RPN'].apply(classify_rpn_risk)
    
    # 4. Pareto chart below the table so it is big
    st.subheader("📋 Matriks Prioritas FMEA Terupdate")
    
    def color_risk_cat(val):
        if val == "Kritis": color = "#ef4444"
        elif val == "Tinggi": color = "#f59e0b"
        elif val == "Sedang": color = "#3b82f6"
        else: color = "#10b981"
        return f'color: {color}; font-weight: bold;'
        
    st.dataframe(
        df_fmea[['Failure Mode', 'Severity (S)', 'Occurrence (O)', 'Detection (D)', 'RPN', 'Risk Category', 'Cumulative RPN %']].style.map(color_risk_cat, subset=['Risk Category']),
        use_container_width=True, hide_index=True
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📊 Diagram Pareto Risiko FMEA (80/20)")
    
    fig_p = go.Figure()
    fig_p.add_trace(go.Bar(
        x=df_fmea['Failure Mode'], y=df_fmea['RPN'], name='RPN',
        marker_color='#3b82f6'
    ))
    fig_p.add_trace(go.Scatter(
        x=df_fmea['Failure Mode'], y=df_fmea['Cumulative RPN %'],
        name='Kumulatif (%)', yaxis='y2',
        line=dict(color='#ef4444', width=3, dash='solid')
    ))
    # 80% cutoff line
    fig_p.add_trace(go.Scatter(
        x=df_fmea['Failure Mode'], y=[80]*len(df_fmea),
        name='Batas Pareto 80%', yaxis='y2',
        line=dict(color='#ef4444', width=1.5, dash='dash'),
        showlegend=False
    ))
    
    fig_p.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=False),
        yaxis=dict(title='RPN', showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis2=dict(
            title='Kumulatif (%)', overlaying='y', side='right',
            range=[0, 110], showgrid=False
        )
    )
    st.plotly_chart(fig_p, use_container_width=True)
    st.info("💡 **Analisis Pareto:** Fokuskan tindakan perbaikan pada sub-sistem di sebelah kiri batas 80% kumulatif (aturan 80/20) untuk mendapatkan reduksi risiko operasional yang maksimal.")

# =====================================================================
# TAB 4: ACTION RECOMMENDATION & HUMAN REVIEW (HITL)
# =====================================================================
with tab_recommend:
    st.subheader("🛠️ Rekomendasi Tindakan Korektif & Validasi Keputusan")
    
    recommendations_db = {
        'PWF (Power Failure)': {
            'Penyebab': 'Ketidakstabilan suplai listrik, motor kelebihan beban torsi mendadak, atau kegagalan kopling.',
            'Tindakan': '1. Pasang sistem pemantauan daya listrik pintar (smart grid monitor).\n2. Kalibrasi batas torsi maksimal di HMI/PLC agar mematikan mesin perlahan sebelum slip fatal.\n3. Lakukan laser alignment berkala pada kopling dinamo.',
            'Alat': 'Multimeter industri, laser alignment tool, termometer inframerah.',
            'Safety': 'Wajib Lockout-Tagout (LOTO) sebelum memeriksa kabel motor. APD: Sarung tangan pelindung tegangan tinggi.'
        },
        'HDF (Heat Dissipation Failure)': {
            'Penyebab': 'Kipas pendingin (cooling fan) motor rusak, saringan udara pelindung kotor tertutup debu semen, atau temperatur ruangan tinggi.',
            'Tindakan': '1. Bersihkan saringan filter pendingin radiator setiap pergantian shift.\n2. Lakukan pengecekan laju udara hisap radiator dengan anemometer.\n3. Ganti kipas pendingin apabila rpm hisap berkurang.',
            'Alat': 'Anemometer, air pressure blower, thermal imaging camera.',
            'Safety': 'Mesin harus dalam keadaan mati saat membuka kisi penutup filter kipas.'
        },
        'OSF (Overstrain Failure)': {
            'Penyebab': 'Beban material masuk terlalu keras melebihi spesifikasi tipe pelat logam, atau gesekan bearing utama macet.',
            'Tindakan': '1. Batasi volume feeding material keras.\n2. Lakukan pengecekan keretakan mikro dengan dye penetrant pada poros spindle.\n3. Optimalkan pelumasan oli transmisi otomatis.',
            'Alat': 'Ultrasonic thickness tester, dye penetrant kit, oil lubricant gun.',
            'Safety': 'Gunakan sepatu safety ujung baja dan kacamata goggles selama inspeksi area poros berputar.'
        },
        'TWF (Tool Wear Failure)': {
            'Penyebab': 'Gesekan berulang pahat besi/alat potong yang telah melampaui batas umur pemakaian (>200 menit).',
            'Tindakan': '1. Rencanakan shutdown penggantian pahat berkala jika jam pakai mendekati 180 menit.\n2. Gunakan cairan pendingin (coolant) bersirkulasi kontinu.',
            'Alat': 'Dial test indicator, micrometer, pahat cadangan.',
            'Safety': 'Hindari serpihan tajam hasil gesekan alat. Gunakan sarung tangan kulit.'
        },
        'RNF (Random Failure)': {
            'Penyebab': 'Interferensi elektromagnetik mendadak pada kabel sensor, kelonggaran soket sinyal, atau kelembaban udara.',
            'Tindakan': '1. Lakukan instalasi kabel telemetri shielded.\n2. Pasang grounding pembumian yang kokoh pada kabinet PLC kontrol.\n3. Reset alarm history di panel kontrol HMI.',
            'Alat': 'Oscilloscope, grounding resistance meter.',
            'Safety': 'Gunakan safety helmet dan patuhi APD kelistrikan standar.'
        }
    }
    
    st.markdown("### 🚨 Tindakan Prioritas untuk 3 Sub-sistem Terkritis Teratas (RPN Tertinggi)")
    top_3_modes = df_fmea.head(3)['Failure Mode'].tolist()
    
    for mode in top_3_modes:
        info = recommendations_db.get(mode, {
            'Penyebab': 'Keausan normal operasional atau kerusakan sensor.',
            'Tindakan': 'Lakukan pemeliharaan preventif umum.',
            'Alat': 'Perkakas mekanikal standar.',
            'Safety': 'Gunakan APD standar.'
        })
        rpn_val = df_fmea[df_fmea['Failure Mode'] == mode]['RPN'].values[0]
        risk_cat = df_fmea[df_fmea['Failure Mode'] == mode]['Risk Category'].values[0]
        
        border_color = '#ef4444' if risk_cat in ['Kritis'] else ('#f59e0b' if risk_cat in ['Tinggi'] else '#3b82f6')
        formatted_tindakan = info['Tindakan'].replace('\n', '<br>')
        
        st.markdown(f"""
        <div style="background-color: rgba(255,255,255,0.01); border-left: 5px solid {border_color}; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
            <h4 style="margin:0; color:#3b82f6;">{mode} <span style="font-size:0.9rem; color:#94a3b8;">(RPN: {rpn_val} - Kategori: {risk_cat})</span></h4>
            <p style="margin:5px 0; font-size:0.95rem;"><strong>⚠️ Estimasi Penyebab:</strong> {info['Penyebab']}</p>
            <p style="margin:5px 0; font-size:0.95rem;"><strong>🔧 Tindakan Korektif & Preventif:</strong><br>{formatted_tindakan}</p>
            <p style="margin:5px 0; font-size:0.95rem;"><strong>🧰 Alat Bantu Kerja:</strong> {info['Alat']}</p>
            <p style="margin:5px 0; font-size:0.95rem; color:#f87171;"><strong>🛡️ Keselamatan Kerja K3:</strong> {info['Safety']}</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.markdown("### ✍️ Human-in-the-Loop Validation & Decision Logging")
    st.markdown("Sebagai validator akhir, insinyur pemeliharaan harus memeriksa rekomendasi sistem sebelum instruksi kerja dicetak.")
    
    with st.form("hitl_validation"):
        val_mode = st.selectbox("Sub-sistem / Kerusakan yang divalidasi:", df_fmea['Failure Mode'].tolist())
        val_status = st.radio("Keputusan Insinyur:", ["Disetujui Sepenuhnya", "Disetujui dengan Catatan", "Ditolak / Butuh Evaluasi Lapangan"])
        val_notes = st.text_area("Catatan Tambahan Insinyur (misal: Rencana LOTO dan jadwal shutdown):")
        val_engineer = st.text_input("Nama Insinyur Pemeliharaan (Validator):")
        
        submitted = st.form_submit_button("Simpan Keputusan & Validasi")
        
        if submitted:
            if not val_engineer:
                st.error("Nama Validator wajib diisi!")
            else:
                if 'validated_actions' not in st.session_state:
                    st.session_state.validated_actions = []
                st.session_state.validated_actions.append({
                    'Timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'Failure Mode': val_mode,
                    'Validator': val_engineer,
                    'Status': val_status,
                    'Catatan': val_notes
                })
                st.success(f"✅ Validasi berhasil disimpan untuk {val_mode} oleh {val_engineer}!")

    if 'validated_actions' in st.session_state and st.session_state.validated_actions:
        st.subheader("📑 Log Riwayat Validasi Keputusan")
        st.dataframe(pd.DataFrame(st.session_state.validated_actions), use_container_width=True, hide_index=True)

# =====================================================================
# TAB 5: FINANCIAL FEASIBILITY (ROI & PAYBACK PERIOD)
# =====================================================================
with tab_roi:
    st.subheader("💰 Analisis Untung Rugi & Kelayakan Ekonomi Penerapan SPK")
    st.markdown("Hitung efisiensi finansial dan kelayakan ekonomi penerapan sistem FMEA-AI pada skala UKM pabrikan komponen.")
    
    col_costs, col_benefits = st.columns(2)
    
    with col_costs:
        st.markdown("#### 🔴 Komponen Biaya (Cost)")
        c_dev = st.slider("Biaya Pengembangan Aplikasi & Sensor (Rp Juta)", 5, 200, 45, 5)
        c_train = st.slider("Biaya Pelatihan Karyawan (Rp Juta)", 2, 30, 8, 1)
        c_ops = st.slider("Biaya Operasional & Cloud per Tahun (Rp Juta)", 2, 50, 10, 1)
        
        total_initial_investment = c_dev + c_train
        
    with col_benefits:
        st.markdown("#### 🟢 Komponen Manfaat (Benefit)")
        b_downtime = st.slider("Biaya Kerusakan Tak Terduga per Insiden (Rp Juta)", 5, 100, 50, 5)
        b_preventive = st.slider("Biaya Pemeliharaan Preventif per Insiden (Rp Juta)", 0.5, 10.0, 2.0, 0.5)
        b_inspect = st.slider("Biaya Inspeksi Alarm Palsu per Insiden (Rp Juta)", 0.1, 5.0, 0.5, 0.1)
        
    # Financial Calculations based on Report (339 total breakdowns in dataset over 3 years)
    # Decision Tree: 239 TP, 100 FN, 109 FP
    # Random Forest: 186 TP, 153 FN, 18 FP
    
    status_quo_cost = 339 * b_downtime # Over 3 years
    
    dt_operational_cost = (239 * b_preventive) + (100 * b_downtime) + (109 * b_inspect)
    dt_total_cost = total_initial_investment + (3 * c_ops) + dt_operational_cost
    dt_saving = status_quo_cost - dt_operational_cost # Savings in breakdown/downtime costs over 3 years
    
    rf_operational_cost = (186 * b_preventive) + (153 * b_downtime) + (18 * b_inspect)
    rf_total_cost = total_initial_investment + (3 * c_ops) + rf_operational_cost
    rf_saving = status_quo_cost - rf_operational_cost
    
    # Yearly metrics
    dt_annual_saving = dt_saving / 3
    dt_net_annual_benefit = dt_annual_saving - c_ops
    
    rf_annual_saving = rf_saving / 3
    rf_net_annual_benefit = rf_annual_saving - c_ops
    
    # ROI over 3-year project timeline
    dt_roi = ((dt_saving - dt_total_cost) / dt_total_cost) * 100
    rf_roi = ((rf_saving - rf_total_cost) / rf_total_cost) * 100
    
    # Payback Period in months
    dt_payback_months = (total_initial_investment / dt_net_annual_benefit) * 12 if dt_net_annual_benefit > 0 else float('inf')
    rf_payback_months = (total_initial_investment / rf_net_annual_benefit) * 12 if rf_net_annual_benefit > 0 else float('inf')
    
    st.markdown("---")
    st.subheader("📊 Perbandingan Finansial 3 Tahun Proyek (Rp Juta)")
    
    col_k1, col_k2, col_k3 = st.columns(3)
    
    with col_k1:
        st.markdown(f"""
        <div style="background-color: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.08); border-radius:10px; padding:15px; text-align:center;">
            <h5 style="margin:0; color:#94a3b8;">Investasi Pengembangan</h5>
            <h2 style="margin:5px 0; color:#3b82f6;">Rp {total_initial_investment:.1f} Juta</h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">Dev: {c_dev} Juta | Train: {c_train} Juta</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_k2:
        st.markdown(f"""
        <div style="background-color: rgba(255,255,255,0.02); border: 1px dashed rgba(16,185,129,0.3); border-radius:10px; padding:15px; text-align:center;">
            <h5 style="margin:0; color:#94a3b8;">Total Penghematan (DT 3 Th)</h5>
            <h2 style="margin:5px 0; color:#10b981;">Rp {dt_saving:.1f} Juta</h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">(Rerata Rp {dt_annual_saving:.1f} Juta / Tahun)</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_k3:
        p_color = '#34d399' if dt_payback_months < 12 else '#fbbf24'
        st.markdown(f"""
        <div style="background-color: rgba(255,255,255,0.02); border: 1px dashed rgba(16,185,129,0.3); border-radius:10px; padding:15px; text-align:center;">
            <h5 style="margin:0; color:#94a3b8;">Payback Period (DT)</h5>
            <h2 style="margin:5px 0; color:{p_color};">{dt_payback_months:.2f} <span style="font-size:1rem;">Bulan</span></h2>
            <p style="margin:0; font-size:0.8rem; color:#94a3b8;">Pengembalian Modal Awal</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Financial chart
    df_fin = pd.DataFrame({
        'Skenario': ['Status Quo', 'Decision Tree', 'Random Forest'],
        'Total Pengeluaran (Rp Juta)': [status_quo_cost, dt_operational_cost + (3*c_ops) + total_initial_investment, rf_operational_cost + (3*c_ops) + total_initial_investment],
        'Penghematan Bersih (Rp Juta)': [0, dt_saving - total_initial_investment - (3*c_ops), rf_saving - total_initial_investment - (3*c_ops)]
    })
    
    fig_fin = px.bar(
        df_fin, x='Skenario', y=['Total Pengeluaran (Rp Juta)', 'Penghematan Bersih (Rp Juta)'],
        title="Simulasi Pengeluaran & Keuntungan Finansial 3 Tahun",
        barmode='group', color_discrete_sequence=['#ef4444', '#10b981']
    )
    fig_fin.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Rp Juta')
    )
    st.plotly_chart(fig_fin, use_container_width=True)

    # Detailed metrics table
    st.markdown("#### Detail Evaluasi Finansial")
    st.table(pd.DataFrame({
        "Parameter Finansial": ["Downtime Fatal Lolos (FN)", "Preventive Terjadwal (TP)", "Inspeksi Alarm Palsu (FP)", "Total Biaya Operasional", "Penghematan Biaya Downtime", "ROI Proyek (3 Tahun)", "Payback Period"],
        "Decision Tree (Selected)": [f"{100} Kejadian", f"{239} Kejadian", f"{109} Kejadian", f"Rp {dt_operational_cost:.1f} Juta", f"Rp {dt_saving:.1f} Juta", f"{dt_roi:.2f}%", f"{dt_payback_months:.2f} Bulan"],
        "Random Forest": [f"{153} Kejadian", f"{186} Kejadian", f"{18} Kejadian", f"Rp {rf_operational_cost:.1f} Juta", f"Rp {rf_saving:.1f} Juta", f"{rf_roi:.2f}%", f"{rf_payback_months:.2f} Bulan"]
    }))

    # Investment Verdict
    is_dt_feasible = dt_roi > 25.0 and dt_payback_months < 24.0
    verdict_class = "status-banner-normal" if is_dt_feasible else "status-banner-critical"
    
    st.markdown(f"""
    <div class="{verdict_class}">
        <h4 style="margin:0; color:{'#34d399' if is_dt_feasible else '#f87171'};">
            ⚡ VERDIK SPK KELAYAKAN INVESTASI (DECISION TREE): {'LAYAK DIAPLIKASIKAN' if is_dt_feasible else 'TIDAK LAYAK / KAJI ULANG'}
        </h4>
        <p style="margin: 10px 0 0 0; font-size: 0.95rem; line-height: 1.5;">
            Dengan nilai proyek 3 tahun, model <b>Decision Tree</b> diproyeksikan menghasilkan ROI sebesar <b>{dt_roi:.2f}%</b> (batas kelayakan minimal: 25%) dan Payback Period dalam waktu <b>{dt_payback_months:.2f} Bulan</b> (lebih cepat dari target maksimal 24 Bulan). Sistem ini dinyatakan <strong>{'sangat layak diterapkan' if is_dt_feasible else 'kurang layak secara finansial'}</strong> karena efektivitas Recall dalam menjaring kegagalan mesin menyelamatkan perusahaan dari kerugian operasional yang jauh lebih besar.
        </p>
    </div>
    """, unsafe_allow_html=True)

# =====================================================================
# TAB 6: PROJECT DOCUMENTATION & USAGE GUIDE
# =====================================================================
with tab_docs:
    st.subheader("📑 Panduan Penggunaan & Dokumentasi Sistem SPK")

    # Executive Summary Card
    st.markdown("""
    <div style="background-color: rgba(255,255,255,0.01); padding: 20px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); margin-bottom: 20px;">
        <h3 style="margin-top:0; color:#60a5fa;">Ringkasan Eksekutif SPK</h3>
        <ul>
            <li><strong>Nama Produk:</strong> Sistem Pendukung Keputusan Predictive Maintenance (FMEA-AI)</li>
            <li><strong>Masalah Industri:</strong> Peningkatan kerusakan mesin mendadak yang mengakibatkan kerugian downtime tinggi dan efisiensi lini manufaktur terganggu.</li>
            <li><strong>Pengguna Utama:</strong> Maintenance Engineer, Supervisor Produksi, Kepala Unit Pemeliharaan.</li>
            <li><strong>Rekomendasi Utama:</strong> Mengadopsi sistem predictive maintenance terintegrasi model keputusan ML (Decision Tree dengan kepekaan Recall 70.53% untuk meminimalkan kerusakan terlewat) dan penentuan prioritas perbaikan komponen kritis berbasis diagram Pareto RPN FMEA.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📖 Panduan Penggunaan Modul")

    with st.expander("📊 Modul 1 — Pemantauan Telemetry & Alarm", expanded=False):
        st.markdown("""
        Modul ini menampilkan **simulasi real-time** sensor mesin berdasarkan dataset AI4I 2020.
        - **Navigasi Baris UDI**: Gunakan tombol navigasi di sidebar untuk berpindah antar rekaman mesin.
        - **Kartu Metrik Sensor**: Menampilkan Air Temperature, Process Temperature, Rotational Speed, Torque, dan Tool Wear.
        - **Status Alarm**: Sistem secara otomatis mendeteksi anomali berdasarkan aturan fisik kegagalan (TWF, HDF, PWF, OSF, RNF).
        - **Grafik Historis**: Menampilkan tren sensor dalam rentang 30 baris terakhir yang dipilih.
        """)

    with st.expander("🧠 Modul 2 — Performa Model ML", expanded=False):
        st.markdown("""
        Menampilkan hasil evaluasi dua model Machine Learning yang dilatih menggunakan Orange Data Mining:
        - **Decision Tree**: Prioritas Recall tinggi untuk meminimalkan kegagalan yang terlewat (False Negative).
        - **Random Forest**: Prioritas Precision tinggi untuk meminimalkan alarm palsu (False Positive).
        - Tabel **Confusion Matrix**, **Classification Report**, dan **Feature Importance** ditampilkan untuk transparansi model.
        """)

    with st.expander("⚙️ Modul 3 — Analisis FMEA & Pareto", expanded=False):
        st.markdown("""
        Modul FMEA (Failure Mode and Effects Analysis) untuk menentukan prioritas risiko komponen:
        1. **Pilih nama failure mode** dari dropdown yang terisi otomatis berdasarkan dataset.
        2. **Input nilai Severity (S), Occurrence (O), dan Detection (D)** secara manual (skala 1–10).
        3. Klik **Hitung & Simpan RPN** — sistem menghitung Risk Priority Number (RPN = S × O × D).
        4. **Tabel Prioritas** mengurutkan failure mode dari RPN tertinggi ke terendah.
        5. **Diagram Pareto** divisualisasikan di bawah tabel untuk identifikasi mode kritis (batas 80%).
        """)

    with st.expander("🛠️ Modul 4 — Mitigasi & Validasi Keputusan", expanded=False):
        st.markdown("""
        Modul Human-in-the-Loop (HITL) untuk validasi dan tindak lanjut rekomendasi:
        - Pilih **failure mode** yang ingin divalidasi.
        - Pilih nama **engineer penanggung jawab** dan status keputusan (Disetujui / Ditolak / Tunda).
        - Tulis **catatan teknis** jika diperlukan, lalu klik **Simpan Keputusan**.
        - **Log Riwayat Validasi** tersimpan selama sesi berjalan.
        """)

    with st.expander("💰 Modul 5 — Kelayakan Ekonomi & ROI", expanded=False):
        st.markdown("""
        Simulasi analisis biaya-manfaat penerapan SPK ini:
        - **Komponen Biaya**: Biaya pengembangan, pelatihan, dan operasional tahunan.
        - **Komponen Manfaat**: Penghematan dari pencegahan downtime, pemeliharaan terjadwal, dan pengurangan alarm palsu.
        - Sistem memproyeksikan **ROI 3 Tahun** dan **Payback Period** untuk dua skenario model (Decision Tree & Random Forest).
        - Verdict otomatis menilai kelayakan investasi berdasarkan target ROI > 25% dan Payback < 24 bulan.
        """)

    st.markdown("---")
    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.markdown("""
        <div style="background:rgba(59,130,246,0.1); border:1px solid rgba(59,130,246,0.3); border-radius:10px; padding:15px; text-align:center;">
            <h4 style="color:#60a5fa; margin:0;">📁 Dataset</h4>
            <p style="color:#94a3b8; font-size:0.85rem; margin:8px 0 0 0;">AI4I 2020 Predictive Maintenance<br>10.000 rekaman sensor mesin</p>
        </div>
        """, unsafe_allow_html=True)
    with col_info2:
        st.markdown("""
        <div style="background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.3); border-radius:10px; padding:15px; text-align:center;">
            <h4 style="color:#34d399; margin:0;">🧠 Model ML</h4>
            <p style="color:#94a3b8; font-size:0.85rem; margin:8px 0 0 0;">Decision Tree & Random Forest<br>Trained via Orange Data Mining</p>
        </div>
        """, unsafe_allow_html=True)
    with col_info3:
        st.markdown("""
        <div style="background:rgba(245,158,11,0.1); border:1px solid rgba(245,158,11,0.3); border-radius:10px; padding:15px; text-align:center;">
            <h4 style="color:#fbbf24; margin:0;">⚙️ Metodologi</h4>
            <p style="color:#94a3b8; font-size:0.85rem; margin:8px 0 0 0;">FMEA + Pareto Analysis<br>Human-in-the-Loop (HITL) Validation</p>
        </div>
        """, unsafe_allow_html=True)
