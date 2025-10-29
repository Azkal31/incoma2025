# ======================================================
# 🐟 Dashboard Produksi Ikan PPN Karangantu Interaktif 2025
# ======================================================

import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ======================================================
# Konfigurasi Halaman
# ======================================================
st.set_page_config(
    page_title="Dashboard PPN Karangantu Interaktif",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================================
# Custom CSS
# ======================================================
st.markdown("""
<style>
    body { font-family: 'Arial', sans-serif; }
    .main-header { font-size: 2.5rem; color: #1E88E5; text-align: center; font-weight: bold; margin-bottom: 1rem; }
    .kpi-card { padding: 1.5rem; border-radius: 10px; color: white; text-align: center; margin-bottom: 1rem; }
    .kpi-value { font-size: 2rem; font-weight: bold; }
    .kpi-label { font-size: 0.9rem; opacity: 0.9; }
    .filter-section { background: #f0f4f8; padding: 1rem; border-radius: 10px; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

# ======================================================
# ETL FUNCTION
# ======================================================
@st.cache_data
def extract_transform_load(uploaded_file=None):
    if uploaded_file is None:
        return None
    try:
        content = uploaded_file.getvalue().decode('utf-8')
        df = pd.read_csv(StringIO(content), sep=None, engine='python')
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('[()]','', regex=True)

        required_cols = ['tahun','bulan','jenis_ikan','volume_produksi_kg']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            st.error(f"Kolom berikut tidak ditemukan: {', '.join(missing)}")
            st.stop()

        df['volume_produksi_kg'] = pd.to_numeric(df['volume_produksi_kg'].astype(str).replace(['-', '', ' ', 'nan'], '0'), errors='coerce').fillna(0)
        df['jenis_ikan'] = df['jenis_ikan'].astype(str).str.strip()
        df = df.drop_duplicates(subset=['tahun','bulan','jenis_ikan'])

        bulan_order = ['januari','februari','maret','april','mei','juni','juli','agustus','september','oktober','november','desember']
        df['bulan_num'] = df['bulan'].str.lower().map({b:i+1 for i,b in enumerate(bulan_order)}).fillna(1)
        df['tanggal'] = pd.to_datetime(df['tahun'].astype(str) + '-' + df['bulan_num'].astype(int).astype(str) + '-01', errors='coerce')

        return df
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        return None

# ======================================================
# KPI CARDS
# ======================================================
def create_kpi_cards(df, col1, col2, col3, col4):
    if df.empty or df['volume_produksi_kg'].sum() == 0:
        metrics = [("0 kg", "Total Produksi"), ("0 kg", "Rata-rata/Bulan"),
                   ("0", "Jenis Ikan"), ("N/A", "Tahun Terbaik")]
    else:
        total_produksi = df['volume_produksi_kg'].sum()
        rata_bulanan = df.groupby(['tahun','bulan'])['volume_produksi_kg'].sum().mean()
        jumlah_jenis = df['jenis_ikan'].nunique()
        tahun_terbaik = df.groupby('tahun')['volume_produksi_kg'].sum().idxmax()

        metrics = [
            (f"{int(total_produksi):,} kg", "Total Produksi"),
            (f"{int(rata_bulanan):,} kg", "Rata-rata/Bulan"),
            (f"{jumlah_jenis}", "Jenis Ikan"),
            (f"{tahun_terbaik}", "Tahun Terbaik")
        ]

    colors = ['linear-gradient(135deg, #1E88E5, #42A5F5)',
              'linear-gradient(135deg, #43A047, #66BB6A)',
              'linear-gradient(135deg, #FB8C00, #FFA726)',
              'linear-gradient(135deg, #8E24AA, #AB47BC)']

    for (val, label), col, color in zip(metrics, [col1, col2, col3, col4], colors):
        col.markdown(f"""
        <div style="background:{color}; padding:1.5rem; border-radius:10px; color:white; text-align:center; margin-bottom:1rem;">
            <div style="font-size:2rem; font-weight:bold;">{val}</div>
            <div style="font-size:0.9rem; opacity:0.9;">{label}</div>
        </div>
        """, unsafe_allow_html=True)

# ======================================================
# VISUALIZATION
# ======================================================
def plot_trend_tahunan(df):
    df_bulanan = df.groupby('tanggal')['volume_produksi_kg'].sum().reset_index()
    fig = px.line(df_bulanan, x='tanggal', y='volume_produksi_kg', title='📈 Tren Produksi Ikan Bulanan',
                  labels={'volume_produksi_kg':'Volume Produksi (kg)','tanggal':'Periode'})
    fig.update_traces(line_color='#1E88E5', line_width=3, hovertemplate='Bulan: %{x}<br>Volume: %{y} kg')
    fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
    return fig

def plot_top_species(df, n=10):
    top_species = df.groupby('jenis_ikan')['volume_produksi_kg'].sum().nlargest(n).reset_index()
    fig = px.bar(top_species, x='volume_produksi_kg', y='jenis_ikan', orientation='h',
                 title=f'🏆 Top {n} Jenis Ikan',
                 color='volume_produksi_kg',
                 color_continuous_scale=['#43A047','#FFA726','#1E88E5'],
                 hover_data={'volume_produksi_kg':':,.0f'})
    fig.update_layout(yaxis={'categoryorder':'total ascending'}, height=500, showlegend=False)
    return fig

def plot_heatmap_bulanan(df):
    pivot_data = df.groupby(['tahun','bulan'])['volume_produksi_kg'].sum().reset_index()
    pivot_table = pivot_data.pivot(index='bulan', columns='tahun', values='volume_produksi_kg')
    bulan_order = ['Januari','Februari','Maret','April','Mei','Juni','Juli','Agustus','September','Oktober','November','Desember']
    pivot_table = pivot_table.reindex(bulan_order)
    fig = px.imshow(pivot_table.T, labels=dict(x="Bulan", y="Tahun", color="Volume (kg)"),
                    title='🔥 Heatmap Produksi Bulanan per Tahun',
                    color_continuous_scale=['#1E88E5','#43A047','#FFA726'], aspect='auto')
    fig.update_layout(height=400)
    return fig

def plot_comparison_yearly(df):
    yearly_prod = df.groupby('tahun')['volume_produksi_kg'].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=yearly_prod['tahun'], y=yearly_prod['volume_produksi_kg'],
                         text=yearly_prod['volume_produksi_kg'].apply(lambda x: f'{int(x):,}'),
                         textposition='auto', marker_color='#FFA726', hovertemplate='Tahun: %{x}<br>Volume: %{y} kg'))
    fig.update_layout(title='📊 Perbandingan Produksi Tahunan', xaxis_title='Tahun', yaxis_title='Volume Produksi (kg)', height=400)
    return fig

# ======================================================
# PREDIKSI 2025
# ======================================================
def predict_2025(df):
    df_bulanan = df.groupby('tanggal')['volume_produksi_kg'].sum().sort_index()
    model = ExponentialSmoothing(df_bulanan, trend='add', seasonal='add', seasonal_periods=12)
    fit_model = model.fit()
    pred_2025 = fit_model.forecast(12)
    pred_2025.index = pd.date_range(start='2025-01-01', periods=12, freq='MS')
    return pred_2025

# ======================================================
# EVALUASI MODEL
# ======================================================
def evaluate_model(df):
    df_bulanan = df.groupby('tanggal')['volume_produksi_kg'].sum().sort_index()
    if len(df_bulanan) < 24:
        return None, None
    train = df_bulanan[:-12]
    test = df_bulanan[-12:]
    model = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=12)
    fit_model = model.fit()
    pred = fit_model.forecast(12)
    mae = mean_absolute_error(test, pred)
    mse = mean_squared_error(test, pred)
    rmse = np.sqrt(mse)
    return mae, rmse

# ======================================================
# INSIGHT OTOMATIS
# ======================================================
def generate_insight(df):
    if df.empty:
        st.info("Tidak ada data untuk dianalisis.")
        return
    yearly_sum = df.groupby('tahun')['volume_produksi_kg'].sum()
    top_year = yearly_sum.idxmax()
    top_species = df.groupby('jenis_ikan')['volume_produksi_kg'].sum().idxmax()
    st.markdown("### 💡 Insight Otomatis")
    st.write(f"- Tahun produksi tertinggi: **{top_year}**")
    st.write(f"- Jenis ikan dengan volume terbesar: **{top_species}**")
    st.write("- Hasil analisis mendukung pengambilan keputusan produksi berkelanjutan")

# ======================================================
# MAIN APP
# ======================================================
def main():
    st.markdown('<h1 class="main-header">🐟 Dashboard Produksi Ikan PPN Karangantu</h1>', unsafe_allow_html=True)
    st.markdown("---")

    with st.sidebar:
        st.header("📁 Upload Data")
        uploaded_file = st.file_uploader("Upload file CSV/TXT", type=['csv','txt'])
        st.markdown("---")
        st.header("🔧 Filter Data")

    if uploaded_file:
        df = extract_transform_load(uploaded_file)
        if df is None or df.empty:
            st.error("❌ Format file tidak sesuai.")
            return
        st.success(f'✅ Data berhasil dimuat! Total {len(df)} baris.')

        # FILTER INTERAKTIF
        with st.sidebar:
            st.markdown('<div class="filter-section"><b>Tahun</b></div>', unsafe_allow_html=True)
            selected_years = st.multiselect("Pilih Tahun", sorted(df['tahun'].unique()), default=sorted(df['tahun'].unique()))
            
            st.markdown('<div class="filter-section"><b>Bulan</b></div>', unsafe_allow_html=True)
            selected_months = st.multiselect("Pilih Bulan", df['bulan'].unique(), default=df['bulan'].unique())

            st.markdown('<div class="filter-section"><b>Jenis Ikan</b></div>', unsafe_allow_html=True)
            jenis_options = sorted(df['jenis_ikan'].unique())
            selected_species = st.multiselect("Pilih Jenis Ikan", jenis_options,
                                              default=jenis_options[:20] if len(jenis_options)>20 else jenis_options)

        df_filtered = df[(df['tahun'].isin(selected_years)) & 
                         (df['bulan'].isin(selected_months)) & 
                         (df['jenis_ikan'].isin(selected_species))]

        if df_filtered.empty:
            st.warning("⚠️ Tidak ada data sesuai filter.")
            return

        # KPI
        col1, col2, col3, col4 = st.columns(4)
        create_kpi_cards(df_filtered, col1, col2, col3, col4)

        # GRAFIK INTERAKTIF
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_trend_tahunan(df_filtered), use_container_width=True)
        with col2:
            st.plotly_chart(plot_comparison_yearly(df_filtered), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_top_species(df_filtered), use_container_width=True)
        with col2:
            st.plotly_chart(plot_heatmap_bulanan(df_filtered), use_container_width=True)

        # PREDIKSI 2025 INTERAKTIF
        if st.checkbox("🔮 Prediksi Produksi 2025"):
            pred_2025 = predict_2025(df_filtered)
            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(
                x=pred_2025.index, y=pred_2025.values,
                mode='lines+markers',
                line=dict(color='#43A047', width=3),
                marker=dict(color='#FFA726', size=8),
                hovertemplate='Bulan: %{x}<br>Prediksi: %{y:,.0f} kg'
            ))
            fig_pred.update_layout(title="🔮 Prediksi Produksi 2025 (kg)",
                                   xaxis_title="Bulan", yaxis_title="Volume Produksi (kg)",
                                   plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
            st.plotly_chart(fig_pred, use_container_width=True)

            st.write("Prediksi bulanan 2025 (kg):")
            st.dataframe(pred_2025.apply(lambda x: f"{int(x):,}"))

            mae, rmse = evaluate_model(df_filtered)
            if mae is not None:
                st.markdown("### 🧪 Evaluasi Model Prediksi")
                st.write(f"**MAE (Kesalahan Absolut Rata-rata):** {mae:,.2f} kg — rata-rata prediksi meleset sekitar {mae:,.0f} kg dari data sebenarnya.")
                st.write(f"**RMSE (Kesalahan Akar Rata-Rata Kuadrat):** {rmse:,.2f} kg — kesalahan besar mempengaruhi ±{rmse:,.0f} kg.")

            else:
                st.info("Data historis kurang untuk evaluasi (minimal 24 bulan).")

        st.markdown("---")
        generate_insight(df_filtered)

        # DATA DETAIL
        st.subheader("📋 Data Detail")
        df_display = df_filtered.groupby(['tahun','bulan','jenis_ikan'])['volume_produksi_kg'].sum().reset_index()
        df_display = df_display.sort_values(['tahun','volume_produksi_kg'], ascending=[False,False])
        st.dataframe(df_display, use_container_width=True, height=400)

        csv = df_display.to_csv(index=False)
        st.download_button(label="📥 Download Data (CSV)", data=csv, file_name="produksi_ikan_filtered.csv", mime="text/csv")

    else:
        st.info("👈 Silakan upload file data di sidebar.")

if __name__ == "__main__":
    main()

st.markdown("""
<div style="text-align:center; color:gray; font-size:0.85rem; margin-top:1rem;">
    &copy; 2025 | Dibuat oleh <b>Muhammad Azkal Azkiya</b> – INCOMA
</div>
""", unsafe_allow_html=True)

