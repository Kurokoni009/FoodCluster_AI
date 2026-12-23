from pathlib import Path
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from threadpoolctl import threadpool_limits

st.set_page_config(
    page_title='FoodCluster AI',
    page_icon='🌾',
    layout='wide',
    initial_sidebar_state='expanded'
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / '1790225290.csv'
OUTPUT_DIR = BASE_DIR / 'outputs'
REPORT_PATH = BASE_DIR / 'reports' / 'Laporan_Akhir_UAS_ADM.pdf'
NOTEBOOK_PATH = BASE_DIR / 'notebooks' / 'Kode_Proyek_UAS.ipynb'
FEATURES = ['Indeks Ketersediaan', 'Indeks Keterjangkauan', 'Indeks Pemanfaatan']
SHORT_FEATURES = ['Ketersediaan', 'Keterjangkauan', 'Pemanfaatan']
YEARS = [2024, 2025, 2026]
ALGORITHMS = ['K-Means', 'Hierarchical', 'GMM', 'DBSCAN']
PARAMS = {
    2024: {
        'K-Means': {'k': 2},
        'Hierarchical': {'k': 2},
        'GMM': {'components': 2},
        'DBSCAN': {'eps': 0.9450908041847137, 'min_samples': 5}
    },
    2025: {
        'K-Means': {'k': 2},
        'Hierarchical': {'k': 2},
        'GMM': {'components': 2},
        'DBSCAN': {'eps': 0.8715125741867374, 'min_samples': 5}
    },
    2026: {
        'K-Means': {'k': 2},
        'Hierarchical': {'k': 2},
        'GMM': {'components': 2},
        'DBSCAN': {'eps': 0.6212406977691883, 'min_samples': 5}
    }
}

st.markdown(
    '''
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root {
        --ink: rgb(26, 45, 68);
        --muted: rgb(101, 119, 141);
        --blue: rgb(41, 112, 166);
        --blue-soft: rgb(229, 240, 249);
        --mint: rgb(226, 243, 237);
        --surface: rgb(255, 255, 255);
    }
    html, body, [class*='css'] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: linear-gradient(180deg, rgb(245, 249, 253) 0%, rgb(249, 251, 253) 58%, rgb(244, 249, 247) 100%);
        color: var(--ink);
    }
    .block-container {
        max-width: 1480px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }
    div[data-testid=stSidebar] {
        background: linear-gradient(180deg, rgb(18, 42, 67) 0%, rgb(27, 62, 88) 55%, rgb(25, 72, 78) 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    div[data-testid=stSidebar] * {
        color: rgb(241, 247, 251);
    }
    div[data-testid=stSidebar] hr {
        border-color: rgba(255,255,255,0.16);
    }
    div[data-testid=stSidebar] label {
        font-weight: 600;
    }
    div[data-testid=stMetric] {
        background: rgba(255,255,255,0.94);
        border: 1px solid rgb(225, 234, 242);
        padding: 1rem 1.05rem;
        border-radius: 18px;
        box-shadow: 0 7px 24px rgba(27, 55, 82, 0.045);
    }
    div[data-testid=stMetricLabel] {
        color: rgb(102, 119, 139);
        font-weight: 600;
    }
    div[data-testid=stMetricValue] {
        color: rgb(28, 66, 96);
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
    }
    .hero-card {
        background: linear-gradient(120deg, rgb(22, 57, 88) 0%, rgb(39, 111, 136) 58%, rgb(68, 139, 129) 100%);
        border-radius: 25px;
        padding: 1.8rem 2rem;
        color: white;
        box-shadow: 0 14px 34px rgba(28, 72, 101, 0.15);
        margin-bottom: 1.2rem;
    }
    .hero-eyebrow {
        color: rgba(255,255,255,0.78);
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .hero-title {
        font-family: 'Manrope', sans-serif;
        font-size: clamp(1.65rem, 3vw, 2.5rem);
        font-weight: 800;
        line-height: 1.15;
        margin: 0.55rem 0;
    }
    .hero-copy {
        color: rgba(255,255,255,0.86);
        font-size: 0.98rem;
        max-width: 760px;
        line-height: 1.65;
    }
    .section-kicker {
        color: rgb(61, 117, 143);
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }
    .section-title {
        color: rgb(30, 55, 77);
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.35rem;
        margin: 0 0 0.25rem 0;
    }
    .section-copy {
        color: rgb(103, 120, 139);
        font-size: 0.92rem;
        margin-bottom: 0.8rem;
    }
    .soft-card {
        background: rgba(255,255,255,0.92);
        border: 1px solid rgb(225, 234, 242);
        border-radius: 19px;
        padding: 1rem 1.15rem;
        box-shadow: 0 8px 24px rgba(31, 58, 82, 0.035);
    }
    .insight-card {
        background: linear-gradient(135deg, rgb(232, 243, 250) 0%, rgb(235, 247, 243) 100%);
        border: 1px solid rgb(218, 235, 233);
        border-radius: 18px;
        padding: 1rem 1.2rem;
        color: rgb(42, 76, 91);
        line-height: 1.6;
    }
    .tag-pill {
        display: inline-block;
        background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.25);
        border-radius: 999px;
        padding: 0.32rem 0.72rem;
        color: white;
        font-size: 0.78rem;
        font-weight: 700;
        margin-right: 0.35rem;
    }
    .stButton button, .stDownloadButton button, .stLinkButton a {
        border-radius: 13px;
        border: 1px solid rgb(205, 222, 234);
        font-weight: 700;
        transition: all 0.18s ease;
    }
    .stButton button:hover, .stDownloadButton button:hover, .stLinkButton a:hover {
        border-color: rgb(83, 145, 171);
        transform: translateY(-1px);
        box-shadow: 0 7px 18px rgba(37, 92, 124, 0.11);
    }
    div[data-testid=stDataFrame] {
        border: 1px solid rgb(225, 234, 242);
        border-radius: 15px;
        overflow: hidden;
        background: white;
    }
    div[data-baseweb=select] > div, div[data-baseweb=input] > div {
        border-radius: 12px;
    }
    .footer-note {
        color: rgb(125, 140, 156);
        font-size: 0.78rem;
        text-align: center;
        padding-top: 1.6rem;
    }
    </style>
    ''',
    unsafe_allow_html=True
)


def section_header(kicker, title, description=''):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{description}</div>', unsafe_allow_html=True)


def metric_card(label, value, delta=None):
    st.metric(label, value, delta)


def calculate_metrics(X, labels):
    labels = np.asarray(labels)
    assigned = labels != -1
    X_eval = np.asarray(X)[assigned]
    labels_eval = labels[assigned]
    unique_labels = np.unique(labels_eval)
    n_clusters = len(unique_labels)
    coverage = float(assigned.mean())
    noise_pct = float((~assigned).mean() * 100)
    result = {
        'n_clusters': n_clusters,
        'coverage': coverage,
        'noise_pct': noise_pct,
        'silhouette': np.nan,
        'dbi': np.nan,
        'ch': np.nan
    }
    if n_clusters >= 2 and len(labels_eval) > n_clusters:
        result['silhouette'] = silhouette_score(X_eval, labels_eval)
        result['dbi'] = davies_bouldin_score(X_eval, labels_eval)
        result['ch'] = calinski_harabasz_score(X_eval, labels_eval)
    return result


def fit_selected_model(algorithm, X, params, random_state=42):
    if algorithm == 'K-Means':
        model = KMeans(n_clusters=params['k'], n_init=20, random_state=random_state)
    elif algorithm == 'Hierarchical':
        model = AgglomerativeClustering(n_clusters=params['k'], linkage='ward')
    elif algorithm == 'GMM':
        model = GaussianMixture(
            n_components=params['components'],
            covariance_type='full',
            n_init=5,
            reg_covar=1e-6,
            random_state=random_state
        )
    elif algorithm == 'DBSCAN':
        model = DBSCAN(eps=params['eps'], min_samples=params['min_samples'])
    else:
        raise ValueError('Algoritma tidak dikenal')
    return model, model.fit_predict(X)


@st.cache_data(show_spinner='Memuat dataset dan menghitung hasil clustering sesuai konfigurasi notebook...')
def load_analysis():
    if not DATA_PATH.exists():
        raise FileNotFoundError('Dataset tidak ditemukan pada folder data.')
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    required = FEATURES + ['Tahun', 'Nama Kabupaten', 'Nama Provinsi', 'Kode Prov', 'Kode Kab/Kota']
    missing = [name for name in required if name not in data.columns]
    if missing:
        raise ValueError(f'Kolom wajib tidak ditemukan: {missing}')
    for column in FEATURES + ['Tahun', 'Kode Prov', 'Kode Kab/Kota']:
        data[column] = pd.to_numeric(data[column], errors='coerce')
    data = data.dropna(subset=FEATURES + ['Tahun']).copy()
    data['Tahun'] = data['Tahun'].astype(int)
    data = data.loc[data['Tahun'].isin(YEARS)].reset_index(drop=True)
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(data[FEATURES])
    scaled_features = ['Z_' + feature for feature in FEATURES]
    scaled_data = data.copy()
    scaled_data[scaled_features] = scaled_values
    pca = PCA(n_components=2, random_state=42)
    pca_values = pca.fit_transform(scaled_data[scaled_features])
    scaled_data['PC1'] = pca_values[:, 0]
    scaled_data['PC2'] = pca_values[:, 1]
    label_frame = pd.DataFrame(index=scaled_data.index)
    result_rows = []
    with threadpool_limits(limits=1):
        for year in YEARS:
            indices = scaled_data.index[scaled_data['Tahun'] == year].to_numpy()
            X = scaled_data.loc[indices, scaled_features].to_numpy()
            for algorithm in ALGORITHMS:
                model, labels = fit_selected_model(algorithm, X, PARAMS[year][algorithm])
                label_name = f'Cluster {algorithm}'
                label_frame.loc[indices, label_name] = labels.astype(int)
                metrics = calculate_metrics(X, labels)
                result_rows.append({
                    'Tahun': year,
                    'Algoritma': algorithm,
                    'Parameter': PARAMS[year][algorithm],
                    'Jumlah cluster': metrics['n_clusters'],
                    'Cakupan (%)': metrics['coverage'] * 100,
                    'Noise (%)': metrics['noise_pct'],
                    'Silhouette': metrics['silhouette'],
                    'DBI': metrics['dbi'],
                    'CH': metrics['ch']
                })
    for algorithm in ALGORITHMS:
        name = f'Cluster {algorithm}'
        label_frame[name] = label_frame[name].astype('Int64')
    combined = pd.concat([scaled_data, label_frame], axis=1)
    full_results = pd.DataFrame(result_rows)
    annual_mean = data.groupby('Tahun')[FEATURES].mean().reset_index()
    annual_mean.columns = ['Tahun'] + SHORT_FEATURES
    identity_audit = []
    for year in YEARS:
        group = data.loc[data['Tahun'] == year]
        identity_audit.append({
            'Tahun': year,
            'Jumlah baris': len(group),
            'Kode wilayah unik': group['Kode Kab/Kota'].nunique(),
            'Baris dengan kode berulang': int(group['Kode Kab/Kota'].duplicated(keep=False).sum()),
            'Nama wilayah unik': group['Nama Kabupaten'].nunique()
        })
    outlier_rows = []
    for year in YEARS:
        group = data.loc[data['Tahun'] == year]
        for feature, short in zip(FEATURES, SHORT_FEATURES):
            q1 = group[feature].quantile(0.25)
            q3 = group[feature].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            count = int(((group[feature] < lower) | (group[feature] > upper)).sum())
            outlier_rows.append({
                'Tahun': year,
                'Dimensi': short,
                'Batas bawah': lower,
                'Batas atas': upper,
                'Jumlah indikasi outlier': count,
                'Persentase (%)': count / len(group) * 100
            })
    return (
        data,
        combined,
        full_results,
        annual_mean,
        pd.DataFrame(identity_audit),
        pd.DataFrame(outlier_rows),
        pca.explained_variance_ratio_.tolist()
    )


@st.cache_data

def load_output(filename):
    path = OUTPUT_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


try:
    data, combined, full_results, annual_mean, identity_audit, outlier_table, pca_variance = load_analysis()
except Exception as error:
    st.error(f'Aplikasi tidak dapat memuat analisis: {error}')
    st.stop()

ranking = load_output('bootstrap_means_overall.csv')
friedman = load_output('friedman_results.csv')
posthoc = load_output('wilcoxon_holm_results.csv')
cluster_profile_saved = load_output('cluster_profile.csv')
cluster_matching = load_output('cluster_matching.csv')

with st.sidebar:
    st.markdown(
        '''
        <div style='padding:0.7rem 0.35rem 1rem 0.35rem;'>
            <div style='font-size:2rem;'>🌾</div>
            <div style='font-family:Manrope,sans-serif;font-size:1.32rem;font-weight:800;'>FoodCluster AI</div>
            <div style='font-size:0.78rem;color:rgba(241,247,251,0.72);margin-top:0.2rem;'>Food Security Clustering Dashboard</div>
        </div>
        ''',
        unsafe_allow_html=True
    )
    st.divider()
    page = st.radio(
        'NAVIGASI',
        [
            'Dashboard',
            'Dataset',
            'Eksplorasi Data',
            'Proses Clustering',
            'Perbandingan Algoritma',
            'Analisis Wilayah',
            'Uji Statistik',
            'Tentang Penelitian'
        ],
        label_visibility='visible'
    )
    st.divider()
    st.markdown('<div style="font-size:0.78rem;color:rgba(241,247,251,0.72);line-height:1.6;">Universitas Negeri Surabaya<br>S1 Kecerdasan Artifisial<br>Data IKP 2024–2026</div>', unsafe_allow_html=True)


if page == 'Dashboard':
    st.markdown(
        '''
        <div class='hero-card'>
            <div class='hero-eyebrow'>Dashboard penelitian • 2024–2026</div>
            <div class='hero-title'>Pemetaan Karakteristik<br>Ketahanan Pangan Indonesia</div>
            <div class='hero-copy'>Eksplorasi dan pengelompokan kabupaten/kota berdasarkan dimensi ketersediaan, keterjangkauan, dan pemanfaatan pangan menggunakan empat algoritma clustering.</div>
            <div style='margin-top:1rem;'><span class='tag-pill'>1.542 observasi</span><span class='tag-pill'>3 dimensi</span><span class='tag-pill'>4 algoritma</span></div>
        </div>
        ''',
        unsafe_allow_html=True
    )
    section_header('Ringkasan penelitian', 'Gambaran umum', 'Ringkasan data dan hasil pemodelan berdasarkan notebook analisis.')
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card('Total observasi', f'{len(data):,}'.replace(',', '.'))
    with c2:
        metric_card('Wilayah per tahun', '514')
    with c3:
        metric_card('Provinsi', str(data['Nama Provinsi'].nunique()))
    with c4:
        metric_card('Algoritma diuji', '4')
    st.write('')
    left, right = st.columns([1.45, 1])
    with left:
        section_header('Tren dimensi', 'Rata-rata indeks ketahanan pangan', 'Perubahan nilai rata-rata tiga dimensi pada periode penelitian.')
        trend = px.line(
            annual_mean.melt(id_vars='Tahun', var_name='Dimensi', value_name='Rata-rata'),
            x='Tahun', y='Rata-rata', color='Dimensi', markers=True,
            color_discrete_sequence=['rgb(54,124,175)', 'rgb(220,151,76)', 'rgb(82,159,137)']
        )
        trend.update_layout(height=360, legend_title_text='', margin=dict(l=8, r=8, t=15, b=8), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(trend, use_container_width=True, config={'displayModeBar': False})
    with right:
        section_header('Hasil utama', 'Algoritma terbaik', 'Pemilihan berdasarkan rata-rata peringkat empat metrik evaluasi bootstrap.')
        if not ranking.empty:
            winner = ranking.sort_values('mean_rank').iloc[0]
            st.markdown('<div class="soft-card"><div style="font-size:0.78rem;color:rgb(99,120,139);font-weight:700;">ALGORITMA TERPILIH</div><div style="font-family:Manrope,sans-serif;font-size:2rem;color:rgb(36,92,126);font-weight:800;margin:0.35rem 0;">K-Means</div><div style="font-size:0.9rem;color:rgb(96,115,133);">Mean rank terbaik: <b>2,0000</b></div><hr style="border:0;border-top:1px solid rgb(226,235,241);margin:0.85rem 0;"><div style="font-size:0.88rem;line-height:1.8;color:rgb(52,79,100);">ARI rata-rata <b>0,9069</b><br>Cakupan data <b>100%</b><br>CH rata-rata <b>434,3361</b></div></div>', unsafe_allow_html=True)
        st.write('')
        st.markdown('<div class="insight-card"><b>Insight:</b> DBSCAN unggul pada Silhouette dan DBI di observasi non-noise, tetapi K-Means memberikan keseimbangan terbaik karena mempertahankan seluruh observasi dan memiliki kestabilan ARI tertinggi.</div>', unsafe_allow_html=True)
    section_header('Kinerja algoritma', 'Peringkat rata-rata bootstrap', 'Nilai mean rank yang lebih rendah menunjukkan posisi yang lebih baik dalam perbandingan gabungan.')
    if not ranking.empty:
        rank_chart = px.bar(ranking.sort_values('mean_rank'), x='mean_rank', y='algorithm', orientation='h', text='mean_rank', color='algorithm', color_discrete_sequence=px.colors.qualitative.Set2)
        rank_chart.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        rank_chart.update_layout(height=300, showlegend=False, xaxis_title='Mean rank', yaxis_title='', margin=dict(l=8, r=35, t=10, b=10), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(rank_chart, use_container_width=True, config={'displayModeBar': False})
    st.caption('Hasil clustering bersifat eksploratif dan tidak menggantikan klasifikasi resmi kerentanan pangan.')


elif page == 'Dataset':
    section_header('Data penelitian', 'Dataset kabupaten/kota', 'Jelajahi data Indeks Ketahanan Pangan yang digunakan dalam penelitian.')
    f1, f2, f3 = st.columns([0.8, 1, 1.4])
    with f1:
        year_filter = st.selectbox('Tahun', ['Semua tahun'] + YEARS, key='dataset_year')
    with f2:
        province_filter = st.selectbox('Provinsi', ['Semua provinsi'] + sorted(data['Nama Provinsi'].dropna().unique().tolist()), key='dataset_province')
    with f3:
        search_text = st.text_input('Cari kabupaten/kota', placeholder='Ketik nama wilayah...', key='dataset_search')
    view = combined.copy()
    if year_filter != 'Semua tahun':
        view = view.loc[view['Tahun'] == year_filter]
    if province_filter != 'Semua provinsi':
        view = view.loc[view['Nama Provinsi'] == province_filter]
    if search_text.strip():
        mask = view['Nama Kabupaten'].astype(str).str.contains(search_text.strip(), case=False, na=False)
        view = view.loc[mask]
    show_cols = ['Tahun', 'Nama Provinsi', 'Nama Kabupaten', 'Kode Kab/Kota'] + FEATURES + ['IKP', 'Kelompok IKP', 'Status Kerentanan', 'Cluster K-Means']
    show_cols = [column for column in show_cols if column in view.columns]
    st.caption(f'{len(view):,} baris ditampilkan'.replace(',', '.'))
    st.dataframe(view[show_cols], use_container_width=True, hide_index=True, height=490)
    csv_data = view[show_cols].to_csv(index=False).encode('utf-8-sig')
    st.download_button('Unduh data hasil filter (CSV)', csv_data, file_name='foodcluster_dataset_filtered.csv', mime='text/csv')
    st.write('')
    section_header('Audit data', 'Pemeriksaan identitas wilayah', 'Kode kabupaten/kota yang berulang dipertahankan sesuai berkas sumber; tidak dihapus otomatis.')
    st.dataframe(identity_audit, use_container_width=True, hide_index=True)
    st.info('Berkas CSV yang dianalisis memuat tiga indeks dimensi agregat. Dua belas indikator dasar tidak tersedia sebagai kolom terpisah pada file yang digunakan.')


elif page == 'Eksplorasi Data':
    section_header('Eksplorasi', 'Memahami karakteristik data', 'Lihat distribusi, tren, hubungan antarvariabel, dan indikasi outlier sebelum proses clustering.')
    year_choice = st.selectbox('Pilih tahun analisis', YEARS, index=0, key='explore_year')
    year_data = data.loc[data['Tahun'] == year_choice].copy()
    metric_data = year_data[FEATURES].agg(['mean', 'median', 'std', 'min', 'max']).T.reset_index()
    metric_data.columns = ['Dimensi', 'Mean', 'Median', 'Standar deviasi', 'Minimum', 'Maksimum']
    m1, m2, m3 = st.columns(3)
    for col, feature, short in zip([m1, m2, m3], FEATURES, SHORT_FEATURES):
        with col:
            metric_card(short, f'{year_data[feature].mean():.2f}', f'Median {year_data[feature].median():.2f}')
    st.write('')
    left, right = st.columns(2)
    with left:
        section_header('Distribusi', 'Boxplot tiga dimensi', f'Persebaran nilai indeks pada {year_choice}.')
        box_data = year_data.melt(id_vars=['Tahun'], value_vars=FEATURES, var_name='Dimensi', value_name='Nilai')
        box_data['Dimensi'] = box_data['Dimensi'].str.replace('Indeks ', '', regex=False)
        fig = px.box(box_data, x='Dimensi', y='Nilai', color='Dimensi', points='outliers', color_discrete_sequence=['rgb(63,132,177)', 'rgb(221,153,84)', 'rgb(81,159,137)'])
        fig.update_layout(height=360, showlegend=False, xaxis_title='', yaxis_title='Nilai indeks', margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    with right:
        section_header('Sebaran', 'Distribusi frekuensi', f'Histogram nilai indeks pada {year_choice}.')
        hist_feature = st.selectbox('Pilih dimensi', SHORT_FEATURES, key='hist_feature')
        selected_feature = FEATURES[SHORT_FEATURES.index(hist_feature)]
        hist = px.histogram(year_data, x=selected_feature, nbins=24, color_discrete_sequence=['rgb(66,132,171)'])
        hist.update_layout(height=360, xaxis_title='Nilai indeks', yaxis_title='Jumlah wilayah', margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(hist, use_container_width=True, config={'displayModeBar': False})
    section_header('Hubungan variabel', 'Scatter plot dan korelasi', 'Amati hubungan antar pasangan dimensi pada tahun terpilih.')
    sx, sy = st.columns(2)
    with sx:
        x_feature = st.selectbox('Sumbu X', FEATURES, index=0, key='scatter_x')
    with sy:
        y_feature = st.selectbox('Sumbu Y', FEATURES, index=1, key='scatter_y')
    scatter = px.scatter(year_data, x=x_feature, y=y_feature, hover_name='Nama Kabupaten', hover_data=['Nama Provinsi'], color_discrete_sequence=['rgb(48,123,164)'], opacity=0.62)
    scatter.update_layout(height=410, margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(scatter, use_container_width=True, config={'displayModeBar': False})
    corr = year_data[FEATURES].corr()
    corr.index = SHORT_FEATURES
    corr.columns = SHORT_FEATURES
    heat = px.imshow(corr, text_auto='.2f', color_continuous_scale='Blues', zmin=-1, zmax=1, aspect='auto')
    heat.update_layout(height=330, coloraxis_colorbar_title='Korelasi', margin=dict(l=5, r=5, t=10, b=5), paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(heat, use_container_width=True, config={'displayModeBar': False})
    section_header('Deteksi nilai ekstrem', 'Ringkasan indikasi outlier IQR', 'Outlier merupakan indikasi statistik dan tidak otomatis dihapus karena dapat menggambarkan kondisi wilayah yang nyata.')
    st.dataframe(outlier_table.loc[outlier_table['Tahun'] == year_choice].round(2), use_container_width=True, hide_index=True)


elif page == 'Proses Clustering':
    section_header('Pemodelan', 'Eksplorasi hasil clustering', 'Pilih tahun dan algoritma untuk melihat partisi wilayah, ukuran cluster, dan metrik evaluasi.')
    q1, q2 = st.columns(2)
    with q1:
        year_choice = st.selectbox('Tahun analisis', YEARS, key='cluster_year')
    with q2:
        algorithm_choice = st.selectbox('Algoritma', ALGORITHMS, key='cluster_algorithm')
    label_column = f'Cluster {algorithm_choice}'
    result_row = full_results.loc[(full_results['Tahun'] == year_choice) & (full_results['Algoritma'] == algorithm_choice)].iloc[0]
    model_data = combined.loc[combined['Tahun'] == year_choice].copy()
    model_data['Label'] = model_data[label_column].astype(str)
    model_data['Label'] = model_data['Label'].replace({'-1': 'Noise'})
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card('Jumlah cluster', str(int(result_row['Jumlah cluster'])))
    with k2:
        metric_card('Cakupan data', f"{result_row['Cakupan (%)']:.2f}%")
    with k3:
        metric_card('Noise', f"{result_row['Noise (%)']:.2f}%")
    with k4:
        metric_card('Silhouette', f"{result_row['Silhouette']:.4f}" if pd.notna(result_row['Silhouette']) else 'Tidak tersedia')
    left, right = st.columns([1.25, 0.9])
    with left:
        section_header('Visualisasi PCA', f'{algorithm_choice} • {year_choice}', 'Proyeksi dua komponen untuk membantu melihat pola pemisahan cluster. PCA tidak menjadi masukan clustering utama.')
        fig = px.scatter(model_data, x='PC1', y='PC2', color='Label', hover_name='Nama Kabupaten', hover_data=['Nama Provinsi', 'Indeks Ketersediaan', 'Indeks Keterjangkauan', 'Indeks Pemanfaatan'], color_discrete_sequence=px.colors.qualitative.Safe, opacity=0.75)
        fig.update_traces(marker=dict(size=8, line=dict(width=0.35, color='white')))
        fig.update_layout(height=490, legend_title_text='Cluster', margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    with right:
        section_header('Metrik evaluasi', 'Kualitas hasil', 'Metrik dihitung pada observasi yang ditetapkan ke cluster. Pada DBSCAN, noise dikecualikan dari metrik internal.')
        metric_table = pd.DataFrame({
            'Metrik': ['Silhouette', 'Davies–Bouldin', 'Calinski–Harabasz', 'Cakupan', 'Noise'],
            'Nilai': [result_row['Silhouette'], result_row['DBI'], result_row['CH'], result_row['Cakupan (%)'], result_row['Noise (%)']]
        })
        st.dataframe(metric_table, use_container_width=True, hide_index=True)
        st.markdown('<div class="insight-card"><b>Parameter model</b><br>' + str(result_row['Parameter']) + '</div>', unsafe_allow_html=True)
    section_header('Ukuran kelompok', 'Jumlah anggota setiap cluster', 'Jumlah wilayah yang masuk ke setiap label hasil algoritma.')
    sizes = model_data['Label'].value_counts().rename_axis('Cluster').reset_index(name='Jumlah anggota')
    size_chart = px.bar(sizes, x='Cluster', y='Jumlah anggota', color='Cluster', text='Jumlah anggota', color_discrete_sequence=px.colors.qualitative.Safe)
    size_chart.update_layout(height=300, showlegend=False, margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(size_chart, use_container_width=True, config={'displayModeBar': False})
    st.dataframe(model_data[['Tahun', 'Nama Provinsi', 'Nama Kabupaten'] + FEATURES + ['Label']], use_container_width=True, hide_index=True, height=380)
    download_data = model_data[['Tahun', 'Nama Provinsi', 'Nama Kabupaten', 'Kode Kab/Kota'] + FEATURES + ['Label']].to_csv(index=False).encode('utf-8-sig')
    st.download_button('Unduh anggota cluster (CSV)', download_data, file_name=f'cluster_{algorithm_choice}_{year_choice}.csv', mime='text/csv')


elif page == 'Perbandingan Algoritma':
    section_header('Evaluasi model', 'Perbandingan empat algoritma', 'Bandingkan hasil clustering pada data penuh dan ringkasan evaluasi bootstrap.')
    year_choice = st.selectbox('Tahun hasil data penuh', ['Semua tahun'] + YEARS, key='compare_year')
    result_view = full_results.copy()
    if year_choice != 'Semua tahun':
        result_view = result_view.loc[result_view['Tahun'] == year_choice]
    show = result_view.rename(columns={
        'Tahun': 'Tahun', 'Algoritma': 'Algoritma', 'Jumlah cluster': 'Cluster',
        'Cakupan (%)': 'Cakupan (%)', 'Noise (%)': 'Noise (%)', 'Silhouette': 'Silhouette', 'DBI': 'DBI', 'CH': 'CH'
    }).copy()
    st.dataframe(show[['Tahun', 'Algoritma', 'Cluster', 'Cakupan (%)', 'Noise (%)', 'Silhouette', 'DBI', 'CH']].round(4), use_container_width=True, hide_index=True)
    metric_choice = st.selectbox('Metrik yang divisualisasikan', ['Silhouette', 'DBI', 'CH'], key='compare_metric')
    bar = px.bar(result_view, x='Tahun', y=metric_choice, color='Algoritma', barmode='group', text_auto='.3f', color_discrete_sequence=px.colors.qualitative.Set2)
    bar.update_layout(height=370, margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', legend_title_text='Algoritma')
    st.plotly_chart(bar, use_container_width=True, config={'displayModeBar': False})
    section_header('Evaluasi bootstrap', 'Peringkat gabungan algoritma', 'Rata-rata metrik bootstrap dan mean rank dari 30 replikasi yang dijalankan pada setiap kombinasi tahun dan algoritma.')
    if not ranking.empty:
        ranking_show = ranking.rename(columns={
            'algorithm': 'Algoritma', 'mean_rank': 'Mean rank', 'mean_silhouette': 'Silhouette',
            'mean_dbi': 'DBI', 'mean_ch': 'CH', 'mean_ARI': 'ARI', 'mean_coverage': 'Cakupan', 'mean_noise_pct': 'Noise (%)'
        }).copy()
        ranking_show['Cakupan'] = ranking_show['Cakupan'] * 100
        st.dataframe(ranking_show.round(4), use_container_width=True, hide_index=True)
        rank_fig = px.bar(ranking_show.sort_values('Mean rank'), x='Mean rank', y='Algoritma', color='Algoritma', orientation='h', text='Mean rank', color_discrete_sequence=px.colors.qualitative.Set2)
        rank_fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        rank_fig.update_layout(height=300, showlegend=False, xaxis_title='Mean rank (lebih rendah lebih baik)', yaxis_title='', margin=dict(l=5, r=38, t=10, b=5), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(rank_fig, use_container_width=True, config={'displayModeBar': False})
    st.info('Nilai pada tabel data penuh berasal dari model final yang diterapkan pada seluruh observasi setiap tahun. Rata-rata pada tabel bootstrap berasal dari pengulangan bootstrap, sehingga kedua tabel memiliki dasar perhitungan berbeda.')


elif page == 'Analisis Wilayah':
    section_header('Eksplorasi wilayah', 'Cari kabupaten/kota', 'Telusuri profil tiga dimensi dan label K-Means suatu wilayah sepanjang periode penelitian.')
    region_frame = data[['Nama Provinsi', 'Nama Kabupaten']].drop_duplicates().copy()
    region_frame['Pilihan'] = region_frame['Nama Kabupaten'].astype(str) + ' • ' + region_frame['Nama Provinsi'].astype(str)
    region_options = sorted(region_frame['Pilihan'].tolist())
    search_region = st.text_input('Cari wilayah', placeholder='Contoh: Aceh Barat, Surabaya, Bandung...')
    filtered_options = [name for name in region_options if search_region.lower() in name.lower()] if search_region else region_options
    if not filtered_options:
        st.warning('Wilayah tidak ditemukan. Periksa kembali ejaan nama kabupaten/kota.')
    else:
        selected_region = st.selectbox('Pilih kabupaten/kota', filtered_options)
        selected_name, selected_province = selected_region.split(' • ', 1)
        region_data = combined.loc[(combined['Nama Kabupaten'] == selected_name) & (combined['Nama Provinsi'] == selected_province)].sort_values('Tahun')
        st.markdown(f'<div class="soft-card"><div style="font-size:0.77rem;color:rgb(100,120,139);font-weight:700;">WILAYAH TERPILIH</div><div style="font-family:Manrope,sans-serif;font-size:1.45rem;font-weight:800;color:rgb(35,79,108);">{selected_name}</div><div style="color:rgb(103,120,139);">{selected_province}</div></div>', unsafe_allow_html=True)
        st.write('')
        st.dataframe(region_data[['Tahun'] + FEATURES + ['IKP', 'Cluster K-Means']], use_container_width=True, hide_index=True)
        trend_region = region_data.melt(id_vars='Tahun', value_vars=FEATURES, var_name='Dimensi', value_name='Nilai')
        trend_region['Dimensi'] = trend_region['Dimensi'].str.replace('Indeks ', '', regex=False)
        line = px.line(trend_region, x='Tahun', y='Nilai', color='Dimensi', markers=True, color_discrete_sequence=['rgb(54,124,175)', 'rgb(220,151,76)', 'rgb(82,159,137)'])
        line.update_layout(height=350, legend_title_text='', margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(line, use_container_width=True, config={'displayModeBar': False})
        for _, row in region_data.iterrows():
            label = int(row['Cluster K-Means'])
            group_name = 'Relatif tinggi' if (row['Tahun'] in [2024, 2025] and label == 0) or (row['Tahun'] == 2026 and label == 1) else 'Relatif rendah'
            st.caption(f"{int(row['Tahun'])}: Cluster {label} — kelompok dengan profil relatif {group_name.lower()} berdasarkan tiga dimensi.")
        csv_region = region_data.to_csv(index=False).encode('utf-8-sig')
        st.download_button('Unduh riwayat wilayah (CSV)', csv_region, file_name='riwayat_ketahanan_pangan_wilayah.csv', mime='text/csv')
    st.caption('Label cluster bersifat teknis dan dapat bertukar antar-tahun. Interpretasi kelompok didasarkan pada profil indeks, bukan nomor cluster.')


elif page == 'Uji Statistik':
    section_header('Analisis statistik', 'Stabilitas dan pengujian perbedaan', 'Ringkasan bootstrap, uji Friedman, uji lanjut Wilcoxon-Holm, dan MANOVA satu-sampel sebagaimana diimplementasikan dalam notebook.')
    st.markdown('<div class="insight-card"><b>Catatan pembacaan:</b> replikasi bootstrap berasal dari dataset yang sama dan saling bertumpang tindih. Karena itu, p-value diperlakukan sebagai hasil komparatif eksploratif, bukan inferensi populasi yang sepenuhnya independen.</div>', unsafe_allow_html=True)
    section_header('Pengujian keseluruhan', 'Hasil uji Friedman', 'Friedman menguji apakah terdapat perbedaan di antara empat algoritma pada setiap tahun dan metrik.')
    if not friedman.empty:
        year_filter = st.selectbox('Tahun uji', ['Semua tahun'] + YEARS, key='friedman_year')
        metric_filter = st.selectbox('Metrik uji', ['Semua metrik'] + sorted(friedman['Metrik'].unique().tolist()), key='friedman_metric')
        friedman_view = friedman.copy()
        if year_filter != 'Semua tahun':
            friedman_view = friedman_view.loc[friedman_view['Tahun'] == year_filter]
        if metric_filter != 'Semua metrik':
            friedman_view = friedman_view.loc[friedman_view['Metrik'] == metric_filter]
        st.dataframe(friedman_view.round(5), use_container_width=True, hide_index=True)
    section_header('Uji lanjutan', 'Wilcoxon signed-rank dengan koreksi Holm', 'Seluruh pasangan algoritma pada kombinasi tahun dan metrik yang memiliki hasil Friedman signifikan.')
    if not posthoc.empty:
        h1, h2, h3 = st.columns(3)
        with h1:
            post_year = st.selectbox('Tahun', ['Semua tahun'] + YEARS, key='post_year')
        with h2:
            post_metric = st.selectbox('Metrik', ['Semua metrik'] + sorted(posthoc['Metrik'].unique().tolist()), key='post_metric')
        with h3:
            post_sig = st.selectbox('Hasil', ['Semua pasangan', 'Signifikan', 'Tidak signifikan'], key='post_sig')
        post_view = posthoc.copy()
        if post_year != 'Semua tahun':
            post_view = post_view.loc[post_view['Tahun'] == post_year]
        if post_metric != 'Semua metrik':
            post_view = post_view.loc[post_view['Metrik'] == post_metric]
        if post_sig == 'Signifikan':
            post_view = post_view.loc[post_view['Signifikan'] == True]
        elif post_sig == 'Tidak signifikan':
            post_view = post_view.loc[post_view['Signifikan'] == False]
        st.caption(f'{len(post_view)} pasangan ditampilkan dari {len(posthoc)} hasil uji lanjut.')
        st.dataframe(post_view.round(5), use_container_width=True, hide_index=True, height=430)
        post_csv = posthoc.to_csv(index=False).encode('utf-8-sig')
        st.download_button('Unduh seluruh 72 hasil Wilcoxon-Holm (CSV)', post_csv, file_name='hasil_wilcoxon_holm_72_pasangan.csv', mime='text/csv')
    section_header('Perubahan lintas tahun', 'MANOVA satu-sampel', 'Pengujian vektor rata-rata enam skor selisih terhadap nol pada 506 pasangan wilayah.')
    m1, m2, m3 = st.columns(3)
    with m1:
        metric_card('Wilks’ lambda', '0,3014')
    with m2:
        metric_card('F value', '193,1966')
    with m3:
        metric_card('p-value', '< 0,001')
    st.markdown('<div class="soft-card"><b>Interpretasi</b><br>Vektor rata-rata enam perubahan dimensi ketahanan pangan berbeda dari nol secara multivariat. Analisis ini bukan Repeated Measures MANOVA klasik. Hasil diperlakukan sebagai eksploratif karena pencocokan panel menggunakan nama provinsi dan kabupaten/kota serta pemeriksaan asumsi multivariat belum lengkap.</div>', unsafe_allow_html=True)


elif page == 'Tentang Penelitian':
    st.markdown(
        '''
        <div class='hero-card'>
            <div class='hero-eyebrow'>Tentang proyek</div>
            <div class='hero-title'>FoodCluster AI</div>
            <div class='hero-copy'>Dashboard interaktif untuk mengeksplorasi pengelompokan kabupaten/kota di Indonesia berdasarkan dimensi ketahanan pangan tahun 2024–2026.</div>
        </div>
        ''',
        unsafe_allow_html=True
    )
    section_header('Informasi akademik', 'Identitas penelitian', 'Pengembangan aplikasi ini merupakan media penyajian hasil proyek Analisis Data Multivariat.')
    st.markdown('<div class="soft-card"><b>Judul</b><br>Pengelompokan Kabupaten/Kota di Indonesia Berdasarkan Dimensi Ketahanan Pangan Menggunakan Empat Algoritma Clustering Tahun 2024–2026<br><br><b>Penulis</b><br>Narendra Farel Arivanto — 25032014021<br>Nadhif Dafa Aditra — 25032014029<br><br><b>Dosen pengampu</b><br>Ike Fitriyaningsih, M.Si.<br><br><b>Program studi</b><br>S1 Kecerdasan Artifisial, Universitas Negeri Surabaya</div>', unsafe_allow_html=True)
    st.write('')
    section_header('Ruang lingkup analisis', 'Metodologi', 'Empat algoritma diterapkan secara terpisah pada tahun 2024, 2025, dan 2026.')
    flow_cols = st.columns(4)
    flow_items = [
        ('01', 'K-Means', 'Berbasis centroid'),
        ('02', 'Hierarchical', 'Ward linkage'),
        ('03', 'GMM', 'Model campuran Gaussian'),
        ('04', 'DBSCAN', 'Berbasis kepadatan')
    ]
    for col, item in zip(flow_cols, flow_items):
        with col:
            st.markdown(f'<div class="soft-card"><div style="color:rgb(75,133,158);font-weight:800;font-size:0.75rem;">{item[0]}</div><div style="font-family:Manrope,sans-serif;font-weight:800;color:rgb(36,76,102);margin:0.3rem 0;">{item[1]}</div><div style="font-size:0.8rem;color:rgb(111,128,145);">{item[2]}</div></div>', unsafe_allow_html=True)
    st.write('')
    st.info('Dataset yang digunakan memuat tiga indeks dimensi agregat. Hasil pengelompokan merupakan analisis eksploratif, bukan penetapan resmi status kerentanan pangan.')
    st.link_button('Buka sumber dataset data.go.id', 'https://data.go.id/dataset/dataset/indeks-ketahanan-pangan-ikp-tingkat-kabupaten-kota-tahun-2024-2026-12-indikator')
    downloads = st.columns(2)
    with downloads[0]:
        if REPORT_PATH.exists():
            st.download_button('Unduh laporan akhir (PDF)', REPORT_PATH.read_bytes(), file_name='Laporan_Akhir_UAS_ADM.pdf', mime='application/pdf')
    with downloads[1]:
        if NOTEBOOK_PATH.exists():
            st.download_button('Unduh notebook asli (IPYNB)', NOTEBOOK_PATH.read_bytes(), file_name='Kode_Proyek_UAS.ipynb', mime='application/x-ipynb+json')

st.markdown('<div class="footer-note">FoodCluster AI · Project Akhir Analisis Data Multivariat · Universitas Negeri Surabaya</div>', unsafe_allow_html=True)
