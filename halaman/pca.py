import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from utils import (PETA_WARNA, RANDOM_STATE, WARNA_NETRAL, WARNA_SAKIT, bagi_data, buat_pra, buat_pipa, fmt,
                   kotak, nama_status, tata_letak_plotly)

st.title("Reduksi Dimensi (PCA)")
st.caption("Dari fitur hasil preprocessing menjadi komponen utama yang menjaga sebagian besar varians")

Xtr, Xte, ytr, yte = bagi_data()
pra = buat_pra().fit(Xtr)
Z = pra.transform(Xtr)
n_asli = Z.shape[1]

c1, c2, c3 = st.columns(3)
with c1:
    kotak("<b>Scaling wajib</b><br>Fitur numerik di-StandardScaler sebelum PCA karena PCA sensitif terhadap skala.", "info")
with c2:
    kotak("<b>Target varians</b><br><code>n_components</code> dipilih dari target varians kumulatif, bukan menebak jumlah kolom.", "info")
with c3:
    kotak("<b>Tanpa leakage</b><br>Imputer, scaler, encoder, PCA, dan model berada dalam satu Pipeline.", "info")

target = st.slider("Target varians yang dipertahankan", 0.80, 0.99, 0.95, 0.01)
pca_penuh = PCA(random_state=RANDOM_STATE).fit(Z)
rasio = pca_penuh.explained_variance_ratio_
kum = np.cumsum(rasio)
n_komp = int(np.searchsorted(kum, target) + 1)

a, b, c = st.columns(3)
a.metric("Fitur setelah encoding", n_asli, help="5 numerik + hasil one-hot 8 fitur kategorik")
b.metric("Komponen utama", n_komp, f"-{(1 - n_komp / n_asli) * 100:.0f}% dimensi", delta_color="off")
c.metric("Varians terjaga", f"{kum[n_komp - 1] * 100:.2f}%".replace(".", ","))

col_l, col_r = st.columns(2)
with col_l:
    x = list(range(1, n_asli + 1))
    fig = go.Figure()
    fig.add_bar(x=x, y=rasio, name="Varians per komponen", marker_color="#adb5bd")
    fig.add_scatter(x=x, y=kum, name="Varians kumulatif", mode="lines+markers", line=dict(color=WARNA_SAKIT))
    fig.add_hline(y=target, line_dash="dash", annotation_text=f"{target * 100:.0f}%")
    fig.add_vline(x=n_komp, line_dash="dot")
    fig.update_layout(title="Scree plot dan varians kumulatif", xaxis_title="Komponen", yaxis_title="Proporsi varians")
    st.plotly_chart(tata_letak_plotly(fig, 380), width="stretch")
with col_r:
    p2 = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
    P = p2.transform(Z)
    dd = pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1], "Status": nama_status(ytr.values)})
    f2 = px.scatter(dd, x="PC1", y="PC2", color="Status", opacity=0.8, color_discrete_map=PETA_WARNA,
                    title=f"Proyeksi 2D data latih ({p2.explained_variance_ratio_.sum() * 100:.1f}% varians)".replace(".", ",", 1))
    st.plotly_chart(tata_letak_plotly(f2, 380), width="stretch")
st.caption("Proyeksi 2D hanya menjaga sebagian varians; kelompok sakit dan tidak sakit mulai terpisah tetapi masih tumpang tindih.")

st.header("Dampak PCA terhadap performa dan efisiensi")
st.write(f"K-NN dilatih pada **{n_asli} fitur hasil encoding (baseline)** dan pada **{n_komp} komponen PCA**. "
         "Waktu diukur langsung di mesin ini sehingga dapat berbeda dari laporan.")


@st.cache_data
def bandingkan(n):
    hasil = {}
    for nama, pipa in [
        ("Baseline", buat_pipa(KNeighborsClassifier(n_neighbors=5))),
        ("PCA", Pipeline([("pra", buat_pra()), ("pca", PCA(n_components=n, random_state=RANDOM_STATE)),
                          ("model", KNeighborsClassifier(n_neighbors=5))])),
    ]:
        t0 = time.perf_counter(); pipa.fit(Xtr, ytr); tl = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = pipa.predict(Xte); ti = time.perf_counter() - t0
        hasil[nama] = dict(acc=accuracy_score(yte, pred), f1=f1_score(yte, pred),
                           auc=roc_auc_score(yte, pipa.predict_proba(Xte)[:, 1]), tl=tl, ti=ti)
    return hasil


h = bandingkan(n_komp)
bm, pc = h["Baseline"], h["PCA"]
tabel = pd.DataFrame({
    "Metrik": ["Jumlah fitur", "Varians terjaga", "Waktu latih (detik)", "Waktu inferensi (detik)",
               "Akurasi uji", "F1-Score (sakit)", "ROC-AUC"],
    f"Baseline ({n_asli} fitur)": [str(n_asli), "100%", fmt(bm["tl"], 3), fmt(bm["ti"], 3), fmt(bm["acc"]), fmt(bm["f1"]), fmt(bm["auc"])],
    f"PCA ({n_komp} komponen)": [str(n_komp), f"{kum[n_komp - 1] * 100:.2f}%".replace(".", ","), fmt(pc["tl"], 3),
                                 fmt(pc["ti"], 3), fmt(pc["acc"]), fmt(pc["f1"]), fmt(pc["auc"])],
})
st.dataframe(tabel, width="stretch", hide_index=True)

a, b, c = st.columns(3)
with a:
    kotak(f"<b>Dimensi turun {(1 - n_komp / n_asli) * 100:.0f}%</b><br>Akurasi uji {fmt(bm['acc'])} menjadi {fmt(pc['acc'])}, "
          f"F1 {fmt(bm['f1'])} menjadi {fmt(pc['f1'])} (data uji hanya {len(yte)} sampel).", "sesudah")
with b:
    kotak("<b>Kecepatan belum berubah berarti</b><br>Data hanya 303 baris sehingga selisih waktu sangat kecil dan bergantung mesin; "
          "manfaat kecepatan baru nyata pada data besar.", "info")
with c:
    kotak("<b>Komponen ortogonal</b><br>Antarkomponen tidak berkorelasi, jadi multikolinearitas hilang secara matematis.", "sesudah")

with st.expander("Kontribusi fitur pada komponen utama (loading)"):
    nama = [n.split("__", 1)[1] for n in pra.get_feature_names_out()]
    pca_t = PCA(n_components=n_komp, random_state=RANDOM_STATE).fit(Z)
    muat = pd.DataFrame(pca_t.components_.T, index=nama, columns=[f"PC{i + 1}" for i in range(n_komp)])
    st.dataframe(muat.iloc[:, :5].style.format("{:.3f}").background_gradient(cmap="RdBu_r", axis=None), width="stretch")
    st.caption("Lima komponen pertama.")
