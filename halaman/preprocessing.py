import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

from utils import (NUM, PETA_WARNA, bagi_data, buat_pra, fmt, kotak, muat_data, ringkas_kualitas_data,
                   siapkan_xy, tata_letak_plotly)

st.title("Preprocessing")
st.caption("Data dibersihkan agar model tidak menghitung dobel dan tidak menghafal")

q = ringkas_kualitas_data()
X, y = siapkan_xy()
Xtr, Xte, ytr, yte = bagi_data()

t1, t2, t3, t4 = st.tabs(["Langkah cleaning", "Sebelum vs sesudah", "Scaling & encoding", "Split & pipeline"])

with t1:
    tabel = pd.DataFrame([
        ("Cek duplikat", f"{q['duplikat']} baris duplikat", "Tidak ada yang dihapus", "Cegah pasien terhitung dobel"),
        ("Cek data kosong", f"{q['missing']} missing", "Imputasi median / modus di dalam pipeline", "Aman bila data baru ada yang kosong"),
        ("Cek anomali fisik", f"{q['anomali']} baris nilai <= 0", "Tidak ada yang dibuang", "Usia, tekanan darah, kolesterol, detak jantung harus positif"),
        ("Kode fitur kategorik", "Sudah berupa angka (0, 1, 2, 3)", "One-hot encoding di dalam pipeline", "Kode bukan urutan, jangan dihitung sebagai jarak"),
        ("Target", "0 = tidak sakit, 1 = sakit", "Dipakai apa adanya (sakit = kelas positif)", "Recall dihitung untuk kelas sakit"),
        ("Outlier", f"{q['outlier_baris']} baris (IQR, 5 fitur numerik)", "Dipertahankan", "Nilai klinis ekstrem tetap valid"),
        ("Skala fitur", "Rentang numerik sangat berbeda", "StandardScaler dalam pipeline", "K-NN dan Logistic Regression sensitif skala"),
    ], columns=["Langkah", "Kondisi data", "Tindakan", "Alasan"])
    st.dataframe(tabel, width="stretch", hide_index=True)
    st.caption("Cleaning memastikan tiap pasien terhitung sekali dan preprocessing tidak bocor. "
               "Pada dataset ini tidak ada baris yang perlu dihapus.")

with t2:
    df = muat_data()
    pra = buat_pra().fit(Xtr)
    nama = [n.split("__", 1)[1] for n in pra.get_feature_names_out()]
    enc = pd.DataFrame(pra.transform(X.head(5)), columns=nama).round(3)
    c1, c2 = st.columns(2)
    with c1:
        kotak(f"<h3 style='margin:0'>{df.shape[0]} x {df.shape[1]}</h3>13 fitur (kode angka) + target", "sebelum", "SEBELUM")
        st.dataframe(df.head(5), width="stretch", hide_index=True)
    with c2:
        kotak(f"<h3 style='margin:0'>{df.shape[0]} x {len(nama)}</h3>numerik di-scale + kategorik di-one-hot", "sesudah", "SESUDAH")
        st.dataframe(enc, width="stretch", hide_index=True)
    a, b, c = st.columns(3)
    a.metric("Baris dibuang", 0)
    b.metric("Data latih : data uji", f"{len(Xtr)} : {len(Xte)}", help="Split 80/20 stratified")
    c.metric("Imputer, scaler, encoder", "Dalam pipeline", help="Di-fit hanya pada data latih")

with t3:
    rentang = X[NUM].max() - X[NUM].min()
    st.write("Fitur numerik memiliki skala berbeda (kolesterol ratusan, oldpeak satuan). K-NN dan Logistic Regression "
             "sensitif terhadap skala sehingga **StandardScaler** dipakai. Fitur kategorik di-**one-hot encode** karena "
             "kodenya (mis. cp = 0...3) hanya label, bukan urutan. Decision Tree dan Random Forest tidak membutuhkan scaling.")
    st.metric("Disparitas skala numerik (rentang terbesar / terkecil)", f"{rentang.max() / rentang.min():,.0f}x".replace(",", "."))
    fitur = st.selectbox("Bandingkan sebaran fitur numerik", NUM, index=2)
    sc = StandardScaler().fit(Xtr[[fitur]])
    asli, baku = Xtr[fitur], sc.transform(Xtr[[fitur]]).ravel()
    fig = go.Figure()
    fig.add_histogram(x=asli, name="Sebelum scaling", marker_color=PETA_WARNA["Sakit"], opacity=0.75, nbinsx=30)
    fig.add_histogram(x=baku, name="Sesudah StandardScaler", marker_color=PETA_WARNA["Tidak sakit"], opacity=0.75, nbinsx=30, xaxis="x2")
    fig.update_layout(xaxis=dict(domain=[0, 0.48], title=f"{fitur} (asli)"), xaxis2=dict(domain=[0.52, 1], title="z-score"), bargap=0.05)
    st.plotly_chart(tata_letak_plotly(fig, 320), width="stretch")
    a, b = st.columns(2)
    a.metric("Mean / SD (asli)", f"{fmt(asli.mean(), 3)} / {fmt(asli.std(), 3)}")
    b.metric("Mean / SD (setelah scaling)", f"{fmt(baku.mean(), 3)} / {fmt(baku.std(ddof=0), 3)}")
    st.caption("StandardScaler hanya menggeser dan menyamakan skala, bentuk sebaran (skewness) tidak berubah.")

with t4:
    st.subheader("Alur modelling")
    a, b, c, d = st.columns(4)
    for kol, (j, ket, det) in zip([a, b, c, d], [
        ("1. Split 80/20", f"Stratified: {len(Xtr)} latih, {len(Xte)} uji", "Proporsi sakit sama di data latih dan uji."),
        ("2. Pipeline", "Imputer + scaler/encoder + model", "Semua di-fit hanya pada data latih di setiap fold."),
        ("3. Stratified 5-Fold CV", "Hanya pada data latih", "Data uji tidak dipakai untuk memilih model."),
        ("4. Uji akhir", f"Sekali pada {len(Xte)} data uji", "random_state = 42 agar hasil dapat diulang."),
    ]):
        with kol:
            with st.container(border=True):
                st.markdown(f"**{j}**")
                st.write(ket)
                st.caption(det)
    st.subheader("Komposisi kelas setelah split")
    kom = pd.DataFrame({"Data latih": ytr.value_counts().sort_index().values,
                        "Data uji": yte.value_counts().sort_index().values}, index=["Tidak sakit", "Sakit"])
    st.dataframe(kom, width="stretch")
    st.code(
        "pra = ColumnTransformer([\n"
        "    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), NUM),\n"
        "    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),\n"
        "                      ('onehot', OneHotEncoder(handle_unknown='ignore'))]), CAT),\n"
        "])\n"
        "pipeline = Pipeline([('pra', pra), ('model', KNeighborsClassifier())])\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)",
        language="python")
