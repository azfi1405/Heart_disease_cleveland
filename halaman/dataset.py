import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (FEATURES, KAMUS, LABELS, NAMA_FITUR, PETA_WARNA, TARGET, fmt, kotak, muat_data,
                   nama_status, ringkas_kualitas_data, tata_letak_plotly)

st.title("Tentang Dataset")
st.caption("Heart Disease Cleveland (UCI), versi bersih 303 pasien")

df = muat_data()
q = ringkas_kualitas_data()

t1, t2, t3, t4 = st.tabs(["Latar belakang", "Struktur fitur", "Data mentah", "Distribusi target"])

with t1:
    c1, c2, c3 = st.columns(3)
    with c1:
        kotak("Dataset berisi data klinis pasien yang diperiksa karena dugaan penyakit jantung: usia, tekanan darah, "
              "kolesterol, hasil EKG, dan hasil uji latihan. Data ini sering dipakai sebagai acuan belajar klasifikasi medis.",
              "info", "LATAR BELAKANG")
    with c2:
        kotak("Menentukan apakah pasien terindikasi sakit jantung (1) atau tidak (0) dari 13 atribut klinis. "
              "Kesalahan tidak setara: pasien sakit yang terprediksi sehat (false negative) jauh lebih berbahaya.",
              "info", "MASALAH")
    with c3:
        kotak("Membandingkan algoritma klasifikasi pada data yang sudah bersih, lalu memilih yang terbaik dengan "
              "metrik yang sesuai: recall kelas sakit, F1-Score, dan ROC-AUC.", "info", "TUJUAN")
    st.markdown("**Pertanyaan utama:** algoritma mana yang paling andal menemukan pasien sakit pada data klinis ini?")

with t2:
    st.write("Ada **13 atribut klinis**: 5 numerik dan 8 kategorik (sudah dikodekan angka), ditambah kolom target.")
    st.dataframe(KAMUS, width="stretch", hide_index=True)
    with st.expander("Arti kode tiap fitur kategorik"):
        st.dataframe(pd.DataFrame([(NAMA_FITUR[k], ", ".join(f"{c} = {n}" for c, n in v.items()))
                                   for k, v in LABELS.items()], columns=["Fitur", "Kode"]),
                     width="stretch", hide_index=True)

with t3:
    a, b, c = st.columns(3)
    a.metric("Baris (sampel)", q["baris"])
    b.metric("Kolom", q["kolom"])
    c.metric("Sel nilai fitur", f"{q['baris'] * 13:,}".replace(",", "."))
    pilih = st.radio("Tampilkan", ["Semua", "Tidak sakit", "Sakit"], horizontal=True)
    n = st.slider("Jumlah baris", 5, 50, 10)
    tampil = df if pilih == "Semua" else df[df[TARGET] == (1 if pilih == "Sakit" else 0)]
    st.dataframe(tampil.head(n), width="stretch", hide_index=True)
    with st.expander("Tipe data tiap kolom"):
        st.dataframe(df.dtypes.astype(str).rename("Tipe").to_frame(), width="stretch")
    with st.expander("Statistik deskriptif"):
        st.dataframe(df.describe().T.round(3), width="stretch")

with t4:
    cA, cB = st.columns([1, 1])
    dist = pd.DataFrame({"Status": [f"Tidak sakit: {q['sehat']}", f"Sakit: {q['sakit']}"],
                         "Jumlah": [q["sehat"], q["sakit"]]})
    fig = px.pie(dist, names="Status", values="Jumlah", hole=0.5, color="Status",
                 color_discrete_sequence=[PETA_WARNA["Tidak sakit"], PETA_WARNA["Sakit"]])
    cA.plotly_chart(tata_letak_plotly(fig, 340), width="stretch")
    with cB:
        st.metric("Tidak sakit", f"{q['sehat']} ({fmt(q['sehat'] / q['baris'] * 100, 1)}%)")
        st.metric("Sakit", f"{q['sakit']} ({fmt(q['sakit'] / q['baris'] * 100, 1)}%)")
        st.metric("Rasio tidak sakit : sakit", f"{fmt(q['rasio'], 2)} : 1")
    st.caption("Kelas hampir seimbang, jadi tidak perlu SMOTE; cukup stratified split dan metrik yang sesuai.")
