import pandas as pd
import streamlit as st

from utils import (CAT, FEATURES, LABELS, NAMA_FITUR, NUM, SPEK_NUM, WARNA_SAKIT, WARNA_SEHAT, fmt, kotak,
                   model_prediksi, profil, siapkan_xy)

st.title("Prediksi Satu Pasien")
st.caption("Masukkan 13 data klinis pasien, lalu model memprediksi tidak sakit (0) atau sakit jantung (1)")

X, y = siapkan_xy()
modelmodel = model_prediksi()


def isi(nilai):
    for f in FEATURES:
        st.session_state[f"in_{f}"] = float(nilai[f]) if f in NUM else int(nilai[f])


if "in_age" not in st.session_state:
    isi(profil(X, X.index == X.index))

st.subheader("1. Pilih model dan contoh data")
c1, c2 = st.columns([1.2, 1])
nama_model = c1.selectbox("Model", list(modelmodel.keys()), help="K-NN + optimasi adalah model hasil Grid Search")
ambang = c2.slider("Ambang probabilitas sakit", 0.05, 0.95, 0.50, 0.05,
                   help="Menurunkan ambang (di bawah 0,5) menaikkan recall sakit dengan risiko lebih banyak false positive.")

b1, b2, b3, _ = st.columns([1, 1, 1, 2])
b1.button("Contoh tidak sakit", on_click=lambda: isi(profil(X, y == 0)), width="stretch")
b2.button("Contoh sakit", on_click=lambda: isi(profil(X, y == 1)), width="stretch")
b3.button("Median / modus semua", on_click=lambda: isi(profil(X, y.notna())), width="stretch")
st.caption("Tombol mengisi semua kolom dengan nilai tipikal (median untuk numerik, modus untuk kategorik) kelas yang dipilih. Nilai bisa diubah manual di bawah.")

st.subheader("2. Data klinis pasien")
kol = st.columns(3)
for i, f in enumerate(FEATURES):
    with kol[i % 3]:
        if f in NUM:
            lo, hi, langkah, bentuk = SPEK_NUM[f]
            st.number_input(NAMA_FITUR[f], min_value=lo, max_value=hi, step=langkah, format=bentuk, key=f"in_{f}",
                            help=f"Rentang di dataset: {X[f].min():g} sampai {X[f].max():g}")
        else:
            st.selectbox(NAMA_FITUR[f], list(LABELS[f].keys()), key=f"in_{f}",
                         format_func=lambda v, f=f: f"{v} - {LABELS[f][v]}")

baris = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in FEATURES}])
luar = [f for f in NUM if not (X[f].min() <= baris.at[0, f] <= X[f].max())]
if luar:
    st.warning(f"{len(luar)} nilai berada di luar rentang data latih ({', '.join(luar)}). Prediksi bisa kurang andal.",
               icon=":material/warning:")

st.subheader("3. Hasil prediksi")
if st.button("Prediksi", type="primary"):
    m = modelmodel[nama_model]
    p_sakit = float(m.predict_proba(baris)[0, 1])
    sakit = p_sakit >= ambang
    a, b = st.columns([1, 1.4])
    with a:
        if sakit:
            kotak(f"<h2 style='margin:0;color:{WARNA_SAKIT}'>SAKIT (1)</h2>Probabilitas sakit {fmt(p_sakit * 100, 1)}%", "sebelum", "HASIL")
        else:
            kotak(f"<h2 style='margin:0;color:{WARNA_SEHAT}'>TIDAK SAKIT (0)</h2>Probabilitas sakit {fmt(p_sakit * 100, 1)}%", "sesudah", "HASIL")
    with b:
        st.progress(p_sakit, text=f"Probabilitas sakit {fmt(p_sakit * 100, 1)}% (ambang {fmt(ambang * 100, 0)}%)")
        st.caption(f"Model: {nama_model}")
    banding = pd.DataFrame({"Input": baris.loc[0, NUM], "Median tidak sakit": X.loc[y == 0, NUM].median(),
                            "Median sakit": X.loc[y == 1, NUM].median()})
    banding.index = [NAMA_FITUR[f] for f in NUM]
    st.markdown("**Perbandingan 5 fitur numerik dengan median tiap kelas**")
    st.dataframe(banding.style.format("{:.2f}"), width="stretch")
    st.info("Hasil ini murni prediksi model akademik dan bukan diagnosis klinis. Konsultasikan dengan tenaga medis.", icon=":material/info:")
