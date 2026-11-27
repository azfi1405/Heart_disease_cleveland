import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (CAT, FEATURES, LABELS, NUM, PETA_WARNA, TARGET, fmt, hitung_metrik, model_prediksi, muat_data,
                   tata_letak_plotly)

st.title("Prediksi Massal (CSV)")
st.caption("Unggah berkas CSV berisi banyak pasien, model memprediksi semuanya sekaligus")

modelmodel = model_prediksi()

with st.expander("Format berkas yang diterima", expanded=True):
    st.markdown(
        "- Wajib memuat **13 kolom fitur**: " + ", ".join(f"`{f}`" for f in FEATURES) + ".\n"
        "- Kolom `target` (0/1) **opsional**. Jika ada, metrik evaluasi ikut dihitung.\n"
        "- Pemisah koma atau titik koma, nilai desimal memakai titik.\n"
        "- Kode kategorik di luar yang dikenal (mis. `cp = 7`) diperlakukan sebagai kosong lalu diisi modus.")
    contoh = muat_data().sample(10, random_state=1)
    st.download_button("Unduh contoh CSV (10 baris)", contoh.to_csv(index=False).encode("utf-8"), "contoh_pasien.csv", "text/csv")

c1, c2 = st.columns([1.2, 1])
nama_model = c1.selectbox("Model", list(modelmodel.keys()))
ambang = c2.slider("Ambang probabilitas sakit", 0.05, 0.95, 0.50, 0.05)
pakai_contoh = st.toggle("Pakai 30 pasien contoh dari dataset")
berkas = None if pakai_contoh else st.file_uploader("Unggah CSV", type=["csv"])


def normalisasi(kolom):
    return [str(c).strip().lower().replace(" ", "_").replace("\ufeff", "") for c in kolom]


df = None
if pakai_contoh:
    df = muat_data().sample(30, random_state=1).reset_index(drop=True)
elif berkas is not None:
    try:
        df = pd.read_csv(berkas, sep=None, engine="python", encoding="utf-8-sig")
    except Exception as e:
        st.error(f"Berkas tidak dapat dibaca: {e}")
        st.stop()
    df.columns = normalisasi(df.columns)

if df is None:
    st.info("Unggah berkas CSV untuk memulai, atau unduh contoh format di atas.")
    st.stop()

hilang = [f for f in FEATURES if f not in df.columns]
if hilang:
    st.error(f"Kolom fitur tidak lengkap. Kolom yang hilang ({len(hilang)}): {', '.join(hilang)}")
    st.stop()

Xin = df[FEATURES].apply(pd.to_numeric, errors="coerce")
for f in CAT:                                   # kode di luar yang dikenal dianggap kosong
    Xin.loc[~Xin[f].isin(LABELS[f].keys()), f] = np.nan
n_nan = int(Xin.isna().any(axis=1).sum())
if n_nan:
    st.warning(f"{n_nan} baris mengandung nilai kosong, bukan angka, atau kode tidak dikenal. "
               "Nilai tersebut diisi median (numerik) atau modus (kategorik) oleh pipeline.")

p = modelmodel[nama_model].predict_proba(Xin)[:, 1]
hasil = df.copy()
hasil["prob_sakit"] = p.round(4)
hasil["prediksi"] = np.where(p >= ambang, "Sakit", "Tidak sakit")

n_s = int((p >= ambang).sum())
a, b, c = st.columns(3)
a.metric("Jumlah pasien", len(hasil))
b.metric("Diprediksi sakit", n_s)
c.metric("Diprediksi tidak sakit", len(hasil) - n_s)

fig = px.histogram(hasil, x="prob_sakit", color="prediksi", nbins=30, barmode="overlay", opacity=0.75, color_discrete_map=PETA_WARNA)
fig.add_vline(x=ambang, line_dash="dash")
st.plotly_chart(tata_letak_plotly(fig, 300), width="stretch")
st.dataframe(hasil, width="stretch", hide_index=True)
st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"), "hasil_prediksi.csv", "text/csv")

if TARGET in hasil.columns:
    d = pd.to_numeric(hasil[TARGET], errors="coerce")
    if d.isna().any() or not d.isin([0, 1]).all():
        st.warning("Kolom target berisi nilai selain 0/1, evaluasi dilewati.")
    else:
        st.subheader("Evaluasi terhadap kolom target")
        met = hitung_metrik(d.astype(int), (p >= ambang).astype(int), p if d.nunique() > 1 else None)
        a, b, c, e = st.columns(4)
        a.metric("Accuracy", fmt(met["Accuracy"]))
        b.metric("Precision (Sakit)", fmt(met["Precision (Sakit)"]))
        c.metric("Recall (Sakit)", fmt(met["Recall (Sakit)"]))
        e.metric("False negative", met["FN"])
        cm = np.array([[met["TN"], met["FP"]], [met["FN"], met["TP"]]])
        fc = px.imshow(cm, text_auto=True, x=["Tidak sakit", "Sakit"], y=["Tidak sakit", "Sakit"], color_continuous_scale="Blues",
                       labels=dict(x="Prediksi", y="Aktual"))
        fc.update_layout(coloraxis_showscale=False)
        st.plotly_chart(tata_letak_plotly(fc, 320), width="stretch")
        st.caption("Jika berkas memuat data yang sama dengan data latih (mis. dataset utuh), metrik ini terlalu optimistis "
                   "karena sebagian baris sudah dilihat model saat pelatihan.")
