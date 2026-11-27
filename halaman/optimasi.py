import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import WARNA_AKSEN, WARNA_NETRAL, fmt, jalankan_optimasi, kotak, tata_letak_plotly

st.title("Teknik Optimasi")
st.caption("Hyperparameter Optimization (Grid Search 5-fold) pada K-NN")

t1, t2, t3 = st.tabs(["Latar belakang", "Skema & Grid Search", "Hasil sebelum vs sesudah"])

with t1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Mengapa perlu optimasi?")
        st.markdown(
            "- K-NN sangat dipengaruhi **jumlah tetangga (k)**, pembobotan, dan jenis jarak; nilai bawaan belum tentu optimal.\n"
            "- k kecil membuat model peka noise (overfitting), k besar membuat batas keputusan terlalu halus.\n"
            "- Sampel kecil (303 pasien) membuat hasil mudah bergeser, sehingga pemilihan lewat **cross-validation** lebih aman.\n"
            "- Pada kasus penyakit jantung, pasien sakit yang terlewat (false negative) paling berbahaya, sehingga **recall** perlu dipantau.")
    with c2:
        st.subheader("Teknik yang dipilih")
        kotak("<b>Hyperparameter Optimization</b><br><b>Grid Search 5-fold</b> mencari kombinasi terbaik "
              "<code>n_neighbors</code>, <code>weights</code>, dan <code>metric</code>.", "info")
        kotak("<b>Pipeline tanpa kebocoran</b><br>Imputer, scaler, dan encoder ikut dilatih ulang di setiap fold.", "info")

skor = st.radio("Metrik pemilihan model terbaik", ["accuracy", "recall", "f1"], horizontal=True,
                format_func={"accuracy": "Accuracy", "recall": "Recall (sakit)", "f1": "F1 (sakit)"}.get,
                help="Recall memprioritaskan menemukan pasien sakit. Halaman lain memakai Accuracy.")
o = jalankan_optimasi(skor)

with t2:
    st.subheader("Pipeline")
    a, b, c = st.columns(3)
    a.markdown("**Preprocessing**"); a.caption("Imputer, StandardScaler (numerik), One-Hot (kategorik)")
    b.markdown("**Grid Search**"); b.caption("5-fold stratified pada data latih")
    c.markdown("**K-NN**"); c.caption("Klasifikasi tidak sakit vs sakit")
    st.subheader("Ruang pencarian Grid Search")
    st.dataframe(pd.DataFrame({
        "Parameter": ["model__n_neighbors", "model__weights", "model__metric"],
        "Nilai": ["3, 5, 7, ..., 21", "uniform | distance", "euclidean | manhattan"],
        "Jumlah": ["10 nilai", "2 nilai", "2 nilai"]}), width="stretch", hide_index=True)
    kotak("<b>40 kombinasi x 5-fold CV = 200 pelatihan.</b> Split 80/20 stratified (242 latih, 61 uji), "
          f"metrik seleksi {skor}, dan data uji hanya dipakai sekali di akhir.", "info")

    tb = o["tabel"].copy()
    tb["k"] = tb["param_model__n_neighbors"].astype(int)
    tb["Jarak / bobot"] = tb["param_model__metric"].astype(str) + " / " + tb["param_model__weights"].astype(str)
    st.subheader(f"Peta panas skor CV ({skor})")
    sub = tb.pivot(index="Jarak / bobot", columns="k", values="mean_test_score")
    fig = px.imshow(sub, text_auto=".3f", color_continuous_scale="Tealgrn", aspect="auto",
                    labels=dict(x="k (jumlah tetangga)", y="Jarak / bobot", color="Skor CV"))
    st.plotly_chart(tata_letak_plotly(fig, 330), width="stretch")
    with st.expander("10 kombinasi terbaik"):
        top = tb.sort_values("mean_test_score", ascending=False).head(10)[["k", "param_model__metric", "param_model__weights", "mean_test_score", "std_test_score"]]
        top.columns = ["k", "Jarak", "Bobot", "Skor CV", "Std"]
        st.dataframe(top.style.format({"Skor CV": "{:.4f}", "Std": "{:.4f}"}), width="stretch", hide_index=True)

with t3:
    s, t = o["hasil"]["Sebelum"], o["hasil"]["Sesudah"]
    bp = o["params"]
    a, b = st.columns(2)
    a.metric("Parameter terbaik", f"k = {bp['model__n_neighbors']}, {bp['model__metric']}, {bp['model__weights']}")
    b.metric(f"CV {skor} terbaik", fmt(o["cv_terbaik"], 3), help="5-fold, data latih")
    kunci = ["Accuracy", "Precision (Sakit)", "Recall (Sakit)", "F1 (Sakit)", "ROC-AUC"]
    fig = go.Figure()
    fig.add_bar(x=kunci, y=[s[k] for k in kunci], name="Sebelum (k=5, uniform, Euclidean)", marker_color="#adb5bd", text=[fmt(s[k]) for k in kunci])
    fig.add_bar(x=kunci, y=[t[k] for k in kunci], name=f"Sesudah (k={bp['model__n_neighbors']}, {bp['model__metric']}, {bp['model__weights']})",
                marker_color=WARNA_AKSEN, text=[fmt(t[k]) for k in kunci])
    fig.update_layout(barmode="group", yaxis=dict(range=[0.6, 1.02], title="Skor"), title="K-NN sebelum vs sesudah optimasi")
    st.plotly_chart(tata_letak_plotly(fig, 400), width="stretch")
    st.caption("Sumbu nilai dimulai dari 0,60.")
    st.metric("False negative", f"{s['FN']}  ->  {t['FN']}  dari {t['FN'] + t['TP']} pasien sakit", delta=f"{t['FN'] - s['FN']}", delta_color="inverse")
    d = (t["Recall (Sakit)"] - s["Recall (Sakit)"]) * 100
    arah = "naik" if d > 0 else ("turun" if d < 0 else "tidak berubah")
    kotak(f"Recall kelas sakit {arah} dari <b>{fmt(s['Recall (Sakit)'] * 100, 2)}%</b> ke <b>{fmt(t['Recall (Sakit)'] * 100, 2)}%</b>. "
          "Catatan: data uji hanya 61 sampel, satu prediksi mengubah recall sekitar 3-4 poin. "
          "Hasil terbaik di validasi silang belum tentu terbaik di data uji.", "sesudah" if d >= 0 else "sebelum", "CATATAN")
