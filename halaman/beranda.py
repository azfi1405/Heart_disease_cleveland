import streamlit as st

from utils import ANGGOTA, fmt, hero, jalankan_optimasi, kotak, ringkas_kualitas_data

hero("Prediksi Penyakit Jantung (Cleveland)",
     "Optimasi, EDA, PCA, dan Modelling pada dataset Heart Disease Cleveland: tidak sakit vs sakit jantung")

st.caption("Disusun oleh: " + ", ".join(f"**{n}** ({nim})" if nim else f"**{n}**" for n, nim in ANGGOTA))

q = ringkas_kualitas_data()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Sampel pasien", q["baris"])
k2.metric("Fitur klinis", 13)
k3.metric("Missing value", q["missing"])
k4.metric("Rasio tidak sakit : sakit", f"{fmt(q['rasio'], 2)} : 1")

st.subheader("Tentang proyek")
st.write(
    "Website ini merangkum pengerjaan Machine Learning pada dataset Heart Disease Cleveland: dari pengenalan data, "
    "pemeriksaan kualitas data, 10 masalah kritis EDA, reduksi dimensi dengan PCA, teknik optimasi (Grid Search pada K-NN), "
    "perbandingan empat algoritma (K-NN, Random Forest, Logistic Regression, Decision Tree), hingga evaluasi dengan "
    "metrik yang sesuai. Semua angka pada halaman dihitung langsung dari `Heart_disease_cleveland_new.csv`."
)
kotak("Dalam skrining penyakit jantung, <b>kasus sakit yang terlewat (false negative)</b> jauh lebih berbahaya "
      "daripada pasien sehat yang terprediksi sakit. Karena itu <b>recall kelas sakit</b> menjadi metrik prioritas, "
      "bukan accuracy saja.", "info", "MASALAH UTAMA")

st.subheader("Alur website")
alur = [
    ("1. Dataset", "Profil data, arti kolom, dan data mentah"),
    ("2. EDA", "Kualitas data dan 10 masalah kritis beserta mitigasinya"),
    ("3. Preprocessing", "Cleaning, split 80/20 stratified, pipeline tanpa kebocoran"),
    ("4. PCA", "Reduksi fitur hasil encoding menjadi komponen utama"),
    ("5. Optimasi", "Grid Search 5-fold pada K-NN"),
    ("6. Modelling", "Empat algoritma, metrik, confusion matrix, dan kurva ROC"),
    ("7. Prediksi", "Coba model untuk satu pasien atau banyak pasien dari CSV"),
    ("8. Kesimpulan", "Temuan, keterbatasan, dan saran lanjutan"),
]
cols = st.columns(4)
for i, (j, d) in enumerate(alur):
    with cols[i % 4]:
        with st.container(border=True):
            st.markdown(f"**{j}**")
            st.caption(d)

st.subheader("Hasil utama")
o = jalankan_optimasi()
s, t = o["hasil"]["Sebelum"], o["hasil"]["Sesudah"]
a, b, c = st.columns(3)
a.metric("Accuracy K-NN setelah optimasi", fmt(t["Accuracy"]), f"{(t['Accuracy'] - s['Accuracy']) * 100:+.2f} poin")
b.metric("Recall sakit", fmt(t["Recall (Sakit)"]), f"{(t['Recall (Sakit)'] - s['Recall (Sakit)']) * 100:+.2f} poin")
c.metric("False negative (data uji)", t["FN"], f"{t['FN'] - s['FN']} kasus", delta_color="inverse")
st.caption("Pembanding: K-NN bawaan (k = 5, uniform, Euclidean) sebelum optimasi. Data uji hanya 61 sampel, "
           "sehingga selisih ini setara beberapa prediksi saja.")

st.warning("Proyek ini bersifat akademik dan bukan alat diagnosis klinis.", icon=":material/warning:")
