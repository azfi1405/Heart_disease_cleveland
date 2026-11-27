import streamlit as st

from utils import LABELS, fmt, hasil_cv, jalankan_optimasi, kotak, ringkas_kualitas_data, siapkan_xy

st.title("Kesimpulan & Saran")

o = jalankan_optimasi()
s, t = o["hasil"]["Sebelum"], o["hasil"]["Sesudah"]
cv = hasil_cv()
q = ringkas_kualitas_data()
X, y = siapkan_xy()
cp = y.groupby(X["cp"]).mean() * 100
exang = y.groupby(X["exang"]).mean() * 100
sex = y.groupby(X["sex"]).mean() * 100
bp = o["params"]

st.header("Kesimpulan")
c1, c2 = st.columns(2)
with c1:
    kotak(f"<b>1. Optimasi K-NN</b><br>Grid Search (k={bp['model__n_neighbors']}, {bp['model__metric']}, {bp['model__weights']}) mengubah akurasi uji dari "
          f"{fmt(s['Accuracy'] * 100, 2)}% ke {fmt(t['Accuracy'] * 100, 2)}% dan recall sakit dari {fmt(s['Recall (Sakit)'] * 100, 2)}% ke {fmt(t['Recall (Sakit)'] * 100, 2)}%. "
          "Pada data uji sekecil ini, selisih tersebut setara beberapa prediksi saja.", "sesudah")
    kotak(f"<b>3. Fitur klinis yang membedakan</b><br>Nyeri dada <i>asymptomatic</i> {cp[3]:.0f}% sakit, angina saat olahraga {exang[1]:.0f}% (vs {exang[0]:.0f}% bila tidak), "
          f"laki-laki {sex[1]:.0f}% vs perempuan {sex[0]:.0f}%.".replace(".", ","), "sesudah")
with c2:
    kotak("<b>2. 10 masalah EDA diperiksa</b><br>Beberapa masalah tidak muncul pada data asli (missing, multikolinearitas, ketidakseimbangan kelas) "
          "dan didemonstrasikan lewat simulasi; yang muncul nyata adalah kemiringan chol dan oldpeak.", "sesudah")
    kotak(f"<b>4. Metrik menentukan model</b><br>Pada validasi silang, {cv.iloc[0]['Model']} teratas (F1 {fmt(cv.iloc[0]['F1'], 3)}). "
          "Selisih antar model teratas kecil, jadi recall kelas sakit dan confusion matrix dibaca bersama accuracy.", "sesudah")
kotak(f"<b>Data bersih dan siap dimodelkan</b><br>{q['baris']} baris, {q['missing']} missing, {q['duplikat']} duplikat, {q['anomali']} anomali fisik. "
      "Cleaning cukup mengodekan fitur kategorik dan scaling di dalam pipeline.", "info")

st.header("Keterbatasan dan saran lanjutan")
a, b = st.columns(2)
with a:
    st.subheader("Keterbatasan")
    st.markdown(
        "- Data hanya 303 pasien dan data uji 61 sampel; satu kasus mengubah recall sekitar 3-4 poin.\n"
        "- Evaluasi memakai satu kali split, sehingga hasil bisa berubah pada pembagian lain.\n"
        "- Selisih antar model teratas bisa lebih kecil dari simpangan antar-fold.\n"
        "- Data berasal dari satu rumah sakit (Cleveland) sehingga belum tentu berlaku untuk populasi lain.\n"
        "- Hasil bersifat akademik dan bukan alat diagnosis klinis.")
with b:
    st.subheader("Saran")
    st.markdown(
        "- Gunakan repeated atau nested cross-validation untuk estimasi yang lebih stabil.\n"
        "- Turunkan ambang probabilitas (di bawah 0,5) untuk menaikkan recall sakit bila false negative paling dihindari.\n"
        "- Optimasi hyperparameter semua model, bukan hanya K-NN.\n"
        "- Validasi pada dataset jantung lain sebelum klaim performa yang lebih luas.")
st.warning("Website ini untuk keperluan pembelajaran dan bukan pengganti diagnosis tenaga medis.", icon=":material/warning:")
