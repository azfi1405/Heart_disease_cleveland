import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils import (CAT, FEATURES, LABELS, NAMA_FITUR, NUM, PETA_WARNA, RANDOM_STATE, WARNA_NETRAL, WARNA_SAKIT,
                   WARNA_SEHAT, buat_pipa, buat_pra, fmt, kotak, latih_model_dasar, nama_status,
                   ringkas_kualitas_data, siapkan_xy, tata_letak_plotly, vif_dari_korelasi)

st.title("Eksplorasi Data (EDA)")
X, y = siapkan_xy()
q = ringkas_kualitas_data()

# ------------------------------------------------------------------ kualitas data
st.header("Pemeriksaan kualitas data mentah")
st.markdown("**Pemeriksaan bersih**")
a, b, c, d = st.columns(4)
a.metric("Data kosong (missing)", q["missing"])
b.metric("Baris duplikat", q["duplikat"])
c.metric("Anomali fisik", q["anomali"], help="Nilai <= 0 pada usia, tekanan darah, kolesterol, detak jantung")
d.metric("Nilai nol oldpeak", q["nol_oldpeak"], help="oldpeak = 0 valid: tidak ada depresi segmen ST")
st.markdown("**Temuan yang perlu diperhatikan**")
a, b, c = st.columns(3)
a.metric("Baris mengandung outlier (IQR)", q["outlier_baris"], help=f"{q['outlier_sel']} sel menurut aturan IQR pada 5 fitur numerik")
b.metric("Fitur numerik sangat miring", f"{q['miring']} dari 5", help="|skewness| > 1")
c.metric("Rasio tidak sakit : sakit", f"{fmt(q['rasio'], 2)} : 1", help="Kelas hampir seimbang")
st.caption("Data bersih: tanpa missing dan duplikat. Outlier dan kemiringan pada chol dan oldpeak adalah nilai klinis yang valid.")

# ------------------------------------------------------------------ jelajah interaktif
st.header("Jelajah fitur")
tA, tB, tC = st.tabs(["Fitur numerik", "Fitur kategorik", "Korelasi antar fitur"])
with tA:
    fitur = st.selectbox("Pilih fitur numerik", NUM, index=3, format_func=NAMA_FITUR.get)
    dd = X[[fitur]].copy()
    dd["Status"] = nama_status(y)
    c1, c2 = st.columns(2)
    f1 = px.histogram(dd, x=fitur, color="Status", barmode="overlay", opacity=0.65, nbins=30, color_discrete_map=PETA_WARNA)
    c1.plotly_chart(tata_letak_plotly(f1, 340), width="stretch")
    f2 = px.box(dd, x="Status", y=fitur, color="Status", color_discrete_map=PETA_WARNA)
    c2.plotly_chart(tata_letak_plotly(f2, 340), width="stretch")
    st.caption(f"Skewness {fitur}: {fmt(X[fitur].skew(), 3)}")
with tB:
    fk = st.selectbox("Pilih fitur kategorik", CAT, index=1, format_func=NAMA_FITUR.get)
    r = pd.DataFrame({"kode": X[fk], "y": y}).groupby("kode")["y"].agg(["mean", "size"]).reset_index()
    r["Kategori"] = r["kode"].map(LABELS[fk])
    fig = px.bar(r, x="Kategori", y=r["mean"] * 100, text=r.apply(lambda v: f"{v['mean'] * 100:.0f}% (n={int(v['size'])})", axis=1),
                 labels={"y": "Persentase sakit (%)"}, title=f"Persentase sakit menurut {NAMA_FITUR[fk].lower()}")
    fig.update_traces(marker_color=WARNA_SAKIT, textposition="outside")
    fig.update_yaxes(range=[0, 110])
    st.plotly_chart(tata_letak_plotly(fig, 360), width="stretch")
    st.caption("Perhatikan jumlah sampel (n) tiap kategori: kategori kecil menghasilkan persentase yang kurang stabil.")
with tC:
    cm = pd.concat([X, y.rename("target")], axis=1).corr()
    fig = px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    st.plotly_chart(tata_letak_plotly(fig, 560), width="stretch")
    top = cm["target"].drop("target").abs().sort_values(ascending=False).head(3).index.tolist()
    st.caption("Korelasi terkuat terhadap target: " + ", ".join(top) + ". Kode kategorik dihitung sebagai angka sehingga korelasi ini hanya kasar.")

# ------------------------------------------------------------------ 10 masalah
st.header("10 masalah kritis EDA")
st.write("Setiap masalah didiagnosis, dimitigasi, lalu dibandingkan **sebelum vs sesudah**. Angka dihitung langsung dari data. "
         "Bila masalah tidak muncul pada data asli, hal itu dinyatakan apa adanya dan mekanismenya didemonstrasikan lewat **simulasi** yang diberi label.")


def sebelum_sesudah(sebelum, sesudah):
    c1, c2 = st.columns(2)
    with c1:
        kotak(sebelum, "sebelum", "SEBELUM")
    with c2:
        kotak(sesudah, "sesudah", "SESUDAH")


def status(teks):
    st.caption(f"**Status pada dataset:** {teks}")


@st.cache_data
def hitung_masalah():
    r = {}
    # 1 kebocoran data: scaler/encoder di-fit pada seluruh data vs Pipeline
    pra_all = buat_pra().fit(X)
    bocor, bersih = [], []
    for s in range(30):
        a, b, c, d = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
        bocor.append(LogisticRegression(max_iter=1000).fit(pra_all.transform(a), c).score(pra_all.transform(b), d))
        bersih.append(buat_pipa(LogisticRegression(max_iter=1000)).fit(a, c).score(b, d))
    bocor, bersih = np.array(bocor), np.array(bersih)
    r.update(bocor=bocor.mean(), bersih=bersih.mean(), n_split=30,
             n_tinggi=int((bocor > bersih + 1e-12).sum()), n_sama=int((np.abs(bocor - bersih) < 1e-12).sum()))
    # 2 skewness
    r["skew"] = pd.DataFrame({
        "Mentah": X[NUM].skew(),
        "StandardScaler": pd.DataFrame(StandardScaler().fit_transform(X[NUM]), columns=NUM).skew(),
        "log1p": np.log1p(X[NUM]).skew(),
        "Yeo-Johnson": pd.DataFrame(PowerTransformer("yeo-johnson").fit_transform(X[NUM]), columns=NUM).skew(),
    }).loc[["chol", "oldpeak", "trestbps"]]
    # 3 listwise deletion (simulasi 30 baris chol hilang, lebih sering pada pasien sakit)
    rng = np.random.default_rng(RANDOM_STATE)
    w = np.where(y == 1, 3.0, 1.0)
    idx = rng.choice(len(X), 30, replace=False, p=w / w.sum())
    Xm = X.copy()
    Xm.iloc[idx, Xm.columns.get_loc("chol")] = np.nan
    ok = Xm.notna().all(axis=1)
    r.update(n_drop=int(ok.sum()), geser=y[ok].mean() - y.mean(), n_imp=len(Xm))
    # 4 multikolinearitas (numerik)
    r["vif"] = vif_dari_korelasi(X[NUM])
    # 5 paradoks akurasi
    nol = np.zeros(len(y), dtype=int)
    from sklearn.metrics import f1_score
    r["dummy_acc"], r["dummy_f1"] = max(y.mean(), 1 - y.mean()), f1_score(y, nol, average="macro", zero_division=0)
    tabel = latih_model_dasar()[1].set_index("Model")
    r["lr_f1"], r["lr_auc"] = tabel.loc["Logistic Regression", "F1 makro"], tabel.loc["Logistic Regression", "ROC-AUC"]
    # 6 korelasi
    f6 = ["chol", "oldpeak", "thalach"]
    r["f6"] = f6
    r["pearson"] = [stats.pearsonr(X[c], y)[0] for c in f6]
    r["spearman"] = [stats.spearmanr(X[c], y)[0] for c in f6]
    r["mi"] = mutual_info_classif(X[f6], y, random_state=RANDOM_STATE)
    # 7 fitur ID (simulasi: nomor pasien acak)
    ids = pd.Series(rng.permutation(len(X)), index=X.index, name="id")
    kol = ["thalach", "oldpeak"]
    ada = pd.concat([ids, X[kol]], axis=1)
    r["imp_id"] = dict(zip(ada.columns, DecisionTreeClassifier(random_state=RANDOM_STATE).fit(ada, y).feature_importances_))
    r["imp_noid"] = dict(zip(kol, DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X[kol], y).feature_importances_))
    # 8 masking effect (simulasi: dua nilai ekstrem ditambahkan ke chol)
    def hitung(s):
        z = ((s - s.mean()) / s.std()).abs()
        med = s.median(); mad = (s - med).abs().median()
        return int((z > 3).sum()), int((0.6745 * (s - med) / mad).abs().gt(3.5).sum())
    r["asli_z"], r["asli_mz"] = hitung(X["chol"])
    r["sim_z"], r["sim_mz"] = hitung(pd.concat([X["chol"], pd.Series([1500.0, 2000.0])], ignore_index=True))
    # 9 multimodalitas / subpopulasi
    th = X["thalach"]
    r.update(mean_all=th.mean(), mean_0=th[y == 0].mean(), mean_1=th[y == 1].mean(),
             p_uji=stats.ttest_ind(th[y == 0], th[y == 1], equal_var=False).pvalue)
    # 10 outlier valid (oldpeak)
    op = X["oldpeak"]
    q1, q3 = op.quantile([0.25, 0.75])
    batas = q3 + 1.5 * (q3 - q1)
    out = op > batas
    n_out, k_sakit = int(out.sum()), int(y[out].sum())
    r.update(n_out=n_out, out_sakit=k_sakit / n_out if n_out else np.nan, batas=batas,
             p_out=stats.binomtest(k_sakit, n_out, y.mean()).pvalue if n_out else np.nan,
             skew_op=op.skew(), skew_op_yj=pd.Series(PowerTransformer("yeo-johnson").fit_transform(X[["oldpeak"]]).ravel()).skew())
    return r


R = hitung_masalah()
sakit_persen = f"{y.mean() * 100:.1f}%".replace(".", ",")

g1, g2, g3 = st.tabs(["Masalah 1-4: Kualitas data & preprocessing",
                      "Masalah 5-7: Metrik, korelasi, identitas",
                      "Masalah 8-10: Outlier & subpopulasi"])

with g1:
    st.subheader("1. Kebocoran data (data leakage)")
    sebelum_sesudah(
        f"Scaler dan encoder di-fit pada <b>seluruh data</b> sebelum split.<br>Akurasi uji rata-rata {R['n_split']} split: <b>{fmt(R['bocor'])}</b>.",
        f"Semua langkah dalam <b>Pipeline</b>, di-fit hanya pada data latih.<br>Akurasi uji rata-rata: <b>{fmt(R['bersih'])}</b>.")
    status(f"kebocoran prosedural ada pada skenario sebelum, tetapi dampaknya tidak terukur (hasil identik pada {R['n_sama']} dari {R['n_split']} split). "
           "Pipeline tetap dipakai sebagai praktik baku.")

    st.subheader("2. Skewness pada chol dan oldpeak")
    sk = R["skew"]
    sebelum_sesudah(
        f"StandardScaler tidak mengubah bentuk sebaran.<br>Skewness chol: mentah <b>{fmt(sk.loc['chol', 'Mentah'], 3)}</b>, setelah StandardScaler <b>{fmt(sk.loc['chol', 'StandardScaler'], 3)}</b>.",
        f"<b>log1p</b> / <b>Yeo-Johnson</b> memampatkan ekor kanan.<br>Skewness chol turun ke <b>{fmt(sk.loc['chol', 'log1p'], 3)}</b> / <b>{fmt(sk.loc['chol', 'Yeo-Johnson'], 3)}</b>; oldpeak {fmt(sk.loc['oldpeak', 'Mentah'], 2)} menjadi {fmt(sk.loc['oldpeak', 'Yeo-Johnson'], 2)}.")
    fig = go.Figure()
    fig.add_histogram(x=X["chol"], name="Asli", marker_color=WARNA_SAKIT, opacity=0.7, nbinsx=30)
    fig.add_histogram(x=np.log1p(X["chol"]), name="log1p", marker_color=WARNA_SEHAT, opacity=0.7, nbinsx=30, xaxis="x2")
    fig.update_layout(xaxis=dict(title="chol (asli)", domain=[0, 0.48]), xaxis2=dict(title="log1p(chol)", domain=[0.52, 1]), bargap=0.05)
    st.plotly_chart(tata_letak_plotly(fig, 300), width="stretch")
    status("muncul pada chol dan oldpeak (|skewness| > 1).")

    st.subheader("3. Listwise deletion (simulasi)")
    geser = f"{R['geser']:+.3f}".replace(".", ",")
    sebelum_sesudah(
        f"<code>dropna()</code> pada 30 nilai chol yang hilang dan lebih sering terjadi pada pasien sakit (simulasi). Data tersisa <b>{R['n_drop']}</b> baris, "
        f"proporsi sakit bergeser <b>{geser}</b> (distorsi).",
        f"<b>Imputasi median di dalam pipeline</b>: <b>{R['n_imp']}</b> baris (100%) terjaga.")
    status("tidak muncul pada data asli (0 sel kosong); didemonstrasikan lewat simulasi.")

    st.subheader("4. Multikolinearitas antar fitur numerik")
    v = R["vif"]
    sebelum_sesudah(
        "VIF fitur numerik: " + "; ".join(f"{k} <b>{fmt(val, 2)}</b>" for k, val in v.items()) + ".",
        f"VIF terbesar <b>{fmt(v.max(), 2)}</b>, di bawah batas 5 sehingga tidak ada fitur yang perlu dibuang.")
    fv = px.bar(v.reset_index().rename(columns={"index": "Fitur", 0: "VIF"}), x="Fitur", y="VIF", color_discrete_sequence=[WARNA_SAKIT], title="VIF fitur numerik")
    fv.add_hline(y=5, line_dash="dash", annotation_text="batas VIF = 5")
    st.plotly_chart(tata_letak_plotly(fv, 300), width="stretch")
    status("tidak muncul pada fitur numerik (VIF rendah).")

with g2:
    st.subheader("5. Paradoks akurasi")
    sebelum_sesudah(
        f"Akurasi bisa menyesatkan pada kelas tidak seimbang. Dummy yang selalu menebak 'tidak sakit': akurasi <b>{fmt(R['dummy_acc'] * 100, 1)}%</b>, F1 makro <b>{fmt(R['dummy_f1'], 3)}</b>.",
        f"Logistic Regression (data uji): F1 makro <b>{fmt(R['lr_f1'], 3)}</b> dan ROC-AUC <b>{fmt(R['lr_auc'], 3)}</b>. Recall kelas sakit tetap dilaporkan.")
    status(f"tidak muncul pada data asli (rasio {fmt(q['rasio'], 2)} : 1, kelas hampir seimbang); tetap dilaporkan recall dan F1.")

    st.subheader("6. Bias korelasi Pearson")
    st.write("Pearson hanya mengukur hubungan **linear**. Pembandingnya Spearman (monotonik) dan Mutual Information (non-linear).")
    tab_k = pd.DataFrame({"Fitur": R["f6"], "Pearson": R["pearson"], "Spearman": R["spearman"], "Mutual Info": R["mi"]}).set_index("Fitur")
    st.dataframe(tab_k.style.format("{:.3f}"), width="stretch")
    kotak("Bandingkan ketiga ukuran: fitur yang tampak lemah pada Pearson (mis. chol) belum tentu tidak informatif. "
          "Pilih metrik korelasi sesuai bentuk hubungan.", "sesudah", "TEMUAN")
    status("sebagian: chol berkorelasi lemah dengan target menurut ketiga ukuran, sedangkan oldpeak dan thalach lebih kuat.")

    st.subheader("7. Fitur ID berkardinalitas tinggi (simulasi)")
    sebelum_sesudah(
        f"Nomor pasien acak ditambahkan sebagai fitur (simulasi). Pohon keputusan memberi bobot <b>{fmt(R['imp_id']['id'], 2)}</b> pada nomor ini.",
        f"ID dibuang: bobot kembali ke thalach <b>{fmt(R['imp_noid']['thalach'], 2)}</b> dan oldpeak <b>{fmt(R['imp_noid']['oldpeak'], 2)}</b>.")
    status("tidak ada kolom identitas pada dataset; didemonstrasikan lewat simulasi.")
    st.info("Pelajaran: pilih metrik dan fitur dengan diagnosis yang tepat, jangan hanya mengandalkan akurasi atau korelasi linear.")

with g3:
    st.subheader("8. Masking effect outlier (simulasi)")
    sebelum_sesudah(
        f"Dua nilai ekstrem (1500 dan 2000) ditambahkan ke chol. Mean dan SD terinflasi, Z-Score klasik hanya mendeteksi <b>{R['sim_z']}</b> data.",
        f"Modified Z-Score (median dan MAD) tidak ter-masking: mendeteksi <b>{R['sim_mz']}</b> data.")
    status(f"pada data asli keduanya hampir sama (Z-Score klasik {R['asli_z']}, Modified Z {R['asli_mz']} data).")

    st.subheader("9. Multimodalitas fitur")
    sebelum_sesudah(
        f"Mean global thalach: <b>{fmt(R['mean_all'], 2)}</b> bpm. Mean global dapat menyembunyikan subpopulasi.",
        f"Tidak sakit <b>{fmt(R['mean_0'], 2)}</b> vs sakit <b>{fmt(R['mean_1'], 2)}</b> bpm (uji-t Welch p = {fmt(R['p_uji'], 6)}).")
    th = pd.DataFrame({"thalach": X["thalach"], "Status": nama_status(y)})
    fh = px.histogram(th, x="thalach", color="Status", barmode="overlay", opacity=0.65, nbins=30, color_discrete_map=PETA_WARNA)
    fh.add_vline(x=R["mean_all"], line_dash="dash", line_color=WARNA_NETRAL, annotation_text="mean global")
    st.plotly_chart(tata_letak_plotly(fh, 320), width="stretch")
    status("dua kelompok berbeda nyata, tetapi distribusi global tidak jelas bimodal; pemisahan per kelas tetap informatif.")

    st.subheader("10. Menghapus outlier yang valid")
    p_txt = "p &lt; 0,001" if R["p_out"] < 0.001 else f"p = {fmt(R['p_out'], 3)}"
    sebelum_sesudah(
        f"Outlier IQR pada oldpeak (batas atas {fmt(R['batas'], 2)}): <b>{R['out_sakit'] * 100:.0f}%</b> dari {R['n_out']} data di atas pagar adalah sakit (populasi: {sakit_persen}; {p_txt}).",
        f"Data <b>dipertahankan</b> ({len(X)} baris); skala dikompresi dengan Yeo-Johnson. Skewness oldpeak {fmt(R['skew_op'], 2)} menjadi {fmt(R['skew_op_yj'], 2)}.")
    ow = pd.DataFrame({"oldpeak": X["oldpeak"], "Status": nama_status(y)})
    fb = px.box(ow, x="Status", y="oldpeak", color="Status", points="outliers", color_discrete_map=PETA_WARNA)
    st.plotly_chart(tata_letak_plotly(fb, 320), width="stretch")
    status("ada kecenderungan outlier banyak berasal dari kelas sakit; dengan sampel kecil, baca sebagai indikasi, bukan bukti kuat.")
