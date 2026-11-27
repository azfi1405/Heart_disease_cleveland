"""Prediksi Penyakit Jantung (Cleveland) — aplikasi Streamlit multi-halaman."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------- konfigurasi
DATA_PATH = Path(__file__).parent / "Heart_disease_cleveland_new.csv"

# Ganti / tambah anggota kelompok di sini
MEMBERS = [
    ("Azfi Muhajir", "231011400341"),
]

NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUM + CAT
TARGET = "target"

LABELS = {
    "sex": {0: "Perempuan", 1: "Laki-laki"},
    "cp": {0: "Typical angina", 1: "Atypical angina",
           2: "Non-anginal pain", 3: "Asymptomatic"},
    "fbs": {0: "≤ 120 mg/dl", 1: "> 120 mg/dl"},
    "restecg": {0: "Normal", 1: "Kelainan gelombang ST-T",
                2: "Hipertrofi ventrikel kiri"},
    "exang": {0: "Tidak", 1: "Ya"},
    "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "ca": {0: "0 pembuluh", 1: "1 pembuluh", 2: "2 pembuluh", 3: "3 pembuluh"},
    "thal": {1: "Normal", 2: "Cacat tetap", 3: "Cacat reversibel"},
}
STATUS = {0: "Tidak sakit", 1: "Sakit"}
COLORS = {"Tidak sakit": "#1FB5A5", "Sakit": "#EF7171"}
TEAL, RED = "#1FB5A5", "#EF7171"

DICTIONARY = [
    ("age", "Usia (tahun)", "Numerik", "Ya"),
    ("sex", "Jenis kelamin (0 = perempuan, 1 = laki-laki)", "Kategorik", "Ya"),
    ("cp", "Tipe nyeri dada (0–3; 3 = asymptomatic)", "Kategorik", "Ya"),
    ("trestbps", "Tekanan darah saat istirahat (mmHg)", "Numerik", "Ya"),
    ("chol", "Kolesterol serum (mg/dl)", "Numerik", "Ya"),
    ("fbs", "Gula darah puasa > 120 mg/dl (0 = tidak, 1 = ya)", "Kategorik", "Ya"),
    ("restecg", "Hasil EKG istirahat (0–2)", "Kategorik", "Ya"),
    ("thalach", "Detak jantung maksimum (bpm)", "Numerik", "Ya"),
    ("exang", "Angina akibat olahraga (0 = tidak, 1 = ya)", "Kategorik", "Ya"),
    ("oldpeak", "Depresi segmen ST akibat olahraga", "Numerik", "Ya"),
    ("slope", "Kemiringan segmen ST puncak olahraga (0–2)", "Kategorik", "Ya"),
    ("ca", "Jumlah pembuluh darah utama berwarna fluoroskopi (0–3)", "Kategorik", "Ya"),
    ("thal", "Hasil tes thalassemia (1 = normal, 2 = cacat tetap, 3 = reversibel)", "Kategorik", "Ya"),
    ("target", "Target: 0 = tidak sakit, 1 = sakit jantung", "Target", "Target"),
]

PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=50, b=10))


# ------------------------------------------------------------------ data/model
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df["status"] = df[TARGET].map(STATUS)
    return df


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])


def make_models() -> dict:
    def pipe(clf):
        return Pipeline([("prep", make_preprocessor()), ("model", clf)])
    return {
        "Gradient Boosting": pipe(GradientBoostingClassifier(random_state=42)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=200, random_state=42)),
        "K-Nearest Neighbors": pipe(KNeighborsClassifier(n_neighbors=11)),
        "Logistic Regression": pipe(LogisticRegression(max_iter=1000)),
    }


@st.cache_resource(show_spinner="Melatih model…")
def train_all() -> dict:
    """Latih semua model; pemilihan lewat CV pada data latih, laporan pada data uji."""
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    rows, evaluated, details = [], {}, {}
    for name, model in make_models().items():
        cv_acc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy").mean()
        model.fit(X_tr, y_tr)
        pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
        rows.append({
            "Model": name, "CV Accuracy": cv_acc,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred),
            "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred),
            "ROC AUC": roc_auc_score(y_te, proba),
        })
        evaluated[name] = model
        details[name] = {"pred": pred, "proba": proba}
    results = pd.DataFrame(rows).sort_values("CV Accuracy", ascending=False)

    # model untuk prediksi dilatih ulang pada seluruh data
    final = {n: m.fit(X, y) for n, m in make_models().items()}
    return {"results": results, "evaluated": evaluated, "final": final,
            "details": details, "y_test": y_te.to_numpy(),
            "n_train": len(X_tr), "n_test": len(X_te),
            "train_rate": float(y_tr.mean())}


def rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df.groupby(col)[TARGET].agg(["mean", "size"]).reset_index()
    out["mean"] *= 100
    out[col] = out[col].map(LABELS[col]) if col in LABELS else out[col]
    return out


def fig_bar_rate(df, col, title):
    r = rate_by(df, col)
    fig = px.bar(r, x=col, y="mean", text=r.apply(
        lambda x: f"{x['mean']:.0f}% (n={int(x['size'])})", axis=1),
        labels={col: "", "mean": "Persentase sakit (%)"}, title=title)
    fig.update_traces(marker_color=TEAL, textposition="outside")
    fig.update_yaxes(range=[0, 105])
    return fig.update_layout(**PLOT)


# --------------------------------------------------------------------- tampilan
CSS = """
<style>
.hero{background:linear-gradient(120deg,#145A5E 0%,#1B8F8C 100%);border-radius:22px;
padding:2.2rem 2.6rem;margin-bottom:1.2rem}
.hero small{color:#F5B942;letter-spacing:.18em;font-weight:700;font-size:.72rem}
.hero h1{margin:.3rem 0 .6rem;padding:0;font-size:2.4rem}
.hero p{max-width:60rem;margin-bottom:1rem;font-size:1.02rem}
.chip{display:inline-block;border:1px solid rgba(255,255,255,.55);border-radius:999px;
padding:.15rem .9rem;margin-right:.5rem;font-size:.85rem}
.kpi{background:#131E22;border:1px solid #1d3a3c;border-top:3px solid #1FB5A5;
border-radius:16px;padding:1rem 1.3rem}
.kpi span{font-size:.72rem;letter-spacing:.12em;font-weight:700;color:#9fb3b6}
.kpi h2{margin:.3rem 0 0;padding:0;font-size:2.1rem}
.member{background:#131E22;border:1px solid #223;border-radius:14px;padding:.9rem 1.2rem}
.member small{color:#8aa}
</style>
"""


def page_header(title: str, subtitle: str):
    st.title(title)
    st.caption(subtitle)


def note(text: str):
    st.info(text)


# ----------------------------------------------------------------- halaman
def page_home():
    df = load_data()
    sick = df[TARGET].mean() * 100
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        f"""<div class="hero"><small>TUGAS MACHINE LEARNING · KLASIFIKASI</small>
<h1>Prediksi Penyakit Jantung (Cleveland)</h1>
<p>Pasien mana yang terindikasi penyakit jantung? Proyek ini menjawabnya dengan model
klasifikasi pada {len(df)} pasien, berdasarkan {len(FEATURES)} atribut klinis seperti usia,
tipe nyeri dada, detak jantung maksimum, dan hasil tes thalassemia.</p>
<span class="chip">EDA</span><span class="chip">PCA</span>
<span class="chip">Klasifikasi</span><span class="chip">Streamlit</span></div>""",
        unsafe_allow_html=True)

    kpis = [("JUMLAH PASIEN", f"{len(df)}"), ("FITUR MODEL", f"{len(FEATURES)}"),
            ("DATA KOSONG", f"{int(df[FEATURES + [TARGET]].isna().sum().sum())}"),
            ("SEHAT / SAKIT", f"{100 - sick:.0f}% / {sick:.0f}%")]
    for col, (label, value) in zip(st.columns(4), kpis):
        col.markdown(f'<div class="kpi"><span>{label}</span><h2>{value}</h2></div>',
                     unsafe_allow_html=True)

    st.subheader("Anggota Kelompok")
    for col, (name, nim) in zip(st.columns(len(MEMBERS)), MEMBERS):
        col.markdown(f'<div class="member"><b>{name}</b><br><small>NIM {nim}</small></div>',
                     unsafe_allow_html=True)

    st.subheader("Gambaran singkat")
    st.markdown(
        "Aplikasi ini merangkum pengerjaan klasifikasi penyakit jantung, dari mengenal data "
        "sampai memakai model untuk menebak pasien baru. Setiap halaman di sidebar "
        "mewakili satu tahap:\n"
        "1. **Tentang Dataset**: arti tiap kolom dan kualitas data.\n"
        "2. **Eksplorasi Data (EDA)**: pola penyakit menurut jenis kelamin, nyeri dada, usia, dan korelasi.\n"
        "3. **Preprocessing**: pemeriksaan data kosong/duplikat, encoding, scaling, dan pembagian data.\n"
        "4. **Reduksi Dimensi (PCA)**: melihat struktur data dalam 2 dimensi.\n"
        "5. **Modelling & Evaluasi**: membandingkan empat algoritma dan mengukur performanya.\n"
        "6. **Prediksi**: coba satu pasien lewat formulir, atau banyak pasien lewat CSV.\n"
        "7. **Kesimpulan & Saran**.")
    st.caption("Untuk pembelajaran — bukan alat diagnosis medis.")


def page_dataset():
    df = load_data()
    page_header("Tentang Dataset",
                f"Data klinis pasien Heart Disease Cleveland ({len(df)} baris, {df.shape[1] - 1} kolom).")

    st.header("Kamus data")
    st.dataframe(pd.DataFrame(DICTIONARY, columns=["Kolom", "Arti", "Tipe", "Dipakai model"]),
                 hide_index=True, width="stretch")

    st.header("Pratinjau data")
    sel = st.multiselect("Filter status", list(STATUS.values()), default=list(STATUS.values()))
    st.dataframe(df[df["status"].isin(sel)].drop(columns="status"),
                 hide_index=True, width="stretch", height=300)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.header("Statistik numerik")
        st.dataframe(df[NUM].describe().round(2), width="stretch")
    with c2:
        st.header("Kualitas data")
        st.metric("Nilai kosong", int(df[FEATURES + [TARGET]].isna().sum().sum()))
        st.metric("Baris duplikat", int(df[FEATURES + [TARGET]].duplicated().sum()))
        counts = df[TARGET].value_counts()
        st.metric("Tidak sakit / sakit", f"{counts[0]} / {counts[1]}")


def page_eda():
    df = load_data()
    page_header("Eksplorasi Data (EDA)", "Pola apa yang membedakan pasien sakit dan tidak sakit?")
    t1, t2, t3, t4 = st.tabs(["Target & Gender", "Nyeri Dada & Klinis", "Usia & Detak Jantung", "Korelasi"])

    with t1:
        c1, c2 = st.columns(2)
        counts = df["status"].value_counts().rename_axis("Status").reset_index(name="Jumlah")
        fig = px.bar(counts, x="Status", y="Jumlah", color="Status", color_discrete_map=COLORS,
                     text=counts["Jumlah"].map(lambda v: f"{v} ({v / len(df) * 100:.0f}%)"),
                     title="Distribusi target")
        c1.plotly_chart(fig.update_layout(showlegend=False, **PLOT), width="stretch")
        c2.plotly_chart(fig_bar_rate(df, "sex", "Persentase sakit menurut jenis kelamin"), width="stretch")
        r = rate_by(df, "sex").set_index("sex")["mean"]
        note(f"Laki-laki punya persentase sakit {r['Laki-laki']:.0f}% dibanding {r['Perempuan']:.0f}% "
             "pada perempuan di dataset ini. Ingat jumlah perempuan jauh lebih sedikit.")

    with t2:
        c1, c2 = st.columns(2)
        c1.plotly_chart(fig_bar_rate(df, "cp", "Sakit menurut tipe nyeri dada"), width="stretch")
        c2.plotly_chart(fig_bar_rate(df, "thal", "Sakit menurut hasil tes thalassemia"), width="stretch")
        c3, c4 = st.columns(2)
        c3.plotly_chart(fig_bar_rate(df, "exang", "Sakit menurut angina saat olahraga"), width="stretch")
        c4.plotly_chart(fig_bar_rate(df, "ca", "Sakit menurut jumlah pembuluh darah"), width="stretch")
        cp = rate_by(df, "cp").set_index("cp")["mean"]
        note(f"Pasien dengan nyeri dada *asymptomatic* paling sering terindikasi sakit "
             f"({cp['Asymptomatic']:.0f}%), jauh di atas tipe lain.")

    with t3:
        c1, c2 = st.columns(2)
        fig = px.histogram(df, x="age", color="status", barmode="overlay", nbins=20, opacity=.75,
                           color_discrete_map=COLORS, title="Distribusi usia",
                           labels={"age": "Usia (tahun)", "status": "Status"})
        c1.plotly_chart(fig.update_layout(**PLOT), width="stretch")
        fig = px.box(df, x="status", y="thalach", color="status", color_discrete_map=COLORS,
                     title="Detak jantung maksimum", labels={"thalach": "bpm", "status": ""})
        c2.plotly_chart(fig.update_layout(showlegend=False, **PLOT), width="stretch")
        opts = {"age": "Usia", "trestbps": "Tekanan darah", "chol": "Kolesterol", "oldpeak": "Depresi ST"}
        x = st.selectbox("Atribut sumbu X (sumbu Y: detak jantung maksimum)", list(opts),
                         format_func=opts.get)
        fig = px.scatter(df, x=x, y="thalach", color="status", color_discrete_map=COLORS,
                         labels={x: opts[x], "thalach": "Detak jantung maksimum", "status": "Status"})
        st.plotly_chart(fig.update_layout(**PLOT), width="stretch")
        m = df.groupby("status")["thalach"].mean()
        note(f"Rata-rata detak jantung maksimum pasien tidak sakit {m['Tidak sakit']:.0f} bpm, "
             f"pasien sakit {m['Sakit']:.0f} bpm.")

    with t4:
        corr = df[FEATURES + [TARGET]].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        aspect="auto", title="Matriks korelasi")
        st.plotly_chart(fig.update_layout(height=620, **PLOT), width="stretch")
        top = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False).head(3).index.tolist()
        note("Fitur dengan korelasi terkuat terhadap target: " + ", ".join(f"**{t}**" for t in top) + ".")


def page_preprocessing():
    df = load_data()
    page_header("Preprocessing", "Menyiapkan data mentah agar bisa dipelajari model.")

    st.header("1. Data kosong dan duplikat")
    miss = df[FEATURES + [TARGET]].isna().sum()
    st.dataframe(pd.DataFrame({"Kosong": miss, "Persen": (miss / len(df) * 100).round(2)}),
                 width="stretch")
    note(f"Total nilai kosong: **{int(miss.sum())}**, baris duplikat: "
         f"**{int(df[FEATURES + [TARGET]].duplicated().sum())}**. Tidak perlu imputasi atau penghapusan baris.")

    st.header("2. Seleksi dan transformasi fitur")
    c1, c2 = st.columns(2)
    c1.markdown("**Fitur numerik (5)**: " + ", ".join(f"`{c}`" for c in NUM) +
                "\n\nDi-*scale* dengan `StandardScaler`.")
    c2.markdown("**Fitur kategorik (8)**: " + ", ".join(f"`{c}`" for c in CAT) +
                "\n\nDi-*one-hot encode* dengan `OneHotEncoder`.")
    st.caption("Transformasi dimasukkan ke dalam *pipeline* sehingga hanya dipelajari dari data latih "
               "(mencegah kebocoran data / data leakage).")

    st.header("3. Sebelum dan sesudah")
    prep = make_preprocessor().fit(df[FEATURES])
    X_t = prep.transform(df[FEATURES])
    X_t = X_t.toarray() if hasattr(X_t, "toarray") else X_t
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    tab1, tab2 = st.tabs(["Data mentah", "Matriks siap model"])
    tab1.dataframe(df[FEATURES + [TARGET]].head(10), hide_index=True, width="stretch")
    tab2.dataframe(pd.DataFrame(X_t, columns=names).head(10).round(3), hide_index=True, width="stretch")
    st.caption(f"{len(FEATURES)} kolom asli menjadi {len(names)} kolom setelah encoding.")

    st.header("4. Pembagian data")
    res = train_all()
    c1, c2, c3 = st.columns(3)
    c1.metric("Data latih", res["n_train"])
    c2.metric("Data uji", res["n_test"])
    c3.metric("Proporsi sakit (latih / uji)",
              f"{res['train_rate'] * 100:.0f}% / {res['y_test'].mean() * 100:.0f}%")
    st.caption("Pembagian 80:20 dengan stratifikasi agar proporsi kelas target terjaga (random_state = 42).")


def page_pca():
    df = load_data()
    page_header("Reduksi Dimensi (PCA)",
                "Meringkas semua fitur menjadi sedikit komponen agar struktur data bisa dilihat.")
    X = make_preprocessor().fit_transform(df[FEATURES])
    X = X.toarray() if hasattr(X, "toarray") else X
    pca = PCA().fit(X)
    ratio = pca.explained_variance_ratio_ * 100
    cum = np.cumsum(ratio)

    target = st.slider("Target variansi yang ingin dipertahankan (%)", 50, 99, 90)
    n_need = int(np.argmax(cum >= target) + 1)
    st.success(f"Dibutuhkan **{n_need}** komponen dari {X.shape[1]} untuk menjelaskan minimal {target}% variansi.")

    c1, c2 = st.columns(2)
    k = min(12, len(ratio))
    fig = go.Figure()
    fig.add_bar(x=list(range(1, k + 1)), y=ratio[:k], name="Per komponen", marker_color=TEAL)
    fig.add_scatter(x=list(range(1, k + 1)), y=cum[:k], name="Kumulatif",
                    mode="lines+markers", line_color="#F5B942")
    fig.add_hline(y=target, line_dash="dash", line_color=RED)
    fig.update_layout(title="Scree plot", xaxis_title="Komponen utama",
                      yaxis_title="Variansi dijelaskan (%)", **PLOT)
    c1.plotly_chart(fig, width="stretch")

    comp = pca.transform(X)[:, :2]
    plot_df = pd.DataFrame({"PC1": comp[:, 0], "PC2": comp[:, 1], "Status": df["status"]})
    fig = px.scatter(plot_df, x="PC1", y="PC2", color="Status", color_discrete_map=COLORS, opacity=.8,
                     title="Sebaran pasien pada PC1 dan PC2",
                     labels={"PC1": f"PC1 ({ratio[0]:.0f}%)", "PC2": f"PC2 ({ratio[1]:.0f}%)"})
    c2.plotly_chart(fig.update_layout(**PLOT), width="stretch")
    note("Pasien sakit dan tidak sakit cenderung mengelompok di sisi berbeda tetapi masih saling tumpang "
         "tindih, artinya fitur punya daya pembeda namun butuh model klasifikasi. PCA di sini hanya untuk "
         "visualisasi; model pada halaman berikutnya memakai seluruh fitur.")


def page_modelling():
    res = train_all()
    table = res["results"]
    page_header("Modelling & Evaluasi",
                "Empat algoritma dibandingkan; model terbaik dipilih dari cross-validation 5-fold pada data latih.")

    st.header("Perbandingan model")
    st.dataframe(table.set_index("Model").round(3), width="stretch")
    best = table.iloc[0]
    st.success(f"Model terbaik: **{best['Model']}** (CV accuracy {best['CV Accuracy']:.3f}, "
               f"accuracy data uji {best['Accuracy']:.3f}).")
    long = table.melt(id_vars="Model", value_vars=["Accuracy", "F1", "ROC AUC"],
                      var_name="Metrik", value_name="Nilai")
    fig = px.bar(long, x="Model", y="Nilai", color="Metrik", barmode="group", title="Metrik pada data uji",
                 color_discrete_sequence=[TEAL, "#F5B942", RED])
    fig.update_yaxes(range=[0.5, 1.0])
    st.plotly_chart(fig.update_layout(**PLOT), width="stretch")

    st.header("Detail per model")
    name = st.selectbox("Pilih model", table["Model"].tolist())
    d, y = res["details"][name], res["y_test"]
    c1, c2 = st.columns(2)
    cm = confusion_matrix(y, d["pred"])
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Teal", title="Confusion matrix",
                    x=["Tidak sakit", "Sakit"], y=["Tidak sakit", "Sakit"],
                    labels=dict(x="Prediksi", y="Aktual"))
    c1.plotly_chart(fig.update_layout(coloraxis_showscale=False, **PLOT), width="stretch")
    fpr, tpr, _ = roc_curve(y, d["proba"])
    fig = go.Figure()
    fig.add_scatter(x=fpr, y=tpr, mode="lines", line_color=TEAL,
                    name=f"AUC = {roc_auc_score(y, d['proba']):.3f}")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), showlegend=False)
    fig.update_layout(title="Kurva ROC", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", **PLOT)
    c2.plotly_chart(fig, width="stretch")

    st.subheader("Classification report")
    rep = classification_report(y, d["pred"], target_names=["Tidak sakit", "Sakit"], output_dict=True)
    st.dataframe(pd.DataFrame(rep).T.round(3), width="stretch")
    fn = cm[1, 0]
    st.caption(f"Pada data uji ({len(y)} pasien) terdapat {fn} kasus sakit yang terlewat (false negative). "
               "Data uji kecil, jadi angka ini bisa bergeser bila pembagian data berbeda.")

    st.header("Fitur paling berpengaruh (Random Forest)")
    rf = res["evaluated"]["Random Forest"]
    feat = [n.split("__", 1)[1].split("_")[0] for n in rf.named_steps["prep"].get_feature_names_out()]
    imp = (pd.Series(rf.named_steps["model"].feature_importances_, index=feat)
           .groupby(level=0).sum().sort_values())
    fig = px.bar(imp, orientation="h", labels={"value": "Importance", "index": ""})
    fig.update_traces(marker_color=TEAL)
    st.plotly_chart(fig.update_layout(showlegend=False, **PLOT), width="stretch")
    st.caption("Importance kolom hasil one-hot digabung kembali ke fitur aslinya.")


def _result_card(model_name: str, proba: float):
    label = int(proba >= 0.5)
    left, right = st.columns(2)
    with left:
        if label:
            st.error("⚠️ Terindikasi **SAKIT jantung** (target = 1)")
        else:
            st.success("✅ Terindikasi **TIDAK sakit** (target = 0)")
        st.metric("Peluang sakit", f"{proba * 100:.1f}%")
        st.caption(f"Model: {model_name}")
    with right:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=proba * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if label else TEAL},
                   "threshold": {"line": {"color": "white", "width": 3}, "value": 50}}))
        st.plotly_chart(fig.update_layout(height=240, **PLOT), width="stretch")


def page_predict_one():
    df, res = load_data(), train_all()
    page_header("Prediksi Satu Pasien", "Isi data pasien, lalu lihat peluang terindikasi sakit jantung.")
    med = df[FEATURES].median()

    def pick(col, label):
        opts = sorted(df[col].unique().tolist())
        default = opts.index(int(med[col])) if int(med[col]) in opts else 0
        return st.selectbox(label, opts, index=default,
                            format_func=lambda v: f"{v} - {LABELS[col][v]}")

    with st.form("pasien"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Usia (tahun)", 20, 100, int(med["age"]))
            sex = pick("sex", "Jenis kelamin")
            trestbps = st.number_input("Tekanan darah istirahat (mmHg)", 80, 220, int(med["trestbps"]))
            fbs = pick("fbs", "Gula darah puasa")
            thalach = st.number_input("Detak jantung maksimum (bpm)", 60, 220, int(med["thalach"]))
            slope = pick("slope", "Kemiringan segmen ST")
            thal = pick("thal", "Hasil tes thalassemia")
        with c2:
            cp = pick("cp", "Tipe nyeri dada")
            chol = st.number_input("Kolesterol serum (mg/dl)", 100, 600, int(med["chol"]))
            restecg = pick("restecg", "Hasil EKG istirahat")
            exang = pick("exang", "Angina akibat olahraga")
            oldpeak = st.number_input("Depresi ST (oldpeak)", 0.0, 7.0, float(med["oldpeak"]), step=0.1)
            ca = pick("ca", "Jumlah pembuluh darah utama")
            model_name = st.selectbox("Model", res["results"]["Model"].tolist())
        go_btn = st.form_submit_button("Prediksi", type="primary")

    if go_btn:
        row = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                                 restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
                                 slope=slope, ca=ca, thal=thal)])[FEATURES]
        proba = float(res["final"][model_name].predict_proba(row)[0, 1])
        st.subheader("Hasil prediksi")
        _result_card(model_name, proba)
        st.warning("Keluaran model dari dataset Cleveland (303 pasien); bukan diagnosis medis.")


RANGES = {"sex": {0, 1}, "cp": {0, 1, 2, 3}, "fbs": {0, 1}, "restecg": {0, 1, 2},
          "exang": {0, 1}, "slope": {0, 1, 2}, "ca": {0, 1, 2, 3}, "thal": {1, 2, 3}}


def page_predict_batch():
    df, res = load_data(), train_all()
    page_header("Prediksi Massal (CSV)", "Unggah file CSV berisi banyak pasien, lalu unduh hasil prediksinya.")
    st.markdown("**Kolom wajib:** " + ", ".join(f"`{c}`" for c in FEATURES) +
                ". Kolom lain (misalnya `target`) boleh ada; bila `target` ada, akurasi ikut dihitung.")

    c1, c2 = st.columns(2)
    c1.download_button("Unduh template CSV", df[FEATURES].head(3).to_csv(index=False).encode(),
                       "template_pasien.csv", "text/csv")
    use_sample = c2.toggle("Pakai 30 pasien contoh dari dataset")
    model_name = st.selectbox("Model", res["results"]["Model"].tolist())
    up = st.file_uploader("Unggah CSV", type=["csv"])

    data = None
    if use_sample:
        data = df.sample(30, random_state=1)[FEATURES + [TARGET]].reset_index(drop=True)
    elif up is not None:
        try:
            data = pd.read_csv(io.BytesIO(up.getvalue()), encoding="utf-8-sig")
        except Exception as e:
            st.error(f"CSV gagal dibaca: {e}")
    if data is None:
        return

    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        st.error("Kolom wajib belum ada: " + ", ".join(missing))
        return

    feats = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = feats.notna().all(axis=1)
    for col, allowed in RANGES.items():
        valid &= feats[col].isin(allowed)
    if (~valid).any():
        st.warning(f"{int((~valid).sum())} baris dilewati karena kosong / nilai di luar kode yang dikenal.")
    if not valid.any():
        return

    out = data[valid].copy()
    proba = res["final"][model_name].predict_proba(feats[valid])[:, 1]
    out["peluang_sakit"] = proba.round(4)
    out["prediksi"] = np.where(proba >= .5, "Sakit", "Tidak sakit")

    m1, m2 = st.columns(2)
    m1.metric("Pasien diprediksi", len(out))
    m2.metric("Diprediksi sakit", f"{(out['prediksi'] == 'Sakit').mean() * 100:.0f}%")
    if TARGET in out.columns and out[TARGET].isin([0, 1]).all():
        acc = ((proba >= .5).astype(int) == out[TARGET].astype(int)).mean()
        st.info(f"Akurasi terhadap kolom target: **{acc * 100:.1f}%**. Bila data ini bagian dari dataset "
                "Cleveland, angkanya terlalu optimistis karena model dilatih pada data yang sama.")
    st.dataframe(out, hide_index=True, width="stretch")
    st.download_button("Unduh hasil prediksi", out.to_csv(index=False).encode(),
                       "hasil_prediksi.csv", "text/csv")


def page_conclusion():
    df, res = load_data(), train_all()
    best = res["results"].iloc[0]
    sex = rate_by(df, "sex").set_index("sex")["mean"]
    cp = rate_by(df, "cp").set_index("cp")["mean"]
    exang = rate_by(df, "exang").set_index("exang")["mean"]
    page_header("Kesimpulan & Saran", "Ringkasan temuan dan rekomendasi pengembangan.")

    st.header("Kesimpulan")
    st.markdown(
        f"- Dari {len(df)} pasien, **{df[TARGET].mean() * 100:.0f}%** terindikasi sakit jantung.\n"
        f"- Tipe nyeri dada **asymptomatic** paling berkaitan dengan penyakit ({cp['Asymptomatic']:.0f}% sakit).\n"
        f"- Angina saat olahraga: {exang['Ya']:.0f}% sakit bila *ya* vs {exang['Tidak']:.0f}% bila *tidak*.\n"
        f"- Laki-laki {sex['Laki-laki']:.0f}% sakit vs perempuan {sex['Perempuan']:.0f}%.\n"
        f"- Model terbaik menurut CV: **{best['Model']}** dengan akurasi data uji **{best['Accuracy'] * 100:.1f}%**, "
        f"F1 **{best['F1']:.2f}**, recall **{best['Recall']:.2f}**, dan ROC AUC **{best['ROC AUC']:.2f}**.")

    st.header("Saran")
    st.markdown(
        "- Lakukan *hyperparameter tuning* (GridSearchCV / RandomizedSearchCV) pada model terbaik.\n"
        "- Data hanya 303 pasien dan data uji 61 pasien, sehingga hasil sebaiknya dibaca sebagai pola umum; "
        "gunakan *repeated cross-validation* untuk estimasi yang lebih stabil.\n"
        "- Pada konteks medis, recall (kasus sakit yang tidak terlewat) perlu dipantau di samping akurasi; "
        "atur ambang probabilitas bila ingin menekan false negative.\n"
        "- Aplikasi ini untuk pembelajaran dan bukan pengganti pemeriksaan dokter.")


# ------------------------------------------------------------------------ main
def main():
    st.set_page_config(page_title="Prediksi Penyakit Jantung", page_icon="❤️", layout="wide")
    if not DATA_PATH.exists():
        st.error("File `Heart_disease_cleveland_new.csv` tidak ditemukan di folder aplikasi.")
        st.stop()

    nav = st.navigation({
        "Pengantar": [
            st.Page(page_home, title="Beranda", icon=":material/home:", default=True, url_path="beranda"),
            st.Page(page_dataset, title="Tentang Dataset", icon=":material/database:", url_path="dataset"),
            st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:", url_path="eda"),
        ],
        "Pengolahan & Model": [
            st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:", url_path="preprocessing"),
            st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon=":material/bubble_chart:", url_path="pca"),
            st.Page(page_modelling, title="Modelling & Evaluasi", icon=":material/model_training:", url_path="modelling"),
        ],
        "Penerapan": [
            st.Page(page_predict_one, title="Prediksi Satu Pasien", icon=":material/person:", url_path="prediksi"),
            st.Page(page_predict_batch, title="Prediksi Massal (CSV)", icon=":material/upload_file:", url_path="massal"),
            st.Page(page_conclusion, title="Kesimpulan & Saran", icon=":material/task_alt:", url_path="kesimpulan"),
        ],
    })
    with st.sidebar:
        st.divider()
        st.caption("Prediksi penyakit jantung · data Cleveland")
        st.markdown("**Anggota Kelompok**")
        for name, nim in MEMBERS:
            st.caption(f"{name} · NIM {nim}")
    nav.run()


if __name__ == "__main__":
    main()
