"""
Fungsi bersama untuk website Prediksi Penyakit Jantung (Heart Disease Cleveland).
Berisi: warna/tema, pemuatan data, definisi model, evaluasi, dan cache hasil pelatihan.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "Heart_disease_cleveland_new.csv"
RANDOM_STATE = 42

# =========================== EDIT WARNA DI SINI ===========================
WARNA_SEHAT = "#1FB5A5"     # kelas 0 (tidak sakit), kotak "sesudah"
WARNA_SAKIT = "#EF7171"     # kelas 1 (sakit), kotak "sebelum"
WARNA_AKSEN = "#1B8F8C"     # garis kartu metrik, kotak info, awal gradasi banner
WARNA_AKSEN_2 = "#145A5E"   # ujung gradasi banner
WARNA_NETRAL = "#6c757d"    # garis bantu, pembanding
# ==========================================================================

# Anggota kelompok (isi NIM yang masih kosong)
ANGGOTA = [
    ("Azfi Muhajir", "231011400341"),
    ("Agnes Laurencia", "231011403216"),
    ("Fickar Adirangga", "231011402270"),
]

NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUM + CAT
TARGET = "target"

LABELS = {
    "sex": {0: "Perempuan", 1: "Laki-laki"},
    "cp": {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
    "fbs": {0: "≤ 120 mg/dl", 1: "> 120 mg/dl"},
    "restecg": {0: "Normal", 1: "Kelainan gelombang ST-T", 2: "Hipertrofi ventrikel kiri"},
    "exang": {0: "Tidak", 1: "Ya"},
    "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "ca": {0: "0 pembuluh", 1: "1 pembuluh", 2: "2 pembuluh", 3: "3 pembuluh"},
    "thal": {1: "Normal", 2: "Cacat tetap", 3: "Cacat reversibel"},
}
NAMA_FITUR = {
    "age": "Usia (tahun)", "sex": "Jenis kelamin", "cp": "Tipe nyeri dada",
    "trestbps": "Tekanan darah istirahat (mmHg)", "chol": "Kolesterol serum (mg/dl)",
    "fbs": "Gula darah puasa", "restecg": "Hasil EKG istirahat",
    "thalach": "Detak jantung maksimum (bpm)", "exang": "Angina saat olahraga",
    "oldpeak": "Depresi ST (oldpeak)", "slope": "Kemiringan segmen ST",
    "ca": "Jumlah pembuluh darah utama", "thal": "Hasil tes thalassemia",
}
# batas isian: (minimum, maksimum, langkah, format)
SPEK_NUM = {
    "age": (20.0, 100.0, 1.0, "%.0f"), "trestbps": (80.0, 220.0, 1.0, "%.0f"),
    "chol": (100.0, 600.0, 1.0, "%.0f"), "thalach": (60.0, 220.0, 1.0, "%.0f"),
    "oldpeak": (0.0, 7.0, 0.1, "%.1f"),
}
KAMUS = pd.DataFrame([
    ("age", "Usia pasien (tahun)", "Numerik"),
    ("sex", "Jenis kelamin (0 = perempuan, 1 = laki-laki)", "Kategorik"),
    ("cp", "Tipe nyeri dada (0 = typical angina ... 3 = asymptomatic)", "Kategorik"),
    ("trestbps", "Tekanan darah saat istirahat (mmHg)", "Numerik"),
    ("chol", "Kolesterol serum (mg/dl)", "Numerik"),
    ("fbs", "Gula darah puasa > 120 mg/dl (0 = tidak, 1 = ya)", "Kategorik"),
    ("restecg", "Hasil EKG istirahat (0 = normal, 1 = kelainan ST-T, 2 = hipertrofi ventrikel kiri)", "Kategorik"),
    ("thalach", "Detak jantung maksimum (bpm)", "Numerik"),
    ("exang", "Angina akibat olahraga (0 = tidak, 1 = ya)", "Kategorik"),
    ("oldpeak", "Depresi segmen ST akibat olahraga relatif terhadap istirahat", "Numerik"),
    ("slope", "Kemiringan segmen ST puncak olahraga (0 = upsloping, 1 = flat, 2 = downsloping)", "Kategorik"),
    ("ca", "Jumlah pembuluh darah utama (0-3) berwarna pada fluoroskopi", "Kategorik"),
    ("thal", "Tes thalassemia (1 = normal, 2 = cacat tetap, 3 = cacat reversibel)", "Kategorik"),
    ("target", "Target: 0 = tidak sakit, 1 = sakit jantung", "Target"),
], columns=["Kolom", "Arti", "Tipe"])


# --------------------------------------------------------------------------- #
# Tema
# --------------------------------------------------------------------------- #
def pasang_tema():
    st.markdown(
        f"""
        <style>
        .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }}
        h1 {{ letter-spacing: -0.5px; }}
        [data-testid="stMetric"] {{
            background: rgba(128,128,128,0.08);
            border: 1px solid rgba(128,128,128,0.20);
            border-left: 5px solid {WARNA_AKSEN};
            padding: 0.8rem 1rem; border-radius: 10px;
        }}
        .kotak {{
            border-radius: 10px; padding: 0.9rem 1.1rem; margin: 0.5rem 0 1rem 0;
            border: 1px solid rgba(128,128,128,0.25); background: rgba(128,128,128,0.07);
        }}
        .kotak.sebelum {{ border-left: 5px solid {WARNA_SAKIT}; }}
        .kotak.sesudah {{ border-left: 5px solid {WARNA_SEHAT}; }}
        .kotak.info    {{ border-left: 5px solid {WARNA_AKSEN}; }}
        .kotak b.tag   {{ font-size: 0.75rem; letter-spacing: 1px; }}
        .hero {{
            padding: 2rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
            background: linear-gradient(135deg, {WARNA_AKSEN} 0%, {WARNA_AKSEN_2} 100%); color: white;
        }}
        .hero h1 {{ color: white; margin: 0 0 .3rem 0; }}
        .hero p  {{ color: rgba(255,255,255,.92); margin: 0; font-size: 1.05rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(judul, subjudul):
    st.markdown(f'<div class="hero"><h1>{judul}</h1><p>{subjudul}</p></div>', unsafe_allow_html=True)


def kotak(isi, jenis="info", tag=None):
    label = f'<b class="tag">{tag}</b><br>' if tag else ""
    st.markdown(f'<div class="kotak {jenis}">{label}{isi}</div>', unsafe_allow_html=True)


def tata_letak_plotly(fig, tinggi=380):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def fmt(x, d=4):
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{x:.{d}f}".replace(".", ",")


def nama_status(y):
    return np.where(np.asarray(y) == 1, "Sakit", "Tidak sakit")


PETA_WARNA = {"Tidak sakit": WARNA_SEHAT, "Sakit": WARNA_SAKIT}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_data
def muat_data():
    return pd.read_csv(DATA_PATH, encoding="utf-8-sig")


@st.cache_data
def siapkan_xy():
    df = muat_data()
    return df[FEATURES].copy(), df[TARGET].copy()


@st.cache_data
def bagi_data():
    X, y = siapkan_xy()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def profil(X, mask):
    """Nilai 'tipikal' kelompok: median untuk numerik, modus untuk kategorik."""
    sub = X[mask]
    return pd.Series({f: (sub[f].median() if f in NUM else sub[f].mode()[0]) for f in FEATURES})


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def buat_pra(skala=True):
    """Imputasi + (scaling numerik) + one-hot kategorik. Selalu di dalam Pipeline."""
    langkah_num = [("imputer", SimpleImputer(strategy="median"))]
    if skala:
        langkah_num.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(langkah_num), NUM),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
    ])


def buat_pipa(model, skala=True):
    return Pipeline([("pra", buat_pra(skala)), ("model", model)])


NAMA_MODEL = ["K-NN", "Random Forest", "Logistic Regression", "Decision Tree"]


def model_empat():
    """Empat algoritma: K-NN (default), Random Forest, Logistic Regression, Decision Tree."""
    return {
        "K-NN": buat_pipa(KNeighborsClassifier(n_neighbors=5)),
        "Random Forest": buat_pipa(RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE), False),
        "Logistic Regression": buat_pipa(LogisticRegression(max_iter=1000)),
        "Decision Tree": buat_pipa(DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE), False),
    }


KONFIGURASI = pd.DataFrame([
    ("Berbasis jarak", "K-NN Classifier", "k = 5, weights = uniform, jarak Euclidean", "Ya (StandardScaler)"),
    ("Pohon dan ensemble", "Random Forest", "200 pohon", "Tidak perlu"),
    ("Linear", "Logistic Regression", "max_iter = 1000, regularisasi L2 bawaan", "Ya (StandardScaler)"),
    ("Pohon dan ensemble", "Decision Tree", "max_depth = 5", "Tidak perlu"),
], columns=["Kelompok", "Model", "Konfigurasi", "Perlu scaling"])

PEMETAAN_AUDIT = pd.DataFrame([
    ("Fitur numerik dan kategorik bercampur, hubungan non-linear", "Random Forest", "Menangani interaksi antarfitur tanpa scaling"),
    ("Skala numerik berbeda jauh (chol vs oldpeak), pola lokal", "K-NN", "Efektif setelah StandardScaler; jarak antar pasien mudah dijelaskan"),
    ("Sampel kecil (303), kolinearitas rendah", "Logistic Regression", "Sederhana, stabil, koefisien dapat ditafsirkan"),
    ("Pembanding aturan yang transparan", "Decision Tree", "Aturan percabangan mudah dibaca; batas bawah untuk ensemble"),
], columns=["Temuan audit", "Algoritma", "Alasan"])


def model_knn_optimasi(k=11, weights="uniform", metric="euclidean"):
    return buat_pipa(KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric))


# --------------------------------------------------------------------------- #
# Evaluasi
# --------------------------------------------------------------------------- #
def skor_model(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def hitung_metrik(y_true, y_pred, skor=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (Sakit)": precision_score(y_true, y_pred, zero_division=0),
        "Recall (Sakit)": recall_score(y_true, y_pred, zero_division=0),
        "F1 (Sakit)": f1_score(y_true, y_pred, zero_division=0),
        "F1 makro": f1_score(y_true, y_pred, average="macro"),
        "ROC-AUC": roc_auc_score(y_true, skor) if skor is not None else np.nan,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


@st.cache_resource(show_spinner="Melatih model dasar...")
def latih_model_dasar():
    """Latih 4 model pada data latih, evaluasi sekali pada data uji."""
    Xtr, Xte, ytr, yte = bagi_data()
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    model, baris, prediksi = {}, [], {}
    for nama, m in model_empat().items():
        t0 = time.perf_counter(); m.fit(Xtr, ytr); t_latih = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = m.predict(Xte); t_pred = time.perf_counter() - t0
        skor = skor_model(m, Xte)
        met = hitung_metrik(yte, pred, skor)
        cvs = cross_validate(m, Xtr, ytr, cv=cv, scoring="f1_macro")["test_score"]
        met.update({"Model": nama, "F1 makro CV": cvs.mean(), "F1 makro CV std": cvs.std(),
                    "Waktu latih (dtk)": t_latih, "Waktu prediksi (dtk)": t_pred})
        baris.append(met); model[nama] = m; prediksi[nama] = (pred, skor)
    return model, pd.DataFrame(baris), prediksi


@st.cache_resource(show_spinner="Menjalankan Grid Search (40 kombinasi x 5-fold)...")
def jalankan_optimasi(skor="accuracy"):
    """Grid Search 5-fold pada K-NN (jumlah tetangga, bobot, jarak)."""
    Xtr, Xte, ytr, yte = bagi_data()
    grid = {"model__n_neighbors": list(range(3, 22, 2)),
            "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"]}
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(buat_pipa(KNeighborsClassifier()), grid, cv=cv, scoring=skor, n_jobs=-1).fit(Xtr, ytr)
    sebelum = model_empat()["K-NN"].fit(Xtr, ytr)      # k = 5, uniform, euclidean (bawaan)
    terbaik = gs.best_estimator_
    hasil = {}
    for nama, m in [("Sebelum", sebelum), ("Sesudah", terbaik)]:
        hasil[nama] = hitung_metrik(yte, m.predict(Xte), skor_model(m, Xte))
    return {"gs": gs, "params": gs.best_params_, "cv_terbaik": gs.best_score_, "model": terbaik,
            "hasil": hasil, "skor": skor, "tabel": pd.DataFrame(gs.cv_results_)}


@st.cache_data(show_spinner="Validasi silang 4 model...")
def hasil_cv():
    Xtr, _, ytr, _ = bagi_data()
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    skor = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
            "F1": "f1", "ROC-AUC": "roc_auc"}
    baris = []
    for nama, m in model_empat().items():
        r = cross_validate(m, Xtr, ytr, cv=cv, scoring=skor)
        baris.append({"Model": nama, **{k: r[f"test_{k}"].mean() for k in skor},
                      "F1 (std)": r["test_F1"].std()})
    return pd.DataFrame(baris).sort_values("F1", ascending=False).reset_index(drop=True)


@st.cache_resource(show_spinner="Menyiapkan model prediksi...")
def model_prediksi():
    """Semua model dilatih pada data latih; dipakai halaman prediksi tunggal dan massal."""
    daftar = {"K-NN + optimasi (Grid Search)": jalankan_optimasi()["model"]}
    dasar, _, _ = latih_model_dasar()
    daftar.update(dasar)
    return daftar


def vif_dari_korelasi(D):
    """VIF tiap kolom = elemen diagonal invers matriks korelasi."""
    c = np.corrcoef(D.T.values)
    return pd.Series(np.diag(np.linalg.inv(c)), index=D.columns)


def ringkas_kualitas_data():
    df = muat_data()
    X, y = siapkan_xy()
    q1, q3 = X[NUM].quantile(0.25), X[NUM].quantile(0.75)
    iqr = q3 - q1
    mask = (X[NUM] < q1 - 1.5 * iqr) | (X[NUM] > q3 + 1.5 * iqr)
    return {
        "baris": len(df), "kolom": df.shape[1],
        "missing": int(df.isna().sum().sum()), "duplikat": int(df.duplicated().sum()),
        "anomali": int((X[["age", "trestbps", "chol", "thalach"]] <= 0).any(axis=1).sum()),
        "nol_oldpeak": int((X["oldpeak"] == 0).sum()),
        "outlier_baris": int(mask.any(axis=1).sum()), "outlier_sel": int(mask.sum().sum()),
        "miring": int((X[NUM].skew().abs() > 1).sum()),
        "sehat": int((y == 0).sum()), "sakit": int((y == 1).sum()),
        "rasio": (y == 0).sum() / (y == 1).sum(),
    }
