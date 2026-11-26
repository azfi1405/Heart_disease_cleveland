from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="Dashboard Heart Disease Cleveland",
    page_icon="❤️",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "Heart_disease_cleveland_new.csv"
REQUIRED_COLUMNS = {
    "age", "sex", "cp", "trestbps", "chol", "thalach", "target"
}


@st.cache_data
def load_csv(source):
    return pd.read_csv(source)


def prepare_data(data):
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        st.error(
            "Dataset tidak memiliki kolom yang diperlukan: "
            + ", ".join(sorted(missing))
        )
        st.stop()

    data = data.copy()
    data["status"] = data["target"].map(
        {0: "Tidak sakit", 1: "Sakit"}
    ).fillna(data["target"].astype(str))

    data["jenis_kelamin"] = data["sex"].map(
        {0: "Perempuan", 1: "Laki-laki"}
    ).fillna(data["sex"].astype(str))

    return data


st.title("❤️ Dashboard Analisis Heart Disease Cleveland")
st.caption(
    "Eksplorasi data klinis secara interaktif — bukan alat diagnosis medis."
)

with st.sidebar:
    st.header("Pengaturan dan Filter")

    uploaded_file = st.file_uploader(
        "Unggah dataset CSV (opsional)",
        type=["csv"],
        help="Jika tidak mengunggah berkas, aplikasi memakai CSV bawaan.",
    )

    try:
        if uploaded_file is not None:
            raw_df = load_csv(uploaded_file.getvalue())
            st.success("Dataset unggahan berhasil dimuat.")
        elif DATA_PATH.exists():
            raw_df = load_csv(DATA_PATH)
        else:
            st.error(
                "File dataset tidak ditemukan. Pastikan "
                "`Heart_disease_cleveland_new.csv` berada di folder aplikasi."
            )
            st.stop()
    except Exception as error:
        st.error(f"Dataset gagal dibaca: {error}")
        st.stop()

df = prepare_data(raw_df)

age_min = int(df["age"].min())
age_max = int(df["age"].max())

with st.sidebar:
    age_range = st.slider(
        "Rentang usia",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
    )

    available_statuses = sorted(df["status"].dropna().unique().tolist())
    selected_statuses = st.multiselect(
        "Status pada dataset",
        options=available_statuses,
        default=available_statuses,
    )

    selected_sex = st.selectbox(
        "Jenis kelamin",
        ["Semua", "Perempuan", "Laki-laki"],
    )

filtered_df = df[
    df["age"].between(age_range[0], age_range[1])
    & df["status"].isin(selected_statuses)
].copy()

if selected_sex != "Semua":
    filtered_df = filtered_df[
        filtered_df["jenis_kelamin"] == selected_sex
    ]

if filtered_df.empty:
    st.warning("Tidak ada data yang cocok dengan filter pilihan.")
    st.stop()

# Ringkasan
total_patients = len(filtered_df)
sick_count = int((filtered_df["target"] == 1).sum())
healthy_count = int((filtered_df["target"] == 0).sum())
sick_percentage = sick_count / total_patients * 100

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Jumlah pasien", f"{total_patients:,}")
metric2.metric("Sakit pada dataset", f"{sick_count:,}")
metric3.metric("Tidak sakit pada dataset", f"{healthy_count:,}")
metric4.metric("Proporsi target sakit", f"{sick_percentage:.1f}%")

st.info(
    "Nilai target adalah label yang sudah tercatat di dataset. "
    "Aplikasi ini hanya menampilkan ringkasan dan visualisasi, "
    "bukan memprediksi atau mendiagnosis kondisi seseorang."
)

tab_overview, tab_charts, tab_explore, tab_input = st.tabs(
    ["Ringkasan", "Visualisasi", "Data", "Bandingkan Nilai"]
)

with tab_overview:
    st.subheader("Gambaran umum data terfilter")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Jumlah pasien berdasarkan status")
        status_counts = (
            filtered_df["status"]
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Jumlah pasien")
        )
        fig_status = px.bar(
            status_counts,
            x="Status",
            y="Jumlah pasien",
            color="Status",
            color_discrete_map={
                "Tidak sakit": "#4C78A8",
                "Sakit": "#E45756",
            },
        )
        st.plotly_chart(fig_status, use_container_width=True)

    with col2:
        st.markdown("#### Statistik deskriptif")
        numeric_columns = [
            column
            for column in ["age", "trestbps", "chol", "thalach", "oldpeak"]
            if column in filtered_df.columns
        ]
        st.dataframe(
            filtered_df[numeric_columns].describe().round(2),
            use_container_width=True,
        )

with tab_charts:
    st.subheader("Eksplorasi visual")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Distribusi usia berdasarkan status")
        fig_age = px.histogram(
            filtered_df,
            x="age",
            color="status",
            barmode="overlay",
            nbins=20,
            opacity=0.75,
            labels={"age": "Usia (tahun)", "status": "Status"},
            color_discrete_map={
                "Tidak sakit": "#4C78A8",
                "Sakit": "#E45756",
            },
        )
        st.plotly_chart(fig_age, use_container_width=True)

    with col2:
        st.markdown("#### Kolesterol berdasarkan status")
        fig_chol = px.box(
            filtered_df,
            x="status",
            y="chol",
            color="status",
            labels={
                "status": "Status",
                "chol": "Kolesterol serum (mg/dl)",
            },
            color_discrete_map={
                "Tidak sakit": "#4C78A8",
                "Sakit": "#E45756",
            },
        )
        st.plotly_chart(fig_chol, use_container_width=True)

    st.markdown("#### Usia dan detak jantung maksimum")
    scatter_options = {
        "age": "Usia",
        "thalach": "Detak jantung maksimum",
        "trestbps": "Tekanan darah saat istirahat",
        "chol": "Kolesterol",
    }
    x_label = st.selectbox(
        "Pilih atribut sumbu X",
        options=list(scatter_options.keys()),
        format_func=lambda value: scatter_options[value],
    )

    fig_scatter = px.scatter(
        filtered_df,
        x=x_label,
        y="thalach",
        color="status",
        hover_data=[
            column
            for column in ["age", "sex", "cp", "chol", "target"]
            if column in filtered_df.columns
        ],
        labels={
            x_label: scatter_options[x_label],
            "thalach": "Detak jantung maksimum",
            "status": "Status",
        },
        color_discrete_map={
            "Tidak sakit": "#4C78A8",
            "Sakit": "#E45756",
        },
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab_explore:
    st.subheader("Data pasien")
    st.write(f"Menampilkan **{len(filtered_df)}** baris sesuai filter.")

    columns_to_show = st.multiselect(
        "Pilih kolom",
        options=list(filtered_df.columns),
        default=list(filtered_df.columns),
    )

    st.dataframe(
        filtered_df[columns_to_show],
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Unduh data terfilter sebagai CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="heart_disease_data_terfilter.csv",
        mime="text/csv",
    )

with tab_input:
    st.subheader("Bandingkan nilai dengan rata-rata dataset")
    st.caption(
        "Nilai yang dimasukkan hanya dibandingkan secara deskriptif "
        "dengan dataset. Hasilnya bukan diagnosis medis."
    )

    with st.form("comparison_form"):
        input_age = st.number_input(
            "Usia (tahun)", min_value=1, max_value=120, value=50
        )
        input_trestbps = st.number_input(
            "Tekanan darah saat istirahat (mmHg)",
            min_value=50,
            max_value=300,
            value=120,
        )
        input_chol = st.number_input(
            "Kolesterol serum (mg/dl)",
            min_value=50,
            max_value=1000,
            value=240,
        )
        input_thalach = st.number_input(
            "Detak jantung maksimum (bpm)",
            min_value=30,
            max_value=300,
            value=150,
        )
        submitted = st.form_submit_button("Bandingkan")

    if submitted:
        comparison_columns = [
            ("Usia", "age", input_age, "tahun"),
            ("Tekanan darah", "trestbps", input_trestbps, "mmHg"),
            ("Kolesterol", "chol", input_chol, "mg/dl"),
            ("Detak jantung maksimum", "thalach", input_thalach, "bpm"),
        ]

        st.markdown("#### Selisih dari rata-rata dataset")
        comparison_cols = st.columns(len(comparison_columns))

        for column, (label, data_column, value, unit) in zip(
            comparison_cols, comparison_columns
        ):
            average = filtered_df[data_column].mean()
            column.metric(
                label,
                f"{value} {unit}",
                f"{value - average:+.1f} dari rata-rata",
            )

st.divider()
st.caption(
    "Dataset Heart Disease Cleveland digunakan untuk keperluan "
    "pembelajaran dan eksplorasi data."
)