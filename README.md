# Prediksi Penyakit Jantung (Heart Disease Cleveland) - Streamlit

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501. Pertama kali dibuka, Grid Search (200 pelatihan) berjalan beberapa detik lalu di-cache.

## Struktur
- `app.py` navigasi (st.navigation), `utils.py` warna, data, model, evaluasi, tema
- `halaman/` beranda, dataset, eda, preprocessing, pca, optimasi, modelling, prediksi, massal, kesimpulan
- `data/Heart_disease_cleveland_new.csv` dataset (303 baris, 14 kolom)

## Mengubah warna
Edit blok `EDIT WARNA DI SINI` di `utils.py` (kartu, banner, grafik) dan `primaryColor` di `.streamlit/config.toml`.
