# AgroClima

## Jalankan di komputer (Python 3.11 atau 3.12)
    pip install -r requirements.txt
    python train.py          # evaluasi + simpan model.joblib
    streamlit run app.py     # buka http://localhost:8501

## Deploy ke Streamlit Community Cloud
1. Buat repositori GitHub dan unggah seluruh isi folder ini, termasuk `.streamlit/`.
2. Buka https://share.streamlit.io lalu masuk dengan GitHub.
3. Klik **Create app**, pilih repositori dan branch, isi main file `app.py`.
4. Di **Advanced settings**, pilih Python 3.12, lalu klik **Deploy**.

GPS browser hanya bekerja lewat HTTPS atau localhost. Streamlit Cloud sudah HTTPS.

## Catatan
- Suhu dan kelembapan adalah rata-rata periode terpilih. Curah hujan adalah rata-rata per 30 hari.
  Dataset tidak disertai keterangan periode di CSV, jadi ini asumsi.
- API gratis Open-Meteo ditujukan untuk pemakaian non-komersial.
- Hasil evaluasi ada di `evaluasi.txt` dan `confusion_matrix.csv`.
