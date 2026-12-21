from datetime import date, timedelta

import joblib
import pandas as pd
import requests
import streamlit as st
from streamlit_js_eval import get_geolocation

from fitur import analisis
from train import DIR, FITUR, latih, muat_data
from varietas import TIDAK_UMUM, VARIETAS

NAMA = {"rice": "Padi", "maize": "Jagung", "kidneybeans": "Kacang merah", "mungbean": "Kacang hijau",
        "pomegranate": "Delima", "banana": "Pisang", "mango": "Mangga", "grapes": "Anggur",
        "watermelon": "Semangka", "muskmelon": "Melon", "orange": "Jeruk", "papaya": "Pepaya",
        "coconut": "Kelapa", "cotton": "Kapas", "coffee": "Kopi"}
TIPS = {"rice": "Atur air sawah dan pantau wereng.", "maize": "Jaga drainase, jangan sampai tergenang.",
        "banana": "Lindungi dari angin kencang dan buang daun kering.",
        "coconut": "Tanaman tahunan, rencanakan untuk jangka panjang.",
        "mungbean": "Cocok sebagai selingan setelah padi.", "watermelon": "Hindari genangan saat buah membesar.",
        "papaya": "Akarnya mudah busuk, buat drainase yang baik."}

st.set_page_config(page_title="AgroClima", page_icon="🌱", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
.stApp,.stApp p,.stApp h1,.stApp h2,.stApp h3,.stApp label,.stApp button p{font-family:'Plus Jakarta Sans',sans-serif}
.stApp{background:#F3F7F2}
.block-container{max-width:1100px;padding-top:3.5rem}
[data-testid="stSidebar"]{background:#E6F0E7}
.hero{background:radial-gradient(circle at 88% 15%,#F2C14E 0 46px,#F2C14E33 47px 90px,transparent 91px),
linear-gradient(135deg,#0B3D2E,#146C43 60%,#1C7E8C);color:#fff;padding:44px 36px;border-radius:24px;margin-bottom:20px}
.hero h1{color:#fff;font-size:2.6rem;font-weight:800;margin:0;padding:0}
.hero p{margin:10px 0 0;max-width:34rem;font-size:1.05rem}
[data-testid="stMetric"]{background:#fff;border:1px solid #D5E5D8;border-radius:16px;padding:16px}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-radius:18px}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stButton button{border-radius:999px;padding:.5rem 1.6rem;font-weight:600}
</style><div class="hero"><h1>AgroClima</h1>
<p>Pilih lokasi, isi pH tanah, lalu lihat tanaman yang paling cocok dengan cuaca di lahan Anda.</p></div>""",
            unsafe_allow_html=True)


@st.cache_resource
def muat_model():
    try:
        return joblib.load(DIR / "model.joblib")
    except Exception:
        return latih()


def api(url, **params):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=6 * 3600, show_spinner="Mengambil data cuaca...")
def ambil_cuaca(lat, lon, hari):
    akhir = date.today() - timedelta(days=6)
    d = pd.DataFrame(api("https://archive-api.open-meteo.com/v1/archive", latitude=lat, longitude=lon,
                         timezone="auto", start_date=str(akhir - timedelta(days=hari - 1)), end_date=str(akhir),
                         daily="temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum")["daily"])
    hasil = {"temperature": d["temperature_2m_mean"].mean(),
             "humidity": d["relative_humidity_2m_mean"].mean(),
             "rainfall": d["precipitation_sum"].mean() * 30}
    if any(pd.isna(v) for v in hasil.values()):
        raise ValueError("data cuaca kosong")
    return hasil


@st.cache_data(ttl=3600, show_spinner=False)
def prakiraan(lat, lon):
    d = api("https://api.open-meteo.com/v1/forecast", latitude=lat, longitude=lon, timezone="auto",
            daily="temperature_2m_max,temperature_2m_min,precipitation_sum")["daily"]
    return pd.DataFrame(d).set_index("time").rename(columns={
        "temperature_2m_max": "Suhu maks (°C)", "temperature_2m_min": "Suhu min (°C)",
        "precipitation_sum": "Hujan (mm)"})


def rekomendasi(nilai):
    x = pd.DataFrame([nilai])[FITUR]
    model = muat_model()
    skor = pd.Series(model.predict_proba(x)[0], index=model.classes_).drop(TIDAK_UMUM).nlargest(3)
    data, _ = muat_data()
    if any(not data[f].min() <= nilai[f] <= data[f].max() for f in FITUR):
        st.warning("Ada nilai di luar rentang data latih, hasil kurang bisa dipercaya.")
    for kolom, (t, p) in zip(st.columns(3), skor.items()):
        with kolom.container(border=True):
            st.subheader(NAMA.get(t, t))
            st.progress(float(p), text=f"Skor model {p:.0%}")
            st.write(TIPS.get(t, "Tanyakan cara budidaya ke penyuluh."))
            for nama, ket in VARIETAS.get(t, []):
                st.markdown(f"- **{nama}**: {ket}")
            if t not in VARIETAS:
                st.caption("Data bibit belum tersedia.")
    return skor


with st.sidebar:
    st.header("📍 Lokasi")
    cara = st.radio("Sumber lokasi", ["GPS", "Cari daerah", "Isi manual"])
    lat = lon = None
    if cara == "GPS":
        pos = get_geolocation()
        if pos and "coords" in pos:
            lat, lon = pos["coords"]["latitude"], pos["coords"]["longitude"]
        else:
            st.info("Izinkan akses lokasi, atau pilih cara lain.")
    elif cara == "Cari daerah":
        q = st.text_input("Nama kota atau kecamatan", placeholder="Cirebon")
        if q:
            try:
                hasil = api("https://geocoding-api.open-meteo.com/v1/search", name=q, count=5,
                            language="id").get("results", [])
                if hasil:
                    g = st.selectbox("Pilih", hasil, format_func=lambda h: ", ".join(
                        filter(None, [h["name"], h.get("admin1"), h.get("country")])))
                    lat, lon = g["latitude"], g["longitude"]
                else:
                    st.warning("Daerah tidak ditemukan.")
            except requests.RequestException:
                st.error("Pencarian gagal, coba lagi.")
    else:
        lat = st.number_input("Lintang", -90.0, 90.0, value=None, format="%.4f")
        lon = st.number_input("Bujur", -180.0, 180.0, value=None, format="%.4f")
    if lat is not None and lon is not None:
        st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=9, height=200)
    ph = st.number_input("pH tanah", 3.0, 10.0, value=None, step=0.1)
    hari = st.select_slider("Periode cuaca (hari)", [30, 90, 180, 365], value=90)

siap = lat is not None and lon is not None
t1, t2, t3, t4 = st.tabs(["🌾 Rekomendasi", "🌦️ Cuaca 7 hari", "🎛️ Simulasi", "🤖 Tentang model"])

with t1:
    if not siap or ph is None:
        st.info("Isi lokasi dan pH tanah di panel samping.")
    else:
        kunci = (round(lat, 3), round(lon, 3), hari)
        if st.button("Cari rekomendasi", type="primary"):
            st.session_state["kunci"] = kunci
        if st.session_state.get("kunci") == kunci:
            try:
                c = ambil_cuaca(round(lat, 3), round(lon, 3), hari)
            except (requests.RequestException, KeyError, ValueError):
                st.error("Data cuaca gagal diambil. Coba lagi sebentar.")
            else:
                a, b, d = st.columns(3)
                a.metric("Suhu rata-rata", f"{c['temperature']:.1f} °C")
                b.metric("Kelembapan", f"{c['humidity']:.0f}%")
                d.metric("Hujan per 30 hari", f"{c['rainfall']:.0f} mm")
                hujan = c["rainfall"]
                st.success("Kondisi: " + ("cenderung kering, siapkan pengairan." if hujan < 60 else
                                         "sangat basah, periksa drainase." if hujan > 250 else "curah hujan sedang."))
                skor = rekomendasi({**c, "ph": ph})
                st.download_button("⬇️ Unduh hasil (CSV)", pd.DataFrame(
                    {"tanaman": [NAMA.get(t, t) for t in skor.index], "skor_model": skor.values.round(3)}
                ).to_csv(index=False), "agroclima.csv", "text/csv")
                st.caption("Skor model bukan peluang panen. N, P, K, jenis tanah, irigasi, dan harga tidak "
                           "diperhitungkan. Data cuaca: Open-Meteo.com.")
                st.divider()
                analisis(muat_model(), {**c, "ph": ph}, skor.index, NAMA)

with t2:
    if not siap:
        st.info("Pilih lokasi dulu.")
    else:
        try:
            f = prakiraan(round(lat, 3), round(lon, 3))
            st.line_chart(f[["Suhu maks (°C)", "Suhu min (°C)"]], color=["#14532D", "#6FCF97"])
            st.bar_chart(f["Hujan (mm)"], color="#22A65A")
        except (requests.RequestException, KeyError, ValueError):
            st.error("Prakiraan gagal diambil.")

with t3:
    st.write("Coba-coba kondisi, misalnya kalau kemarau panjang atau hujan lebat.")
    a, b = st.columns(2)
    sim = {"temperature": a.slider("Suhu (°C)", 10.0, 40.0, 27.0),
           "humidity": a.slider("Kelembapan (%)", 20, 100, 80),
           "rainfall": b.slider("Hujan per 30 hari (mm)", 20, 300, 150),
           "ph": b.slider("pH", 3.5, 9.5, 6.0)}
    rekomendasi(sim)

with t4:
    a, b, c = st.columns(3)
    a.metric("Algoritma", "Random Forest")
    b.metric("Akurasi data uji", "96,4%")
    c.metric("Data", "2.200 baris")
    st.bar_chart(pd.Series(muat_model().feature_importances_,
                           index=["Suhu", "Kelembapan", "pH", "Hujan"], name="Pengaruh"), color="#1B7A43")
    st.caption("Akurasi diukur pada dataset publik, bukan pada lahan di Indonesia.")
