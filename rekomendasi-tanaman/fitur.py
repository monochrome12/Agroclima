"""Fitur tambahan: hitungan sederhana di atas model dan data latih yang sudah ada."""
import pandas as pd
import streamlit as st

from train import FITUR, muat_data

LABEL = {"temperature": "Suhu (°C)", "humidity": "Kelembapan (%)", "ph": "pH tanah",
         "rainfall": "Hujan per 30 hari (mm)"}
# (perubahan suhu, perubahan kelembapan, pengali hujan): angka skenario hanyalah asumsi
SKENARIO = {"Sekarang": (0, 0, 1.0), "Kemarau panjang": (1, -10, 0.6),
            "Musim sangat basah": (-0.5, 5, 1.4), "Lebih panas 2 °C": (2, 0, 1.0)}


def analisis(model, nilai, tanaman, nama):
    X, y = muat_data()
    st.subheader("Analisis lanjutan")
    t = st.selectbox("Tanaman yang dianalisis", list(tanaman), format_func=lambda k: nama.get(k, k))
    d = X[y == t]

    st.markdown("**Kecocokan kondisi**")
    baris = []
    for f in FITUR:
        bawah, atas = d[f].quantile([0.1, 0.9])
        v = nilai[f]
        baris.append({"Parameter": LABEL[f], "Lahan Anda": f"{v:.1f}",
                      "Rentang umum di data": f"{bawah:.1f} – {atas:.1f}",
                      "Status": "✅ Sesuai" if bawah <= v <= atas else "⬇️ Kurang" if v < bawah else "⬆️ Berlebih"})
    cocok = sum(b["Status"].startswith("✅") for b in baris)
    st.progress(cocok / len(FITUR), text=f"{cocok} dari {len(FITUR)} parameter sesuai")
    st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")

    st.markdown("**Perkiraan air per 30 hari**")
    luas = st.number_input("Luas lahan (m²)", 1, 1_000_000, 1000, step=100)
    acuan, hujan = d["rainfall"].median(), nilai["rainfall"]
    # 1 mm hujan pada 1 m² = 1 liter
    butuh, turun = acuan * luas / 1000, hujan * luas / 1000
    a, b, c = st.columns(3)
    a.metric("Air acuan", f"{butuh:,.1f} m³")
    b.metric("Air dari hujan", f"{turun:,.1f} m³")
    c.metric("Perlu ditambah" if butuh > turun else "Kelebihan hujan", f"{abs(butuh - turun):,.1f} m³")
    st.caption("Hitungan kasar. Acuan = median hujan tanaman ini di data latih. "
               "Belum memperhitungkan penguapan, jenis tanah, dan fase tumbuh.")

    st.markdown("**Uji ketahanan iklim**")
    uji = pd.DataFrame([{"temperature": nilai["temperature"] + s,
                         "humidity": min(100, max(0, nilai["humidity"] + h)),
                         "ph": nilai["ph"], "rainfall": nilai["rainfall"] * r}
                        for s, h, r in SKENARIO.values()])[FITUR]
    skor = pd.DataFrame(model.predict_proba(uji) * 100, index=list(SKENARIO), columns=model.classes_)
    st.bar_chart(skor[list(tanaman)].rename(columns=nama), stack=False, y_label="Skor model (%)")
    st.caption(f"Skor terendah {nama.get(t, t)}: {skor[t].min():.0f}% pada skenario "
               f"“{skor[t].idxmin()}”.")
