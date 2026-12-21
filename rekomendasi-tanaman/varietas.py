"""Contoh varietas. Cek ketersediaan benih dan kecocokan lokal ke penyuluh (PPL)."""

# Tanaman di dataset yang tidak umum dibudidayakan di Indonesia
TIDAK_UMUM = ["chickpea", "lentil", "mothbeans", "blackgram", "pigeonpeas", "jute", "apple"]

VARIETAS = {
    "rice": [("Inpari 32 HDB", "sawah irigasi, tahan hawar daun bakteri"),
             ("Inpari 42 Agritan GSR", "sawah irigasi"),
             ("Inpago 12 Agritan", "padi gogo untuk lahan kering")],
    "maize": [("Nasa 29", "jagung hibrida"), ("JH 37", "jagung hibrida"), ("JH 45", "jagung hibrida")],
    "mungbean": [("Vima 1", "umur genjah, sekitar 57 hari"), ("Vima 2", "umur genjah")],
}
