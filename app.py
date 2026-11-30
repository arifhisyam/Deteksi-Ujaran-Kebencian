"""Demo web (Gradio) untuk deteksi ujaran kebencian berbahasa Indonesia.

Jalankan lokal:   python app.py
Di Hugging Face Spaces: file ini otomatis dikenali sebagai aplikasi utama.
"""
import gradio as gr

from src.predict import load_predictor

predictor = load_predictor()

CONTOH = [
    "Selamat pagi semuanya, semoga hari ini menyenangkan!",
    "Pelayanan publik di daerah kita masih perlu banyak perbaikan.",
    "Dasar bodoh, kamu memang tidak berguna.",
]

DESKRIPSI = f"""
Masukkan teks berbahasa Indonesia (mis. tweet) dan model akan memperkirakan
apakah teks tersebut mengandung **ujaran kebencian**.

Model aktif: **{predictor.name}**

⚠️ Ini proyek pembelajaran. Model bisa salah (terutama pada sarkasme, konteks,
dan bahasa daerah) dan **tidak boleh dipakai sebagai satu-satunya dasar moderasi**.
Data latih: Ibrohim & Budi (2019), tweet berbahasa Indonesia.
"""


def analisis(teks: str):
    if not teks or not teks.strip():
        return {}
    p = predictor.predict_proba(teks)
    return {"Ujaran kebencian": p, "Bukan ujaran kebencian": 1 - p}


demo = gr.Interface(
    fn=analisis,
    inputs=gr.Textbox(lines=4, label="Teks", placeholder="Ketik atau tempel teks di sini..."),
    outputs=gr.Label(num_top_classes=2, label="Hasil prediksi"),
    examples=CONTOH,
    title="Deteksi Ujaran Kebencian Bahasa Indonesia",
    description=DESKRIPSI,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
