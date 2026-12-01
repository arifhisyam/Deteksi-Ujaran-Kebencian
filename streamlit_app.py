"""Demo web (Streamlit) untuk deteksi ujaran kebencian berbahasa Indonesia.

Jalankan lokal:      streamlit run streamlit_app.py
Deploy gratis:       Streamlit Community Cloud (share.streamlit.io), file utama = streamlit_app.py
"""
import streamlit as st

from src.predict import load_predictor

st.set_page_config(page_title="Deteksi Ujaran Kebencian ID", page_icon="🛡️")

CONTOH = [
    "Selamat pagi semuanya, semoga hari ini menyenangkan!",
    "Pelayanan publik di daerah kita masih perlu banyak perbaikan.",
    "Dasar bodoh, kamu memang tidak berguna.",
]


@st.cache_resource(show_spinner="Memuat model...")
def get_predictor():
    # Dimuat sekali lalu disimpan di memori, supaya tidak dimuat ulang tiap interaksi.
    return load_predictor()


predictor = get_predictor()

st.title("Deteksi Ujaran Kebencian Bahasa Indonesia")
st.write(
    "Masukkan teks berbahasa Indonesia (mis. tweet) dan model akan memperkirakan "
    "apakah teks tersebut mengandung **ujaran kebencian**."
)
st.caption(f"Model aktif: **{predictor.name}**")

# Tombol contoh mengisi kotak teks lewat session_state
if "teks" not in st.session_state:
    st.session_state["teks"] = ""

st.write("Coba contoh:")
kolom = st.columns(len(CONTOH))
for i, (k, contoh) in enumerate(zip(kolom, CONTOH)):
    if k.button(f"Contoh {i + 1}", key=f"contoh_{i}", use_container_width=True):
        st.session_state["teks"] = contoh

teks = st.text_area("Teks", key="teks", height=120, placeholder="Ketik atau tempel teks di sini...")

if st.button("Analisis", type="primary"):
    if not teks.strip():
        st.warning("Isi teks terlebih dahulu.")
    else:
        p = predictor.predict_proba(teks)
        label = "Ujaran kebencian" if p >= 0.5 else "Bukan ujaran kebencian"
        st.subheader(label)
        st.progress(p, text=f"Probabilitas ujaran kebencian: {p:.1%}")

st.divider()
st.caption(
    "⚠️ Ini proyek pembelajaran. Model bisa salah (terutama pada sarkasme, konteks, dan bahasa "
    "daerah) dan **tidak boleh dipakai sebagai satu-satunya dasar moderasi**. "
    "Data latih: Ibrohim & Budi (2019), tweet berbahasa Indonesia."
)
