"""Dashboard deteksi dan klasifikasi kematangan TBS kelapa sawit (YOLO).
Memenuhi kebutuhan fungsional F-01 sampai F-06 (Tabel 3.9) dan mencatat
waktu total untuk kriteria K7 (unggah + inferensi + penggambaran hasil)."""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

MODEL_PATH = Path(__file__).parent / "model_terbaik.pt"
MAX_MB = 10
BATAS_K7_DETIK = 10.0
URUTAN_KELAS = ["Decayed", "Fully Ripe", "Immature", "Over Ripe", "Partially Ripe"]

st.set_page_config(page_title="Deteksi Kematangan TBS", page_icon="🌴", layout="wide")


@st.cache_resource(show_spinner="Memuat model (hanya sekali)...")
def muat_model():
    from ultralytics import YOLO
    return YOLO(str(MODEL_PATH))


def validasi(berkas):
    """F-06: kembalikan (gambar PIL, pesan_error)."""
    if berkas.size > MAX_MB * 1024 * 1024:
        return None, f"Ukuran berkas {berkas.size / 1e6:.1f} MB melebihi batas {MAX_MB} MB."
    try:
        img = Image.open(io.BytesIO(berkas.getvalue()))
        img.load()
        return img.convert("RGB"), None
    except (UnidentifiedImageError, OSError):
        return None, "Berkas bukan citra yang valid. Unggah JPG, JPEG, atau PNG."


# ---------------- Sidebar: F-01 dan F-02 ----------------
st.sidebar.header("Parameter")
berkas = st.sidebar.file_uploader("Unggah citra TBS (JPG/JPEG/PNG, maks. 10 MB)",
                                  type=["jpg", "jpeg", "png"])           # F-01
conf = st.sidebar.slider("Ambang confidence", 0.05, 0.95, 0.25, 0.05)     # F-02
iou = st.sidebar.slider("Ambang IoU (NMS)", 0.10, 0.95, 0.70, 0.05)       # F-02
tta = st.sidebar.checkbox("Aktifkan TTA (Test-Time Augmentation)", value=False)  # F-02
jalan = st.sidebar.button("Jalankan deteksi", type="primary", use_container_width=True)

st.title("Deteksi dan Klasifikasi Tingkat Kematangan TBS Kelapa Sawit")
st.caption("Model: YOLO26s terbaik hasil cross validation (model_terbaik.pt)")

if not MODEL_PATH.exists():
    st.error("Berkas model_terbaik.pt tidak ditemukan di folder aplikasi.")
    st.stop()

if berkas is None:
    st.info("Unggah citra TBS di panel kiri, atur parameter, lalu tekan **Jalankan deteksi**.")
    st.stop()

img, galat = validasi(berkas)
if galat:                                                                  # F-06
    st.error(galat)
    st.stop()

if not jalan:
    st.image(img, caption="Citra yang diunggah", use_container_width=True)
    st.stop()

# ---------------- F-03: jalankan deteksi ----------------
t0 = time.perf_counter()  # K7 mencakup validasi/pembacaan citra, inferensi, dan penggambaran
model = muat_model()
t_inf0 = time.perf_counter()
hasil = model.predict(np.array(img), imgsz=640, conf=conf, iou=iou,
                      augment=tta, device="cpu", verbose=False)[0]
t_inf = time.perf_counter() - t_inf0
anotasi = Image.fromarray(hasil.plot()[..., ::-1])
t_total = time.perf_counter() - t0

kotak = hasil.boxes
if kotak is None or len(kotak) == 0:                                       # F-06
    st.image(img, caption="Citra yang diunggah", use_container_width=True)
    st.warning("Tidak ada objek terdeteksi. Coba turunkan ambang confidence.")
    st.stop()

nama = [model.names[int(c)] for c in kotak.cls.cpu().numpy()]
skor = kotak.conf.cpu().numpy()
xyxy = kotak.xyxy.cpu().numpy()
detail = pd.DataFrame({
    "No": np.arange(1, len(nama) + 1),
    "Kelas": nama,
    "Confidence": np.round(skor, 4),
    "x1": xyxy[:, 0].round(1), "y1": xyxy[:, 1].round(1),
    "x2": xyxy[:, 2].round(1), "y2": xyxy[:, 3].round(1),
})
per_kelas = (detail["Kelas"].value_counts()
             .reindex(URUTAN_KELAS, fill_value=0).rename("Jumlah").reset_index())
per_kelas.columns = ["Kelas", "Jumlah"]

# ---------------- F-04: ringkasan ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total tandan", len(detail))
k2.metric("Rata-rata confidence", f"{skor.mean():.3f}")
k3.metric("Waktu inferensi", f"{t_inf:.3f} s")
k4.metric("Waktu total (K7)", f"{t_total:.3f} s",
          delta="≤ 10 s: terpenuhi" if t_total <= BATAS_K7_DETIK else "> 10 s: tidak terpenuhi",
          delta_color="normal" if t_total <= BATAS_K7_DETIK else "inverse")

kiri, kanan = st.columns([3, 2])
with kiri:
    st.image(anotasi, caption="Hasil deteksi", use_container_width=True)
with kanan:
    st.subheader("Distribusi kelas")
    st.bar_chart(per_kelas.set_index("Kelas"))
    st.dataframe(per_kelas, hide_index=True, use_container_width=True)

# ---------------- F-05: detail dan unduhan ----------------
st.subheader("Detail deteksi")
st.dataframe(detail, hide_index=True, use_container_width=True)
buf = io.BytesIO()
anotasi.save(buf, format="PNG")
d1, d2 = st.columns(2)
d1.download_button("Unduh tabel (CSV)", detail.to_csv(index=False).encode("utf-8"),
                   "hasil_deteksi.csv", "text/csv", use_container_width=True)
d2.download_button("Unduh citra beranotasi (PNG)", buf.getvalue(),
                   "hasil_deteksi.png", "image/png", use_container_width=True)
