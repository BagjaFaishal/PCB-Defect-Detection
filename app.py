"""PCB Defect Detection — Streamlit inspection prototype."""

import hashlib
from pathlib import Path
from threading import Lock

import pandas as pd
import streamlit as st
import torch
from ultralytics import YOLO

from utils.batch_ui import render_batch
from utils.sliced_ui import render_sliced
from utils.report_ui import show_ambiguity
from utils.reporting import ReportEntry, build_report
from utils.detection import decode_image, image_png, inspect_image, report_csv

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"

st.set_page_config(
    page_title="PCB Vision | Defect Inspection",
    page_icon="🔬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 4rem; padding-bottom: 3rem; max-width: 1400px;}
    div[data-testid="stMetric"] {
      border: 1px solid rgba(125, 140, 160, .25);
      padding: 1rem; border-radius: 12px;
      background: rgba(125, 140, 160, .06);
    }
    .pcb-eyebrow {font-size: .76rem; font-weight: 700; color: #42cfac;
      letter-spacing: .15em; margin-bottom: .20rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path: str, version: int):
    # The version invalidates the cached model if the checkpoint changes.
    # A lock serializes access to the shared YOLO instance.
    return YOLO(path), Lock()


st.markdown('<div class="pcb-eyebrow">COMPUTER VISION · QUALITY INSPECTION</div>',
            unsafe_allow_html=True)
st.title("PCB Vision — Defect Detection")
st.caption("YOLO11s · PCB-IND · Inspection prototype V4")

if not MODEL_PATH.is_file():
    st.error(f"Model tidak ditemukan. Letakkan best.pt di {MODEL_PATH}")
    st.stop()

gpu_available = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if gpu_available else "CUDA tidak tersedia"

with st.sidebar:
    st.header("Konfigurasi inspeksi")
    st.success("Model best.pt ditemukan")
    st.caption(f"Hardware: {gpu_name}")
    choices = ["GPU / CUDA", "CPU"] if gpu_available else ["CPU"]
    selected = st.radio("Perangkat inferensi", choices)
    device = 0 if selected == "GPU / CUDA" else "cpu"
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU threshold (NMS)", 0.10, 0.90, 0.70, 0.05,
                    help="Mengendalikan penghapusan bounding box yang bertumpukan.")
    label_choice = st.radio("Tampilan anotasi",
                            ["ID ringkas (disarankan)", "Nama kelas + confidence"])
    label_mode = "compact" if label_choice.startswith("ID") else "full"
    st.caption("ID ringkas mengurangi label yang bertumpuk. Lihat kelas dan confidence pada tabel.")
    st.markdown("---")
    st.caption("Input model: 640 × 640 · 8 kelas cacat PCB")
    st.info("Model dilatih pada potongan PCB 300 × 300 piksel. Foto PCB utuh "
            "memerlukan pengujian tambahan atau inferensi berbasis tiling.")

inspection_tab, batch_tab, sliced_tab, model_tab = st.tabs([
    "🔍 Inspeksi PCB", "🗂 Batch inspection", "🧩 Sliced inference", "📊 Performa model"
])

with inspection_tab:
    st.subheader("1. Unggah gambar PCB")
    uploaded = st.file_uploader("Pilih gambar JPG, PNG, atau WEBP",
                                type=["jpg", "jpeg", "png", "webp"])

    if uploaded is None:
        st.info("Unggah satu gambar PCB untuk memulai inspeksi.")
    else:
        raw = uploaded.getvalue()

        try:
            original = decode_image(raw)
        except (OSError, ValueError) as exc:
            st.error(f"Gambar tidak dapat dibaca: {exc}")
            st.stop()

        st.caption(f"{uploaded.name} · {original.width} × {original.height} px")
        if max(original.size) > 640:
            st.warning("Gambar beresolusi tinggi akan di-resize saat inferensi standar. "
                       "Cacat yang sangat kecil mungkin kehilangan detail.")

        model_version = MODEL_PATH.stat().st_mtime_ns
        signature = (
            uploaded.name, hashlib.sha256(raw).hexdigest(),
            confidence, iou, device, label_mode, model_version,
        )

        if st.button("Jalankan inspeksi", type="primary", width="stretch"):
            # Remove stale output before trying a new inspection.
            st.session_state.pop("pcb_inspection", None)
            try:
                with st.spinner("Memproses gambar dengan YOLO11s..."):
                    model, model_lock = load_model(str(MODEL_PATH), model_version)
                    with model_lock:
                        inspection = inspect_image(model, original, confidence, iou, device, label_mode=label_mode)
                st.session_state["pcb_inspection"] = (signature, inspection)
            except Exception as exc:
                st.error(f"Inferensi gagal: {exc}")
                if device == 0:
                    st.info("Jika CUDA gagal, pilih CPU dan ulangi inspeksi.")

        saved = st.session_state.get("pcb_inspection")
        if saved is None or saved[0] != signature:
            st.image(original, caption="Gambar asli", width="stretch")
            st.caption("Klik Jalankan inspeksi untuk memproses gambar dengan konfigurasi aktif.")
        else:
            inspection = saved[1]
            detections = inspection.detections
            total = len(detections)
            class_count = detections["Kelas"].nunique()
            avg_conf = detections["Confidence (%)"].mean() if total else None

            st.subheader("2. Hasil inspeksi")
            cols = st.columns(4)
            cols[0].metric("Objek terdeteksi", total)
            cols[1].metric("Jenis cacat", class_count)
            cols[2].metric("Rata-rata confidence",
                           f"{avg_conf:.1f}%" if avg_conf is not None else "—")
            cols[3].metric("Waktu inferensi", f"{inspection.inference_ms:.1f} ms")

            if total:
                st.warning(f"Model menemukan {total} kandidat cacat. "
                           "Hasil tetap memerlukan verifikasi visual.")
            else:
                st.info("Tidak ada cacat terdeteksi pada threshold ini. "
                        "Hal ini bukan jaminan bahwa PCB bebas cacat.")

            left, right = st.columns(2)
            with left:
                st.image(inspection.original, caption="Gambar asli", width="stretch")
            with right:
                st.image(inspection.annotated, caption="Hasil deteksi YOLO11s",
                         width="stretch")

            st.caption("ID pada gambar sesuai dengan ID deteksi pada tabel di bawah.")
            st.caption(f"Waktu proses total: {inspection.elapsed_ms:.1f} ms · "
                       f"Confidence ≥ {confidence:.2f} · NMS IoU {iou:.2f}")

            st.subheader("3. Ringkasan deteksi")
            if total:
                count_data = (detections["Kelas"].value_counts()
                              .rename_axis("Kelas").reset_index(name="Jumlah"))
                st.bar_chart(count_data, x="Kelas", y="Jumlah")
            else:
                st.caption("Tidak tersedia distribusi kelas karena tidak ada deteksi.")
            st.dataframe(detections, width="stretch", hide_index=True)

            show_ambiguity(detections)
            st.subheader("4. Ekspor hasil")
            stem = Path(uploaded.name).stem
            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button("Unduh gambar hasil (PNG)",
                                   image_png(inspection.annotated),
                                   file_name=f"{stem}_detected.png",
                                   mime="image/png", width="stretch")
            with dl2:
                st.download_button("Unduh laporan (CSV)",
                                   report_csv(inspection),
                                   file_name=f"{stem}_inspection.csv",
                                   mime="text/csv", width="stretch")
            with dl3:
                report = build_report(
                    "Single image inspection", "Direct inference",
                    [ReportEntry(uploaded.name, inspection)],
                    {"Model":"YOLO11s / best.pt", "Image size":640,
                     "Confidence":confidence, "NMS IoU":iou, "Device":selected},
                )
                st.download_button("Laporan HTML siap cetak", report,
                                   file_name=f"{stem}_inspection.html",
                                   mime="text/html", width="stretch", key="single_html")
            st.caption("Buka laporan HTML di browser → Ctrl+P → Save as PDF bila diperlukan.")

with batch_tab:
    render_batch(MODEL_PATH, load_model, confidence, iou, device, label_mode)

with sliced_tab:
    render_sliced(MODEL_PATH, load_model, confidence, iou, device, label_mode)

with model_tab:
    st.subheader("Evaluasi baseline: YOLO11s")
    st.caption("Metrik ini dicatat dari eksperimen PCB-IND di Google Colab, "
               "bukan pengukuran ulang gambar yang diunggah.")
    for col, (label, value) in zip(st.columns(4), [
        ("Test precision", "74.62%"), ("Test recall", "67.25%"),
        ("Test mAP50", "72.41%"), ("Test mAP50-95", "52.48%"),
    ]):
        col.metric(label, value)

    comparison = pd.DataFrame({
        "Metrik": ["Precision", "Recall", "mAP50", "mAP50-95"],
        "Validation (%)": [82.90, 76.60, 84.30, 62.20],
        "Test (%)": [74.62, 67.25, 72.41, 52.48],
    })
    st.bar_chart(comparison, x="Metrik", y=["Validation (%)", "Test (%)"])
    st.dataframe(comparison, width="stretch", hide_index=True)

    st.markdown("#### Test set: mAP50 per kelas")
    class_metrics = pd.DataFrame({
        "Kelas": ["mouse_bite", "missing_copper", "scratch", "spurious_copper",
                  "copper_burr", "stain", "short", "open"],
        "mAP50 (%)": [76.0, 89.0, 84.4, 63.6, 89.8, 48.4, 86.3, 41.8],
    })
    st.bar_chart(class_metrics, x="Kelas", y="mAP50 (%)")
    st.markdown("#### Dataset dan keterbatasan")
    st.write("PCB-IND: 4.789 gambar (3.833 train, 478 validation, 478 test). "
             "Model dilatih 60 epoch pada Tesla T4 dengan imgsz 640.")
    st.warning("Kelas open dan stain masih memiliki performa relatif rendah. "
               "Aplikasi ini adalah prototype akademik, bukan alat inspeksi "
               "industri yang telah divalidasi.")
