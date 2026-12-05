"""Streamlit multi-image inspection panel."""

import hashlib

import streamlit as st

from utils.reporting import ReportEntry, build_report
from utils.report_ui import show_ambiguity

from utils.batch import (
    MAX_FILES, MAX_TOTAL_BYTES, batch_archive, batch_tables, csv_bytes, inspect_batch,
)


def render_batch(model_path, load_model, confidence, iou, device, label_mode):
    st.subheader("Inspeksi beberapa gambar")
    st.caption("Proses berurutan agar penggunaan VRAM stabil. "
               "Maksimal 20 gambar, 100 MB total, dan 30 megapiksel gabungan.")
    uploaded = st.file_uploader(
        "Pilih beberapa gambar PCB",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_upload",
    )
    if not uploaded:
        st.info("Unggah beberapa gambar untuk memulai batch inspection.")
        return
    if len(uploaded) > MAX_FILES:
        st.warning(f"Pilih maksimal {MAX_FILES} gambar.")
        return
    files = [(f.name, f.getvalue()) for f in uploaded]
    if sum(len(raw) for _, raw in files) > MAX_TOTAL_BYTES:
        st.warning("Ukuran total file lebih dari 100 MB. Kurangi jumlah gambar.")
        return
    version = model_path.stat().st_mtime_ns
    signature = (
        tuple((name, hashlib.sha256(raw).hexdigest()) for name, raw in files),
        confidence, iou, device, label_mode, version,
    )
    st.caption(f"{len(files)} gambar siap diperiksa.")
    if st.button("Jalankan batch inspection", type="primary",
                 width="stretch", key="batch_run"):
        st.session_state.pop("pcb_batch", None)
        bar = st.progress(0, text="Memuat model...")
        try:
            model, lock = load_model(str(model_path), version)
            with lock:
                items = inspect_batch(
                    model, files, confidence, iou, device, label_mode,
                    progress=lambda i, total: bar.progress(
                        i / total, text=f"Memproses {i} dari {total} gambar"
                    ),
                )
            summary, details = batch_tables(items)
            archive = batch_archive(items, confidence, iou, device)
            st.session_state["pcb_batch"] = (signature, items, summary, details, archive)
            bar.empty()
        except Exception as exc:
            bar.empty()
            st.error(f"Batch gagal: {exc}")
    saved = st.session_state.get("pcb_batch")
    if saved is None or saved[0] != signature:
        st.info("Jalankan batch untuk konfigurasi dan gambar yang aktif.")
        return

    _, items, summary, details, archive = saved
    successes = [item for item in items if item.inspection is not None]
    cols = st.columns(4)
    cols[0].metric("Gambar diproses", len(successes))
    cols[1].metric("Total kandidat cacat", len(details))
    cols[2].metric("Jenis cacat", details["Kelas"].nunique())
    cols[3].metric("Gagal dibaca/diproses", len(items) - len(successes))
    if not successes:
        st.error("Tidak ada gambar yang berhasil diproses. Lihat kolom Error.")
    else:
        st.caption("Tidak adanya deteksi bukan jaminan PCB bebas cacat.")
    st.markdown("#### Ringkasan per gambar")
    st.dataframe(summary, hide_index=True, width="stretch")
    if not details.empty:
        counts = details["Kelas"].value_counts().rename_axis("Kelas").reset_index(name="Jumlah")
        st.bar_chart(counts, x="Kelas", y="Jumlah")
    st.markdown("#### Detail seluruh bounding box")
    st.dataframe(details, hide_index=True, width="stretch")
    if successes:
        selected_id = st.selectbox(
            "Preview hasil per gambar",
            options=[item.image_id for item in successes],
            format_func=lambda image_id: next(
                f"{item.image_id}. {item.filename}" for item in successes
                if item.image_id == image_id
            ),
            key="batch_preview_index",
        )
        selected = next(item for item in successes if item.image_id == selected_id)
        left, right = st.columns(2)
        with left:
            st.image(selected.inspection.original, caption="Gambar asli", width="stretch")
        with right:
            st.image(selected.inspection.annotated, caption="Hasil deteksi", width="stretch")
        st.caption("ID pada gambar mengikuti kolom ID dalam tabel.")
        st.dataframe(selected.inspection.detections, hide_index=True, width="stretch")
        show_ambiguity(selected.inspection.detections)
    outputs = st.columns(4)
    outputs[0].download_button(
        "Ringkasan CSV", csv_bytes(summary), file_name="batch_summary.csv",
        mime="text/csv", width="stretch", key="batch_summary_csv",
    )
    outputs[1].download_button(
        "Detail deteksi CSV", csv_bytes(details), file_name="batch_detections.csv",
        mime="text/csv", width="stretch", key="batch_detail_csv",
    )
    outputs[2].download_button(
        "Semua hasil (ZIP)", archive, file_name="pcb_batch_results.zip",
        mime="application/zip", width="stretch", key="batch_export_zip",
    )

    report = build_report(
        "Batch inspection", "Sequential direct inference",
        [ReportEntry(item.filename,item.inspection,item.error) for item in items],
        {"Model":"YOLO11s / best.pt", "Image size":640, "Confidence":confidence,
         "NMS IoU":iou, "Device":device},
        summary=summary,
    )
    outputs[3].download_button(
        "Laporan HTML", report, file_name="batch_inspection_report.html",
        mime="text/html", width="stretch", key="batch_printable_html",
    )
    st.caption("Laporan HTML dapat dibuka secara offline dan disimpan menjadi PDF.")
