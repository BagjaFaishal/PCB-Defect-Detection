"""Streamlit UI for full-board sliced inference."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import streamlit as st

from utils.report_ui import show_ambiguity
from utils.reporting import ReportEntry, build_report
from utils.detection import decode_image, image_png, inspect_image, report_csv
from utils.sliced import inspect_sliced, plan_tiles, tile_grid_preview


def _export_bundle(sliced, direct, config):
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("sliced_result.png", image_png(sliced.inspection.annotated))
        archive.writestr("sliced_detections.csv", report_csv(sliced.inspection))
        archive.writestr("tile_grid.png", image_png(tile_grid_preview(
            sliced.inspection.original, sliced.tiles
        )))
        archive.writestr("configuration.txt", config)
        if direct is not None:
            archive.writestr("direct_result.png", image_png(direct.annotated))
            archive.writestr("direct_detections.csv", report_csv(direct))
    return buffer.getvalue()


def render_sliced(model_path, load_model, confidence, local_iou, device, label_mode):
    st.subheader("Sliced inference — full PCB inspection")
    st.caption("Gambar asli dipotong menjadi tile yang overlap. Setiap tile diproses "
               "oleh YOLO11s, lalu koordinat dikembalikan ke gambar asli dan "
               "prediksi bertumpuk pada kelas yang sama disaring menggunakan global NMS.")
    cols = st.columns(3)
    tile_size = cols[0].selectbox("Tile size (px)", [256,300,384,512,640,768,1024],
                                  index=1, key="slice_size",
                                  help="300 px mendekati resolusi potongan training PCB-IND.")
    overlap = cols[1].slider("Overlap antar-tile", 0.10, 0.50, 0.25, 0.05,
                             key="slice_overlap")
    merge_iou = cols[2].slider("Global NMS IoU", 0.20, 0.80, 0.50, 0.05,
                               key="slice_merge",
                               help="NMS kedua untuk menyaring deteksi bertumpuk antar-tile.")
    compare = st.checkbox("Bandingkan dengan inferensi standar", value=True,
                          key="slice_compare")
    uploaded = st.file_uploader(
        "Upload foto PCB beresolusi tinggi", type=["jpg","jpeg","png","webp"],
        key="slice_upload"
    )
    if uploaded is None:
        st.info("Gunakan foto PCB utuh bila tersedia. Gambar potongan 300 × 300 tetap "
                "dapat digunakan untuk menguji fungsi, tetapi hanya menghasilkan satu tile.")
        return
    raw = uploaded.getvalue()
    try:
        image = decode_image(raw)
        tiles = plan_tiles(image.width, image.height, tile_size, overlap)
    except Exception as exc:
        st.error(f"Gambar/grid tidak dapat diproses: {exc}")
        return
    st.caption(f"{uploaded.name} · {image.width} × {image.height} px · {len(tiles)} tile")
    if len(tiles) == 1:
        st.info("Gambar cukup kecil untuk satu tile. Sliced inference tidak meningkatkan "
                "resolusi atau menambah detail yang tidak ada pada sumber.")
    with st.expander("Preview grid tile", expanded=False):
        st.image(tile_grid_preview(image, tiles), width="stretch")
        st.caption("Garis hijau menunjukkan batas tile; potongan aktual tetap menggunakan piksel gambar asli.")

    version = model_path.stat().st_mtime_ns
    signature = (uploaded.name, hashlib.sha256(raw).hexdigest(), tile_size,
                 overlap, merge_iou, confidence, local_iou, device, label_mode, compare, version)
    if st.button("Jalankan sliced inference", type="primary", width="stretch", key="slice_run"):
        st.session_state.pop("pcb_sliced", None)
        progress = st.progress(0, text="Memuat model...")
        try:
            model, lock = load_model(str(model_path), version)
            with lock:
                direct = None
                if compare:
                    progress.progress(0, text="Menjalankan inferensi standar...")
                    direct = inspect_image(model, image, confidence, local_iou, device,
                                           label_mode=label_mode)
                sliced = inspect_sliced(
                    model, image, confidence, local_iou, device, tile_size,
                    overlap, merge_iou, label_mode,
                    progress=lambda i, total: progress.progress(
                        i/total, text=f"Memproses tile {i} dari {total}"
                    ),
                )
            cfg = (f"model=best.pt\nimgsz=640\nsource={uploaded.name}\n"
                   f"tile_size={tile_size}\noverlap={overlap}\n"
                   f"tile_count={len(sliced.tiles)}\nconfidence={confidence}\n"
                   f"local_iou={local_iou}\nglobal_nms_iou={merge_iou}\n"
                   f"device={device}\nraw_candidates={sliced.raw_count}\n"
                   f"suppressed={sliced.suppressed_count}\n")
            archive = _export_bundle(sliced, direct, cfg)
            st.session_state["pcb_sliced"] = (signature, sliced, direct, archive)
            progress.empty()
        except Exception as exc:
            progress.empty()
            st.error(f"Sliced inference gagal: {exc}")
            if device == 0:
                st.info("Kurangi tile count atau coba perangkat CPU jika terjadi kendala GPU.")

    saved = st.session_state.get("pcb_sliced")
    if saved is None or saved[0] != signature:
        st.caption("Jalankan inspeksi untuk gambar dan konfigurasi yang aktif.")
        return

    _, sliced, direct, archive = saved
    inspection = sliced.inspection
    df = inspection.detections
    kpi = st.columns(4)
    kpi[0].metric("Tile diproses", len(sliced.tiles))
    kpi[1].metric("Kandidat sebelum NMS", sliced.raw_count)
    kpi[2].metric("Hasil setelah NMS", len(df))
    kpi[3].metric("Kandidat tersaring", sliced.suppressed_count)
    st.caption(f"Total inferensi tile: {inspection.inference_ms:.1f} ms · "
               f"Waktu proses sliced: {inspection.elapsed_ms:.1f} ms")
    st.info("NMS menyaring box yang bertumpuk pada kelas yang sama. "
            "Ini tidak menjamin seluruh deteksi duplikat hilang, khususnya jika "
            "cacat terpotong di batas tile atau kelas hasil prediksi berbeda.")

    comparison = None
    if direct is not None:
        st.markdown("#### Perbandingan direct vs sliced")
        comparison = pd.DataFrame([
            {"Metode": "Direct", "Kandidat cacat": len(direct.detections),
             "Waktu inferensi (ms)": round(direct.inference_ms,1),
             "Waktu proses (ms)": round(direct.elapsed_ms,1)},
            {"Metode": "Sliced", "Kandidat cacat": len(df),
             "Waktu inferensi (ms)": round(inspection.inference_ms,1),
             "Waktu proses (ms)": round(inspection.elapsed_ms,1)},
        ])
        st.dataframe(comparison, hide_index=True, width="stretch")
        st.caption("Jumlah kandidat lebih banyak belum berarti deteksi lebih akurat. "
                   "Perbandingan akurasi memerlukan ground truth.")
        st.caption("Waktu proses pertama dapat mencakup warm-up GPU. Ulangi pengujian beberapa kali untuk membandingkan latensi.")
        a,b,c = st.columns(3)
        a.image(inspection.original, caption="Original", width="stretch")
        b.image(direct.annotated, caption="Direct inference", width="stretch")
        c.image(inspection.annotated, caption="Sliced inference", width="stretch")
    else:
        a,b = st.columns(2)
        a.image(inspection.original, caption="Original", width="stretch")
        b.image(inspection.annotated, caption="Sliced inference", width="stretch")

    if not df.empty:
        counts = df["Kelas"].value_counts().rename_axis("Kelas").reset_index(name="Jumlah")
        st.bar_chart(counts,x="Kelas",y="Jumlah")
    else:
        st.info("Tidak ada kandidat yang terdeteksi pada threshold aktif.")
    st.markdown("#### Detail deteksi pada koordinat gambar asli")
    st.dataframe(df, width="stretch", hide_index=True)
    stem = Path(uploaded.name).stem
    show_ambiguity(df)
    dl1,dl2,dl3,dl4 = st.columns(4)
    dl1.download_button("Hasil PNG", image_png(inspection.annotated),
                        file_name=f"{stem}_sliced.png", mime="image/png",
                        key="sliced_png", width="stretch")
    dl2.download_button("Deteksi CSV", report_csv(inspection),
                        file_name=f"{stem}_sliced.csv", mime="text/csv",
                        key="sliced_csv", width="stretch")
    dl3.download_button("Laporan lengkap ZIP", archive,
                        file_name=f"{stem}_sliced_report.zip", mime="application/zip",
                        key="sliced_zip", width="stretch")

    report_entries = [ReportEntry(f"{uploaded.name} — sliced", inspection)]
    # Include direct results for comparison; KPIs describe sliced results only.
    if direct is not None:
        report_entries.append(ReportEntry(f"{uploaded.name} — direct", direct))
    report = build_report(
        "Sliced inference inspection", "Sliced + optional direct comparison",
        report_entries,
        {"Model":"YOLO11s / best.pt", "Image size":640, "Confidence":confidence,
         "Local NMS IoU":local_iou, "Global NMS IoU":merge_iou, "Device":device,
         "Tile size":tile_size, "Overlap":overlap, "Tile count":len(sliced.tiles),
         "Raw candidates":sliced.raw_count, "Suppressed":sliced.suppressed_count},
        comparison=comparison,
        kpi_entries=report_entries[:1],
        notes=[
            "KPI laporan mengikuti hasil sliced saja. Hasil direct ditampilkan terpisah untuk pembanding.",
            "Global NMS bekerja per kelas dan tidak menghapus otomatis konflik kelas berbeda.",
            "Model dilatih pada patch PCB-IND berukuran 300 × 300. Foto PCB utuh memerlukan validasi terpisah.",
        ],
    )
    dl4.download_button("Laporan HTML", report, file_name=f"{stem}_sliced_report.html",
                        mime="text/html", key="sliced_html", width="stretch")
    st.caption("Buka laporan HTML di browser, lalu Ctrl+P untuk mencetak atau menyimpan sebagai PDF.")
