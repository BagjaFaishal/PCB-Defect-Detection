"""Sequential batch inspection and export (no new dependencies)."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from utils.detection import COLUMNS, Inspection, decode_image, image_png, inspect_image

MAX_FILES = 20
MAX_TOTAL_PIXELS = 30_000_000
MAX_TOTAL_BYTES = 100 * 1024 * 1024
SUMMARY_COLUMNS = [
    "Image ID", "Filename", "Status", "Objects", "Classes",
    "Average confidence (%)", "Inference (ms)", "Width", "Height", "Error",
]
DETAIL_COLUMNS = ["Image ID", "Filename", *COLUMNS]


@dataclass
class BatchItem:
    image_id: int
    filename: str
    inspection: Inspection | None
    error: str = ""


def inspect_batch(model, files, conf, iou, device, label_mode="compact", progress=None):
    """Process images sequentially to limit VRAM and preserve partial results."""
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError(f"Jumlah gambar harus 1–{MAX_FILES}.")
    if sum(len(raw) for _, raw in files) > MAX_TOTAL_BYTES:
        raise ValueError("Total ukuran file melebihi 100 MB.")
    items = []
    pixels = 0
    for image_id, (filename, raw) in enumerate(files, 1):
        try:
            image = decode_image(raw)
            next_pixels = pixels + image.width * image.height
            if next_pixels > MAX_TOTAL_PIXELS:
                raise ValueError("Total resolusi batch melebihi 30 megapiksel.")
            result = inspect_image(
                model, image, conf, iou, device, label_mode=label_mode
            )
            pixels = next_pixels
            items.append(BatchItem(image_id, filename, result))
        except Exception as exc:
            items.append(BatchItem(image_id, filename, None, str(exc)))
        if progress:
            progress(image_id, len(files))
    return items


def batch_tables(items):
    summary, details = [], []
    for item in items:
        if item.inspection is None:
            summary.append({
                "Image ID": item.image_id, "Filename": item.filename,
                "Status": "Error", "Error": item.error,
            })
            continue
        inspection = item.inspection
        df = inspection.detections
        total = len(df)
        summary.append({
            "Image ID": item.image_id,
            "Filename": item.filename,
            "Status": "Detected" if total else "No detection",
            "Objects": total,
            "Classes": df["Kelas"].nunique(),
            "Average confidence (%)": round(df["Confidence (%)"].mean(), 2) if total else None,
            "Inference (ms)": round(inspection.inference_ms, 2),
            "Width": inspection.original.width,
            "Height": inspection.original.height,
            "Error": "",
        })
        for record in df.to_dict("records"):
            details.append({"Image ID": item.image_id, "Filename": item.filename, **record})
    return (pd.DataFrame(summary, columns=SUMMARY_COLUMNS),
            pd.DataFrame(details, columns=DETAIL_COLUMNS))


def csv_bytes(table):
    return table.to_csv(index=False).encode("utf-8-sig")


def batch_archive(items, confidence, iou, device):
    summary, details = batch_tables(items)
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr("summary.csv", csv_bytes(summary))
        archive.writestr("detections.csv", csv_bytes(details))
        archive.writestr(
            "configuration.txt",
            f"model=best.pt\nimgsz=640\nconfidence={confidence}\niou_nms={iou}\ndevice={device}\n"
        )
        for item in items:
            if item.inspection is None:
                continue
            safe_stem = re.sub(r"[^\w.-]", "_", Path(item.filename).stem) or "image"
            archive.writestr(
                f"annotated/{item.image_id:02d}_{safe_stem}_detected.png",
                image_png(item.inspection.annotated),
            )
    return output.getvalue()
