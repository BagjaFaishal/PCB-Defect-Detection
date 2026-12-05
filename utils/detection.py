"""Image decoding, YOLO inference and inspection report utilities."""

from dataclasses import dataclass
from io import BytesIO
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from utils.annotation import annotate

COLUMNS = ["ID", "Kelas", "Confidence (%)", "X1", "Y1", "X2", "Y2"]
MAX_IMAGE_PIXELS = 25_000_000


@dataclass
class Inspection:
    original: Image.Image
    annotated: Image.Image
    detections: pd.DataFrame
    elapsed_ms: float
    inference_ms: float


def decode_image(raw: bytes) -> Image.Image:
    """Load an uploaded image, correct EXIF orientation, and convert to RGB."""
    with Image.open(BytesIO(raw)) as source:
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("Gambar melebihi batas 25 megapiksel.")
        return ImageOps.exif_transpose(source).convert("RGB")


def inspect_image(model, image: Image.Image, conf: float, iou: float,
                  device: str | int, imgsz: int = 640,
                  label_mode: str | None = None) -> Inspection:
    """Run a single-image inference and return display/report-ready results."""
    start = perf_counter()
    result = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
    )[0]

    rows = []
    boxes = result.boxes
    if boxes is not None and len(boxes):
        coordinates = boxes.xyxy.cpu().tolist()
        scores = boxes.conf.cpu().tolist()
        classes = boxes.cls.cpu().tolist()
        for idx, (xyxy, score, class_id) in enumerate(
            zip(coordinates, scores, classes), start=1
        ):
            rows.append({
                "ID": idx,
                "Kelas": result.names[int(class_id)],
                "Confidence (%)": round(score * 100, 2),
                "X1": round(xyxy[0], 2),
                "Y1": round(xyxy[1], 2),
                "X2": round(xyxy[2], 2),
                "Y2": round(xyxy[3], 2),
            })

    detections = pd.DataFrame(rows, columns=COLUMNS)
    if label_mode is None:
        # Preserve the original renderer for existing callers.
        annotated = Image.fromarray(np.asarray(result.plot())[..., ::-1].copy())
    else:
        annotated = annotate(image, detections, label_mode)
    return Inspection(
        original=image,
        annotated=annotated,
        detections=detections,
        elapsed_ms=(perf_counter() - start) * 1000,
        inference_ms=float(result.speed.get("inference", 0.0) or 0.0),
    )


def image_png(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def report_csv(inspection: Inspection) -> bytes:
    return inspection.detections.to_csv(index=False).encode("utf-8-sig")
