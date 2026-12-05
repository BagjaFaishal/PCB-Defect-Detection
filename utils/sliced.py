"""Overlap-aware sliced inference with class-wise global NMS."""

from dataclasses import dataclass
from math import ceil, isfinite
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from utils.annotation import annotate
from utils.detection import COLUMNS, Inspection

MAX_TILES = 256
MAX_CANDIDATES = 15_000


@dataclass(frozen=True)
class Tile:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def box(self):
        return self.x0, self.y0, self.x1, self.y1


@dataclass(frozen=True)
class Candidate:
    class_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]
    tile_id: int


@dataclass
class SlicedInspection:
    inspection: Inspection
    tiles: list[Tile]
    raw_count: int
    suppressed_count: int


def _axis_starts(length, size, step):
    if length <= size:
        return [0]
    end = length - size
    count = ceil(end / step) + 1
    if count > MAX_TILES:
        raise ValueError(f"Grid melebihi {MAX_TILES} tile. Perbesar tile atau kurangi overlap.")
    starts = list(range(0, end + 1, step))
    if starts[-1] != end:
        starts.append(end)
    return starts


def plan_tiles(width, height, size=300, overlap=.25):
    """Cover the entire source with overlapping tiles, including the far edges."""
    if width < 1 or height < 1 or size < 1 or not 0 <= overlap < 1:
        raise ValueError("Ukuran gambar, tile, atau overlap tidak valid.")
    step = max(1, round(size * (1 - overlap)))
    xs = _axis_starts(width, size, step)
    ys = _axis_starts(height, size, step)
    if len(xs) * len(ys) > MAX_TILES:
        raise ValueError(f"Grid berisi {len(xs)*len(ys)} tile, melebihi batas {MAX_TILES}. "
                         "Perbesar tile atau kurangi overlap.")
    return [
        Tile(x, y, min(width, x+size), min(height, y+size))
        for y in ys for x in xs
    ]


def tile_grid_preview(image, tiles, max_side=1000):
    """Draw a downsampled grid for the UI only; this is not the inference input."""
    scale = min(1.0, max_side / max(image.size))
    canvas = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    draw = ImageDraw.Draw(canvas)
    for tile in tiles:
        x0, y0, x1, y1 = tile.box
        left = min(canvas.width-1, max(0, round(x0*scale)))
        top = min(canvas.height-1, max(0, round(y0*scale)))
        right = max(left, min(canvas.width-1, round(x1*scale)-1))
        bottom = max(top, min(canvas.height-1, round(y1*scale)-1))
        draw.rectangle((left, top, right, bottom), outline="#20E3B2", width=1)
    return canvas


def translate_box(local_box, tile):
    """Clip tile-local coordinates and translate them to original-image pixels."""
    if len(local_box) != 4 or not all(isfinite(float(v)) for v in local_box):
        return None
    w, h = tile.x1 - tile.x0, tile.y1 - tile.y0
    x1, y1, x2, y2 = map(float, local_box)
    x1, x2 = max(0.0, min(w, x1)), max(0.0, min(w, x2))
    y1, y2 = max(0.0, min(h, y1)), max(0.0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1+tile.x0, y1+tile.y0, x2+tile.x0, y2+tile.y0


def global_nms(candidates, threshold=.5):
    """Greedy, class-aware IoU NMS over global source-image coordinates."""
    if not 0 <= threshold <= 1:
        raise ValueError("Global NMS IoU harus berada di antara 0 dan 1.")
    if not candidates:
        return []
    groups = {}
    for index, candidate in enumerate(candidates):
        groups.setdefault(candidate.class_id, []).append(index)
    kept = []
    for indices in groups.values():
        boxes = np.asarray([candidates[i].box for i in indices], dtype=float)
        scores = np.asarray([candidates[i].confidence for i in indices], dtype=float)
        areas = (boxes[:,2]-boxes[:,0]) * (boxes[:,3]-boxes[:,1])
        order = np.argsort(-scores, kind="stable")
        while len(order):
            best = order[0]
            kept.append(indices[best])
            remaining = order[1:]
            if not len(remaining):
                break
            left = np.maximum(boxes[best,:2], boxes[remaining,:2])
            right = np.minimum(boxes[best,2:], boxes[remaining,2:])
            sizes = np.maximum(0, right-left)
            intersection = sizes[:,0]*sizes[:,1]
            union = areas[best] + areas[remaining] - intersection
            ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=union>0)
            order = remaining[ious <= threshold]
    # Stable descending confidence regardless of class.
    return [candidates[i] for i in sorted(kept, key=lambda i: (-candidates[i].confidence, i))]


def inspect_sliced(model, image, confidence, local_iou, device, tile_size=300,
                   overlap=.25, merge_iou=.5, label_mode="compact", progress=None,
                   imgsz=640):
    """Infer one tile at a time, relocate detections, then suppress overlaps."""
    started = perf_counter()
    tiles = plan_tiles(image.width, image.height, tile_size, overlap)
    candidates = []
    inference_ms = 0.0
    for tile_id, tile in enumerate(tiles, 1):
        crop = image.crop(tile.box)
        result = model.predict(
            source=crop, imgsz=imgsz, conf=confidence, iou=local_iou,
            device=device, verbose=False,
        )[0]
        inference_ms += float(result.speed.get("inference", 0.0) or 0.0)
        boxes = result.boxes
        if boxes is not None and len(boxes):
            for box, score, cls in zip(boxes.xyxy.cpu().tolist(),
                                       boxes.conf.cpu().tolist(),
                                       boxes.cls.cpu().tolist()):
                global_box = translate_box(box, tile)
                if global_box is None or not isfinite(float(score)):
                    continue
                class_id = int(cls)
                candidates.append(Candidate(
                    class_id, result.names[class_id], float(score), global_box, tile_id
                ))
                if len(candidates) > MAX_CANDIDATES:
                    raise ValueError("Terlalu banyak kandidat deteksi. Naikkan confidence atau perbesar tile.")
        if progress is not None:
            progress(tile_id, len(tiles))

    kept = global_nms(candidates, merge_iou)
    rows = [
        {"ID": i, "Kelas": item.class_name, "Confidence (%)": round(item.confidence*100,2),
         "X1": round(item.box[0],2), "Y1": round(item.box[1],2),
         "X2": round(item.box[2],2), "Y2": round(item.box[3],2),
         "Tile ID": item.tile_id}
        for i, item in enumerate(kept, 1)
    ]
    df = pd.DataFrame(rows, columns=[*COLUMNS, "Tile ID"])
    annotated = annotate(image, df, label_mode)
    inspection = Inspection(image, annotated, df, (perf_counter()-started)*1000, inference_ms)
    return SlicedInspection(inspection, tiles, len(candidates), len(candidates)-len(kept))
