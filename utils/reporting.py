"""Offline, printable HTML inspection reports and overlap diagnostics."""

from base64 import b64encode
from dataclasses import dataclass
from datetime import datetime
from html import escape
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image

from utils.detection import Inspection

OVERLAP_COLUMNS = ["ID A", "Kelas A", "Confidence A (%)",
                   "ID B", "Kelas B", "Confidence B (%)", "IoU"]
MAX_REPORTED_PAIRS = 200


def ambiguous_pairs(detections, threshold=.5):
    """Flag high-overlap predictions of different classes; never delete boxes."""
    if len(detections) < 2:
        return pd.DataFrame(columns=OVERLAP_COLUMNS)
    boxes = detections[["X1","Y1","X2","Y2"]].to_numpy(dtype=float)
    classes = detections["Kelas"].to_numpy()
    ids = detections["ID"].to_numpy()
    scores = detections["Confidence (%)"].to_numpy()
    sizes = np.maximum(0, boxes[:,2:] - boxes[:,:2])
    areas = sizes[:,0] * sizes[:,1]
    found = []
    for i in range(len(boxes)-1):
        js = np.arange(i+1,len(boxes))
        js = js[classes[js] != classes[i]]
        if not len(js):
            continue
        left = np.maximum(boxes[i,:2], boxes[js,:2])
        right = np.minimum(boxes[i,2:], boxes[js,2:])
        sides = np.maximum(0,right-left)
        intersection = sides[:,0]*sides[:,1]
        union = areas[i]+areas[js]-intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union>0)
        for j, value in zip(js[iou >= threshold], iou[iou >= threshold]):
            found.append({
                "ID A": int(ids[i]), "Kelas A": classes[i], "Confidence A (%)": float(scores[i]),
                "ID B": int(ids[j]), "Kelas B": classes[j], "Confidence B (%)": float(scores[j]),
                "IoU": round(float(value),3),
            })
            if len(found) >= MAX_REPORTED_PAIRS:
                return pd.DataFrame(found,columns=OVERLAP_COLUMNS)
    return pd.DataFrame(found,columns=OVERLAP_COLUMNS)


@dataclass
class ReportEntry:
    name: str
    inspection: Inspection | None
    error: str = ""


def _h(value):
    return escape(str(value),quote=True)


def _preview(image):
    """Embed a bounded preview; separate PNG export retains original dimensions."""
    preview = image.copy()
    preview.thumbnail((1200,1200),Image.Resampling.LANCZOS)
    out = BytesIO()
    preview.convert("RGB").save(out,format="JPEG",quality=90)
    return "data:image/jpeg;base64,"+b64encode(out.getvalue()).decode("ascii")


def _table(df):
    if df is None or df.empty:
        return '<p class="muted">Tidak ada data pada tabel ini.</p>'
    return df.round(3).to_html(index=False, escape=True, border=0, na_rep="—",
                               classes="data-table")


def build_report(title, method, entries, config, summary=None, comparison=None, notes=(), kpi_entries=None):
    """Produce a self-contained offline HTML report with printable styling."""
    entries = list(entries)
    kpi_entries = entries if kpi_entries is None else list(kpi_entries)
    ok = [entry for entry in kpi_entries if entry.inspection is not None]
    total = sum(len(entry.inspection.detections) for entry in ok)
    kinds = set()
    for entry in ok:
        kinds.update(entry.inspection.detections["Kelas"].tolist())
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    config_df = pd.DataFrame([{"Parameter":str(k),"Nilai":str(v)} for k,v in config.items()])
    parts = [
        '<!doctype html><html lang="id"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<title>{_h(title)}</title>',
        """<style>
        *{box-sizing:border-box}body{font-family:Arial,sans-serif;color:#142331;background:#edf2f6;
        margin:0;font-size:13px;line-height:1.5}.page{max-width:1100px;margin:25px auto;background:white;
        padding:30px;border-radius:14px}header{border-bottom:3px solid #119982;padding-bottom:16px}
        .eyebrow{color:#087f6d;font-size:11px;letter-spacing:2px;font-weight:700}h1{font-size:27px;
        margin:6px 0}h2{font-size:19px;border-bottom:1px solid #dbe3ea;padding-bottom:7px;margin-top:25px}
        h3{font-size:15px;margin:16px 0 6px}.muted{color:#526577}.metrics{display:grid;
        grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.kpi{border:1px solid #c6d6de;
        border-radius:10px;padding:10px}.kpi strong{font-size:23px;display:block;color:#087f6d}
        .data-table{border-collapse:collapse;width:100%;font-size:11px;table-layout:auto}
        .data-table th,.data-table td{padding:6px 8px;border:1px solid #dce3e8;text-align:left;
        overflow-wrap:anywhere}.data-table th{background:#e7f2ef}.images{display:grid;
        grid-template-columns:1fr 1fr;gap:14px}.images figure{margin:0;border:1px solid #dce3e8;
        border-radius:8px;padding:8px}.images img{display:block;max-width:100%;max-height:460px;
        margin:auto;object-fit:contain}.images figcaption{font-size:11px;margin-top:5px;color:#526577}
        .notice{border-left:4px solid #d39b26;background:#fff5d9;padding:10px 12px;margin:12px 0}
        .entry{padding-bottom:15px}.table-scroll{overflow:auto}.foot{margin-top:26px;border-top:1px solid #ccd6dc;padding-top:10px}
        @media(max-width:650px){.page{margin:0;padding:15px}.metrics{grid-template-columns:repeat(2,1fr)}.images{grid-template-columns:1fr}}
        @media print{body{background:white;font-size:11px}.page{margin:0;padding:0;max-width:none}
        .data-table{font-size:8.5px}.data-table th,.data-table td{padding:4px}
        .images{break-inside:avoid}.kpi{break-inside:avoid}h2,h3{break-after:avoid}
        tr{break-inside:avoid}thead{display:table-header-group}@page{size:A4;margin:12mm}}
        </style></head><body><main class="page">""",
        '<header><div class="eyebrow">PCB VISION · INSPECTION REPORT</div>',
        f'<h1>{_h(title)}</h1><div class="muted">Metode: {_h(method)} · Dibuat {_h(now)}</div></header>',
        '<div class="metrics">',
    ]
    for label,value in [("Gambar diperiksa",len(kpi_entries)),("Berhasil",len(ok)),
                        ("Kandidat cacat",total),("Jenis cacat",len(kinds))]:
        parts.append(f'<div class="kpi"><span>{_h(label)}</span><strong>{_h(value)}</strong></div>')
    parts.extend([
        '</div><div class="notice"><strong>Catatan:</strong> hasil model merupakan kandidat cacat '
        'untuk diverifikasi. Tidak adanya deteksi bukan jaminan PCB bebas cacat.</div>',
        '<h2>Konfigurasi inspeksi</h2>',_table(config_df),
    ])
    if summary is not None:
        parts.extend(['<h2>Ringkasan per gambar</h2>',_table(summary)])
    if comparison is not None:
        parts.extend(['<h2>Perbandingan metode</h2>',_table(comparison),
                      '<p class="muted">Jumlah deteksi yang lebih tinggi bukan bukti akurasi lebih tinggi. '
                      'Waktu proses awal dapat mencakup warm-up GPU.</p>'])
    if notes:
        parts.extend(['<h2>Catatan pengujian</h2><ul>',
                      *[f'<li>{_h(note)}</li>' for note in notes],'</ul>'])
    for idx, entry in enumerate(entries,1):
        parts.append(f'<section class="entry"><h2>{idx:02d}. {_h(entry.name)}</h2>')
        inspection = entry.inspection
        if inspection is None:
            parts.append(f'<div class="notice">Gagal diproses: {_h(entry.error)}</div></section>')
            continue
        df = inspection.detections
        parts.append(f'<p>{inspection.original.width} × {inspection.original.height} px · '
                     f'{len(df)} kandidat · Inferensi {inspection.inference_ms:.1f} ms · '
                     f'Proses {inspection.elapsed_ms:.1f} ms</p>')
        parts.append('<div class="images">')
        for image,caption in [(inspection.original,"Gambar asli"),
                              (inspection.annotated,"Hasil deteksi")]:
            parts.append(f'<figure><img src="{_preview(image)}" alt="{_h(caption)}">'
                         f'<figcaption>{_h(caption)}</figcaption></figure>')
        parts.append('</div><p class="muted">Gambar dalam laporan adalah preview; unduh PNG hasil untuk resolusi penuh.</p>')
        parts.extend(['<h3>Detail bounding box</h3>',_table(df)])
        pairs = ambiguous_pairs(df)
        if not pairs.empty:
            parts.extend([
                f'<div class="notice">Potensi ambiguitas: {len(pairs)} pasangan prediksi berbeda kelas '
                'dengan IoU ≥ 0,50. Perlu pemeriksaan visual, tidak dihapus otomatis. '
                'Daftar dibatasi 200 pasangan.</div>',_table(pairs)
            ])
        parts.append('</section>')
    parts.append('<div class="foot muted">PCB Vision · YOLO11s · Prototype akademik. '
                 'Metrik baseline PCB-IND tidak menggantikan evaluasi pada gambar saat ini. '
                 'Buka file HTML di browser, lalu Ctrl+P untuk mencetak atau menyimpan PDF.</div>'
                 '</main></body></html>')
    return "".join(parts).encode("utf-8")
