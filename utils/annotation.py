"""Compact collision-aware bounding-box annotation for small PCB images."""

from PIL import ImageDraw, ImageFont

PALETTE = {
    "mouse_bite": "#4B92FF",
    "missing_copper": "#35D7EF",
    "scratch": "#E4E9F0",
    "spurious_copper": "#2BD6B1",
    "copper_burr": "#F4AE44",
    "stain": "#EF6CCB",
    "short": "#FF6D6D",
    "open": "#B792F8",
}


def _intersects(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def annotate(image, detections, mode="compact"):
    """Draw boxes and labels on RGB source, keeping ID consistent with the table."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    scale = max(1.0, min(width, height) / 300)
    stroke = min(8, max(1, int(2 * scale)))
    font_size = min(32, max(11, int(11 * scale)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    occupied = []
    for record in detections.to_dict("records"):
        color = PALETTE.get(record["Kelas"], "#FFFFFF")
        x1 = min(width - 1, max(0, round(record["X1"])))
        y1 = min(height - 1, max(0, round(record["Y1"])))
        x2 = min(width - 1, max(x1, round(record["X2"])))
        y2 = min(height - 1, max(y1, round(record["Y2"])))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)

    for record in detections.to_dict("records"):
        color = PALETTE.get(record["Kelas"], "#FFFFFF")
        x1 = min(width - 1, max(0, round(record["X1"])))
        y1 = min(height - 1, max(0, round(record["Y1"])))
        x2 = min(width - 1, max(x1, round(record["X2"])))
        y2 = min(height - 1, max(y1, round(record["Y2"])))
        label = str(record["ID"])
        if mode == "full":
            label += f" {record['Kelas']} {record['Confidence (%)']:.0f}%"
        # Shorten rich labels on tiny images, but retain the ID.
        bounds = draw.textbbox((0, 0), label, font=font)
        if bounds[2] - bounds[0] + 6 > width:
            label = str(record["ID"])
            bounds = draw.textbbox((0, 0), label, font=font)
        bw = min(width, bounds[2] - bounds[0] + 6)
        bh = min(height, bounds[3] - bounds[1] + 6)
        positions = [(x1, y1 - bh), (x1, y2 + 1), (x2 + 1, y1),
                     (x1 - bw, y1), (x1, y1)]
        candidates = []
        for x, y in positions:
            x = min(max(0, x), max(0, width - bw))
            y = min(max(0, y), max(0, height - bh))
            candidates.append((x, y, x + bw, y + bh))
        chosen = next((p for p in candidates
                       if not any(_intersects(p, prev) for prev in occupied)),
                      candidates[0])
        occupied.append(chosen)
        draw.rectangle(chosen, fill=color)
        draw.text((chosen[0] + 3 - bounds[0],
                   chosen[1] + 3 - bounds[1]), label,
                  font=font, fill="#111827")
    return canvas
