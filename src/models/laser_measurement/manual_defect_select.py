"""Interactive polygon annotator on the native full-resolution cropped image.

Controls: left click add polygon vertex; right click undo vertex; W/S scroll;
A/D pan; mouse wheel vertical scroll; +/- zoom; ENTER save defect and
start another; Q finish; ESC cancel current polygon. Uses a compact viewport
so very long line-scan images need not fit on screen.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from laser_mask_compat import to_uint8_display


def select_manual_defects(image_path: Path, annotation_dir: Path, max_defects=100):
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Unable to load crop for annotation: {image_path}")
    if image.ndim != 2:
        raise ValueError("Manual selection requires a grayscale laser reflectance image")
    h, w = image.shape
    vis = to_uint8_display(image)
    view_w = 1200
    view_h = 740
    scale = min(1.0, view_w / w)
    x0, y0 = 0, 0
    polygon = []
    saved = []
    annotation_dir.mkdir(parents=True, exist_ok=True)
    existing_ids = [int(m.group(1)) for f in annotation_dir.glob("defect_*_stats.json")
                    if (m := __import__("re").fullmatch(r"defect_(\d+)_stats\.json", f.name))]
    next_id = 1 + max(existing_ids, default=-1)
    window = "SIDEWALL1 LASER | manual polygon | ENTER save, Q finish"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, view_w, view_h + 40)

    def bounds():
        return min(w, max(1, int(round(view_w / scale)))), min(h, max(1, int(round(view_h / scale))))

    def clamp():
        nonlocal x0, y0
        cw, ch = bounds()
        x0 = max(0, min(int(x0), w - cw))
        y0 = max(0, min(int(y0), h - ch))

    def on_mouse(event, px, py, flags, userdata):
        nonlocal x0, y0
        if event == cv2.EVENT_MOUSEWHEEL:
            delta = ((int(flags) >> 16) & 0xFFFF)
            if delta >= 0x8000:
                delta -= 0x10000
            y0 += int((-1 if delta > 0 else 1) * 100 / scale)
            clamp()
        elif event == cv2.EVENT_LBUTTONDOWN and 0 <= py < min(view_h, int(round(bounds()[1] * scale))) and 0 <= px < min(view_w, int(round(bounds()[0] * scale))):
            gx = max(0, min(w - 1, int(round(x0 + px / scale))))
            gy = max(0, min(h - 1, int(round(y0 + py / scale))))
            polygon.append([gx, gy])
        elif event == cv2.EVENT_RBUTTONDOWN and polygon:
            polygon.pop()

    cv2.setMouseCallback(window, on_mouse)
    while True:
        clamp()
        cw, ch = bounds()
        area = vis[y0:y0 + ch, x0:x0 + cw]
        shown = cv2.resize(area, (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
        canvas = np.zeros((view_h + 44, view_w, 3), dtype=np.uint8)
        canvas[:shown.shape[0], :shown.shape[1]] = cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
        if polygon:
            pts = np.asarray([[(round((x - x0) * scale), round((y - y0) * scale))
                               for x, y in polygon]], dtype=np.int32)
            cv2.polylines(canvas, pts, False, (0, 255, 0), 2)
            for px, py in pts[0]:
                cv2.circle(canvas, (int(px), int(py)), 3, (0, 0, 255), -1)
            if len(polygon) >= 3:
                cv2.line(canvas, tuple(pts[0][-1]), tuple(pts[0][0]), (60, 180, 60), 1)
        info = f"{len(saved)} saved | {len(polygon)} vertices | view x={x0} y={y0} zoom={scale:.2f} | Left add | Right undo | ENTER save | Q done"
        cv2.putText(canvas, info, (6, view_h + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220,220,220), 1, cv2.LINE_AA)
        cv2.putText(canvas, "W/S scroll  A/D pan  +/- zoom  ESC clear current", (6, view_h + 37),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200,200,200), 1, cv2.LINE_AA)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        if key in (13, 10):
            if len(polygon) < 3:
                print("[ANNOTATE] Add at least three points to save a defect.")
                continue
            pts = np.asarray(polygon, dtype=np.int32)
            x1, y1 = np.min(pts, axis=0)
            x2, y2 = np.max(pts, axis=0)
            if (x2 - x1) < 2 or (y2 - y1) < 2:
                print("[ANNOTATE] Polygon too small; please refine.")
                continue
            defect_id = f"defect_{next_id + len(saved):03d}"
            out_path = annotation_dir / f"{defect_id}_stats.json"
            stats = {
                "format": "laser_manual_polygon_v1",
                "coordinate_space": "cropped_original_pixels",
                "source": "manual",
                "image_file": image_path.name,
                "image_shape": [h, w],
                "defect_id": defect_id,
                "polygon_xy": [list(map(int, p)) for p in polygon],
                # Actual raster bbox is computed by loader; don't risk discrepant rounding.
                "annotated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
            saved.append(out_path)
            print(f"[ANNOTATE] Saved {out_path}")
            polygon = []
            if len(saved) >= max_defects:
                break
        elif key == 27:
            polygon = []
        elif key in (ord("w"), ord("W")):
            y0 -= max(1, int(110 / scale))
        elif key in (ord("s"), ord("S")):
            y0 += max(1, int(110 / scale))
        elif key in (ord("a"), ord("A")):
            x0 -= max(1, int(110 / scale))
        elif key in (ord("d"), ord("D")):
            x0 += max(1, int(110 / scale))
        elif key in (ord("+"), ord("=")):
            centre_x, centre_y = x0 + cw/2, y0 + ch/2
            scale = min(4.0, scale * 1.25)
            x0 = round(centre_x - view_w/(2*scale))
            y0 = round(centre_y - view_h/(2*scale))
        elif key in (ord("-"), ord("_")):
            centre_x, centre_y = x0 + cw/2, y0 + ch/2
            scale = max(min(1.0, view_w/w) * 0.5, scale / 1.25)
            x0 = round(centre_x - view_w/(2*scale))
            y0 = round(centre_y - view_h/(2*scale))
    cv2.destroyWindow(window)
    return saved
