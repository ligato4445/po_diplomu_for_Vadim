from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _strip_comment(line: str) -> tuple[str, str]:
    """Return (gcode_part, comment_part) for a single line."""
    if ";" in line:
        code, comment = line.split(";", 1)
        return code.strip(), comment.strip()
    return line.strip(), ""


def _parse_params(tokens: list[str]) -> dict[str, float]:
    params: dict[str, float] = {}
    for t in tokens:
        if len(t) < 2:
            continue
        key = t[0].upper()
        if key not in {"X", "Y", "Z", "E", "F"}:
            continue
        try:
            params[key] = float(t[1:])
        except ValueError:
            continue
    return params


def parse_layer_segments(gcode_path: str | Path, target_layer: int) -> List[Tuple[float, float, float, float]]:
    """Return XY extrusion segments for requested layer index (0-based).

    Parser is deterministic and slicer-agnostic enough for common comments:
    - ;LAYER:<n> (Cura/Prusa-like)
    - ; layer <n> (fallback regex)
    """
    text = Path(gcode_path).read_text(encoding="utf-8", errors="ignore")

    x = 0.0
    y = 0.0
    z = 0.0
    e = 0.0
    e_relative = False
    layer = -1
    segments: List[Tuple[float, float, float, float]] = []

    layer_re = re.compile(r"(?:LAYER\s*:\s*|\blayer\s+)(\d+)", re.IGNORECASE)
    z_comment_re = re.compile(r"\bZ\s*:\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
    known_layer_z: list[float] = []
    z_eps = 1e-4

    for raw_line in text.splitlines():
        code_part, comment_part = _strip_comment(raw_line)

        if comment_part:
            m = layer_re.search(comment_part)
            if m:
                layer = int(m.group(1))
            # Orca/Prusa style layer delimiter.
            if "LAYER_CHANGE" in comment_part.upper():
                layer += 1
            # Some slicers provide current layer Z in comment, e.g. ";Z:2.20".
            mz = z_comment_re.search(comment_part)
            if mz:
                zc = float(mz.group(1))
                if not known_layer_z or all(abs(zc - kz) > z_eps for kz in known_layer_z):
                    known_layer_z.append(zc)
                    layer = len(known_layer_z) - 1

        if not code_part:
            continue

        tokens = code_part.split()
        cmd = tokens[0].upper()
        if cmd == "M82":
            e_relative = False
            continue
        if cmd == "M83":
            e_relative = True
            continue

        if cmd == "G92":
            params = _parse_params(tokens[1:])
            if "E" in params:
                e = float(params["E"])
            if "X" in params:
                x = float(params["X"])
            if "Y" in params:
                y = float(params["Y"])
            if "Z" in params:
                z = float(params["Z"])
            continue

        if cmd not in {"G0", "G1"}:
            continue

        params = _parse_params(tokens[1:])
        nx = float(params.get("X", x))
        ny = float(params.get("Y", y))
        nz = float(params.get("Z", z))
        if "E" in params:
            if e_relative:
                ne = e + float(params["E"])
            else:
                ne = float(params["E"])
        else:
            ne = e

        # Fallback when no explicit layer tags exist:
        # each new unique Z level is treated as a new layer index.
        if abs(nz - z) > z_eps:
            if all(abs(nz - kz) > z_eps for kz in known_layer_z):
                known_layer_z.append(nz)
                layer = len(known_layer_z) - 1

        is_extruding = (ne - e) > 1e-9
        if layer == target_layer and is_extruding:
            segments.append((x, y, nx, ny))

        x, y, z, e = nx, ny, nz, ne

    return segments


def parse_all_layers_segments(gcode_path: str | Path) -> Dict[int, List[Tuple[float, float, float, float, float]]]:
    """Parse all layers as XY extrusion segments with Z value per segment.

    Returns:
      {layer_idx: [(x1, y1, x2, y2, z_mm), ...]}
    """
    text = Path(gcode_path).read_text(encoding="utf-8", errors="ignore")
    x = y = z = e = 0.0
    e_relative = False
    layer = -1
    out: Dict[int, List[Tuple[float, float, float, float, float]]] = {}

    layer_re = re.compile(r"(?:LAYER\s*:\s*|\blayer\s+)(\d+)", re.IGNORECASE)
    z_comment_re = re.compile(r"\bZ\s*:\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
    known_layer_z: list[float] = []
    z_eps = 1e-4

    for raw_line in text.splitlines():
        code_part, comment_part = _strip_comment(raw_line)
        if comment_part:
            m = layer_re.search(comment_part)
            if m:
                layer = int(m.group(1))
            if "LAYER_CHANGE" in comment_part.upper():
                layer += 1
            mz = z_comment_re.search(comment_part)
            if mz:
                zc = float(mz.group(1))
                if not known_layer_z or all(abs(zc - kz) > z_eps for kz in known_layer_z):
                    known_layer_z.append(zc)
                    layer = len(known_layer_z) - 1

        if not code_part:
            continue

        tokens = code_part.split()
        cmd = tokens[0].upper()
        if cmd == "M82":
            e_relative = False
            continue
        if cmd == "M83":
            e_relative = True
            continue
        if cmd == "G92":
            params = _parse_params(tokens[1:])
            if "E" in params:
                e = float(params["E"])
            if "X" in params:
                x = float(params["X"])
            if "Y" in params:
                y = float(params["Y"])
            if "Z" in params:
                z = float(params["Z"])
            continue
        if cmd not in {"G0", "G1"}:
            continue

        params = _parse_params(tokens[1:])
        nx = float(params.get("X", x))
        ny = float(params.get("Y", y))
        nz = float(params.get("Z", z))
        if "E" in params:
            ne = (e + float(params["E"])) if e_relative else float(params["E"])
        else:
            ne = e

        if abs(nz - z) > z_eps:
            if all(abs(nz - kz) > z_eps for kz in known_layer_z):
                known_layer_z.append(nz)
                layer = len(known_layer_z) - 1

        is_extruding = (ne - e) > 1e-9
        if layer >= 0 and is_extruding:
            out.setdefault(layer, []).append((x, y, nx, ny, nz))

        x, y, z, e = nx, ny, nz, ne
    return out


def render_expected_mask(
    segments_xy_mm: List[Tuple[float, float, float, float]],
    canvas_size_px: Tuple[int, int],
    scale_px_per_mm: float,
    origin_mm: Tuple[float, float],
    line_width_mm: float,
) -> np.ndarray:
    """Render expected extrusion as 2D bed-plane mask in pixels."""
    width_px, height_px = canvas_size_px
    mask = np.zeros((height_px, width_px), dtype=np.uint8)

    thickness = max(1, int(round(line_width_mm * scale_px_per_mm)))
    ox, oy = origin_mm

    for x1, y1, x2, y2 in segments_xy_mm:
        p1 = (int(round((x1 - ox) * scale_px_per_mm)), int(round((y1 - oy) * scale_px_per_mm)))
        p2 = (int(round((x2 - ox) * scale_px_per_mm)), int(round((y2 - oy) * scale_px_per_mm)))
        cv2.line(mask, p1, p2, 255, thickness=thickness, lineType=cv2.LINE_8)

    return mask


def largest_contour_from_mask(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def render_expected_side_profile_mask(
    layer_segments: Dict[int, List[Tuple[float, float, float, float, float]]],
    target_layer: int,
    xz_canvas_size_px: Tuple[int, int],
    scale_px_per_mm_x: float,
    scale_px_per_mm_z: float,
    x_origin_mm: float,
    z_origin_mm: float,
    line_width_mm: float,
) -> np.ndarray:
    """Render expected side silhouette in X-Z plane up to target layer."""
    width_px, height_px = xz_canvas_size_px
    mask = np.zeros((height_px, width_px), dtype=np.uint8)
    th_x = max(1, int(round(line_width_mm * scale_px_per_mm_x)))
    th_z = max(1, int(round(line_width_mm * scale_px_per_mm_z)))

    for lid, segs in layer_segments.items():
        if lid > target_layer:
            continue
        for x1, _y1, x2, _y2, z in segs:
            px1 = int(round((x1 - x_origin_mm) * scale_px_per_mm_x))
            px2 = int(round((x2 - x_origin_mm) * scale_px_per_mm_x))
            pz = int(round((z - z_origin_mm) * scale_px_per_mm_z))
            # Convert Z-up to image Y-down.
            py = height_px - 1 - pz
            cv2.line(mask, (px1, py), (px2, py), 255, thickness=th_x, lineType=cv2.LINE_8)
            cv2.circle(mask, (px1, py), th_z // 2, 255, thickness=-1)
            cv2.circle(mask, (px2, py), th_z // 2, 255, thickness=-1)
    return mask


def render_expected_perspective_view(
        layer_segments: Dict[int, List[Tuple[float, float, float, float, float]]],
        target_layer: int,
        canvas_size_px: Tuple[int, int],
        scale_px_per_mm: float,  # Базовый масштаб (например, 1 / 0.1185 ≈ 8.44)
        perspective_ratio: float,  # Твой коэффициент 0.40 (cos угла наклона)
        nozzle_anchor_px: float,  # Координата сопла по Y (634 px)
        x_origin_mm: float,
        y_origin_mm: float,
        z_origin_mm: float,
        line_width_mm: float,
) -> np.ndarray:
    """
    Рендерит профиль с учётом перспективы камеры.

    Математика проекции:
    Камера смотрит сбоку, но с возвышением.
    - Ось X (ширина) -> Горизонталь изображения (без искажений)
    - Ось Z (высота) -> Вертикаль изображения (сжимается на perspective_ratio)
    - Ось Y (глубина) -> Вертикаль изображения (смещает точки вниз, т.к. камера смотрит сверху)

    Формула:
    img_y = nozzle_y - (Z * scale * ratio + Y * scale * sin_alpha)
    где sin_alpha ≈ sqrt(1 - ratio^2)
    """
    width_px, height_px = canvas_size_px
    mask = np.zeros((height_px, width_px), dtype=np.uint8)

    thickness = max(1, int(round(line_width_mm * scale_px_per_mm)))

    # Вычисляем sin(угла) из cos(угла) = perspective_ratio
    # Если ratio=0.40, то угол ~66 градусов, sin ~0.92
    sin_alpha = np.sqrt(max(0.0, 1.0 - perspective_ratio ** 2))

    # Проходим по всем слоям до целевого (чтобы нарисовать "подложку" ниже)
    for lid, segs in layer_segments.items():
        if lid > target_layer:
            continue

        for x1, y1, x2, y2, z in segs:
            # 1. Считаем координаты относительно нуля (мм)
            dx1 = x1 - x_origin_mm
            dy1 = y1 - y_origin_mm
            dz1 = z - z_origin_mm

            dx2 = x2 - x_origin_mm
            dy2 = y2 - y_origin_mm
            dz2 = z - z_origin_mm  # Z одинаковый для сегмента слоя

            # 2. Проекция в пиксели (Матрица вида)

            # X -> просто в экран
            px1 = int(round(dx1 * scale_px_per_mm))
            px2 = int(round(dx2 * scale_px_per_mm))

            # Z и Y -> смешиваются в вертикальную координату экрана (V)
            # Z (высота) идет вверх от сопла (умножаем на -1, т.к. в картинках Y вниз)
            # Y (глубина) тоже влияет на вертикаль, т.к. камера смотрит сверху
            # Чем больше Y (дальше от камеры), тем ниже точка на экране

            # Компонента высоты
            vz1 = dz1 * perspective_ratio
            vy1 = dy1 * sin_alpha
            py1 = int(round(nozzle_anchor_px - (vz1 + vy1) * scale_px_per_mm))

            vz2 = dz2 * perspective_ratio
            vy2 = dy2 * sin_alpha
            py2 = int(round(nozzle_anchor_px - (vz2 + vy2) * scale_px_per_mm))

            # 3. Отрисовка (с проверкой границ для оптимизации)
            if 0 <= px1 < width_px or 0 <= px2 < width_px:
                if 0 <= py1 < height_px or 0 <= py2 < height_px:
                    cv2.line(mask, (px1, py1), (px2, py2), 255, thickness=thickness, lineType=cv2.LINE_AA)
                    # Рисуем точки в концах для сплошности
                    cv2.circle(mask, (px1, py1), thickness // 2 + 1, 255, -1)
                    cv2.circle(mask, (px2, py2), thickness // 2 + 1, 255, -1)

    return mask