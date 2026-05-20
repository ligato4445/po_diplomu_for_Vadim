from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from src.calibration import run_full_calibration
from src.config_utils import load_config
from src.control import (
    save_diagnostic_image,
    save_metrics_json,
    send_pause_command,
    setup_logging,
    timestamp_tag,
)
from src.gcode_ref import largest_contour_from_mask
from src.vision import (
    capture_frame,
    extract_real_contour,
    overlay_profiles,
    profile_distance_px,
    extract_upper_profile,
    undistort_frame,
    warp_to_bed_plane,
)
from src.gcode_ref import parse_all_layers_segments, render_expected_side_profile_mask


def _load_mats(cfg):
    K = np.array(cfg["camera"]["camera_matrix"], dtype=np.float64)
    dist = np.array(cfg["camera"]["dist_coeffs"], dtype=np.float64)
    H = np.array(cfg["geometry"]["homography_image_to_xz"], dtype=np.float64)
    return K, dist, H


def monitor_layer(config_path: str, layer_idx: int) -> bool:
    cfg = load_config(config_path)
    setup_logging(cfg["paths"]["log_file"], cfg["runtime"]["log_level"])

    K, dist, H = _load_mats(cfg)
    scale_x = float(cfg["geometry"]["scale_px_per_mm_x"])
    scale_z = float(cfg["geometry"]["scale_px_per_mm_z"])
    px_to_mm = 1.0 / min(scale_x, scale_z)

    width_px = int(cfg["geometry"]["xz_canvas_size_px"][0])
    height_px = int(cfg["geometry"]["xz_canvas_size_px"][1])

    try:
        frame = capture_frame(
            cfg["camera"]["camera_id"],
            cfg["camera"]["capture_width"],
            cfg["camera"]["capture_height"],
        )
    except Exception as e:
        logging.exception("capture_failed")
        raise RuntimeError("Camera frame capture failed") from e

    und = undistort_frame(frame, K, dist)
    warped = warp_to_bed_plane(und, H, (width_px, height_px))

    bg_img = cv2.imread(cfg["paths"]["background_image_path"])
    if bg_img is None:
        raise FileNotFoundError("Background image not found.")

    bg_und = undistort_frame(bg_img, K, dist)
    bg_warped = warp_to_bed_plane(bg_und, H, (width_px, height_px))

    real_contour, dbg = extract_real_contour(
        warped_frame=warped,
        warped_background=bg_warped,
        adaptive_block_size=cfg["vision"]["adaptive_block_size"],
        adaptive_c=cfg["vision"]["adaptive_c"],
        morph_kernel=cfg["vision"]["morph_kernel"],
        canny_low=cfg["vision"]["canny_low"],
        canny_high=cfg["vision"]["canny_high"],
        min_area_px=cfg["vision"]["min_contour_area_px"],
    )

    ts = timestamp_tag()
    if real_contour is None:
        logging.warning("no_real_contour_detected layer=%d", layer_idx)
        save_diagnostic_image(Path(cfg["paths"]["diagnostics_dir"]) / f"{ts}_layer{layer_idx}_edges.png", dbg["edges"])
        return True  # Skip layer, do not pause blindly.

    try:
        all_segments = parse_all_layers_segments(cfg["paths"]["gcode_path"])
    except Exception as e:
        logging.exception("gcode_parse_failed")
        raise RuntimeError("Failed to parse G-code") from e

    line_w = float(cfg["print"]["nozzle_diameter_mm"]) * float(cfg["print"]["line_width_factor"])
    exp_mask = render_expected_side_profile_mask(
        layer_segments=all_segments,
        target_layer=layer_idx,
        xz_canvas_size_px=(width_px, height_px),
        scale_px_per_mm_x=scale_x,
        scale_px_per_mm_z=scale_z,
        x_origin_mm=float(cfg["geometry"]["x_origin_mm"]),
        z_origin_mm=float(cfg["geometry"]["z_origin_mm"]),
        line_width_mm=line_w,
    )
    expected_contour = largest_contour_from_mask(exp_mask)
    if expected_contour is None:
        logging.warning("expected_profile_missing layer=%d", layer_idx)
        return True

    real_mask = np.zeros((height_px, width_px), dtype=np.uint8)
    cv2.drawContours(real_mask, [real_contour], -1, 255, thickness=cv2.FILLED)
    expected_profile = extract_upper_profile(exp_mask)
    real_profile = extract_upper_profile(real_mask)
    if expected_profile.size == 0 or real_profile.size == 0:
        logging.warning("profile_extraction_failed layer=%d", layer_idx)
        return True

    dev_px = profile_distance_px(expected_profile, real_profile)
    dev_mm = dev_px * px_to_mm

    overlay = overlay_profiles(warped, expected_profile, real_profile)

    payload = {
        "layer_idx": layer_idx,
        "deviation_px": dev_px,
        "deviation_mm": dev_mm,
        "threshold_mm": cfg["runtime"]["deviation_threshold_mm"],
        "status": "pause" if dev_mm > cfg["runtime"]["deviation_threshold_mm"] else "ok",
    }

    save_metrics_json(Path(cfg["paths"]["metrics_dir"]) / f"{ts}_layer{layer_idx}.json", payload)
    save_diagnostic_image(Path(cfg["paths"]["overlays_dir"]) / f"{ts}_layer{layer_idx}_overlay.png", overlay)

    if dev_mm > cfg["runtime"]["deviation_threshold_mm"]:
        logging.error("deviation_exceeded layer=%d dev_mm=%.4f", layer_idx, dev_mm)
        send_pause_command(cfg)
        return False

    logging.info("layer_ok layer=%d dev_mm=%.4f", layer_idx, dev_mm)
    return True


def render_reference_layer(config_path: str, layer_idx: int, output_path: str | None = None) -> Path:
    """Рендерит эталонный вид слоя с учётом перспективы камеры (3D проекция)."""
    import json
    import cv2
    from pathlib import Path
    from src.gcode_ref import parse_all_layers_segments, render_accumulated_silhouette, largest_contour_from_mask

    # 1. Загружаем основной конфиг
    cfg = load_config(config_path)

    # 2. Загружаем config2.json с параметрами калибровки по головке
    calib_cfg = {}
    calib_path = Path(config_path).parent / "config2.json"
    if calib_path.exists():
        with open(calib_path, 'r', encoding='utf-8-sig') as f:
            calib_cfg = json.load(f)

    # 3. Извлекаем параметры перспективы
    head_calib = calib_cfg.get('head_reference', {})

    # Масштаб: мм в одном пикселе (инвертируем для рендера)
    scale_mm_per_px = head_calib.get('scale_mm_per_px', 0.1185)
    scale_px_per_mm = 1.0 / scale_mm_per_px

    # Перспектива: 0.40 = камера смотрит сильно сверху
    perspective_ratio = head_calib.get('perspective_ratio', 0.40)

    # Позиция сопла (якорь по вертикали в пикселях)
    nozzle_y = head_calib.get('nozzle_y_px', 634)

    # Параметры принтера и камеры
    printer = cfg.get('print', {})
    camera = cfg.get('camera', {})

    nozzle_diameter = printer.get('nozzle_diameter_mm', 0.4)
    line_width_mm = nozzle_diameter * printer.get('line_width_factor', 1.2)

    # Размер холста = размер кадра камеры (важно для совпадения координат!)
    canvas_w = camera.get('capture_width', 1161)
    canvas_h = camera.get('capture_height', 678)

    # 4. Парсим G-code
    gcode_path = cfg.get('paths', {}).get('gcode_path', 'samples/NIKITA127.gcode')
    layers = parse_all_layers_segments(gcode_path)

    if layer_idx not in layers:
        available = sorted(layers.keys())
        raise RuntimeError(f"Layer {layer_idx} not found. Available: {available}")

    # 5. Рендерим с перспективой (НОВАЯ ФУНКЦИЯ!)
    expected_mask = render_accumulated_silhouette(
        layer_segments=layers,
        target_layer=layer_idx,
        canvas_size_px=(1920, 1080),  # Твое разрешение
        scale_px_per_mm=scale_px_per_mm,
        perspective_ratio=perspective_ratio,
        nozzle_anchor_px=nozzle_y,
        x_origin_mm=110.0,
        y_origin_mm=105.0,
        z_origin_mm=0.0,
        line_width_mm=line_width_mm
    )

    # 6. Визуализация (контур зеленым)
    contour = largest_contour_from_mask(expected_mask)
    vis = cv2.cvtColor(expected_mask, cv2.COLOR_GRAY2BGR)
    if contour is not None:
        cv2.drawContours(vis, [contour], -1, (0, 255, 0), 2)

    # 7. Сохранение
    if output_path is None:
        out = Path("output/expected") / f"layer_{layer_idx:05d}_perspective.png"
    else:
        out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), vis)

    return out
def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic 3D print layer geometry monitor")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--mode", choices=["calibrate", "monitor", "render-ref"], required=True)
    parser.add_argument("--layer", type=int, default=0, help="Layer index to monitor")
    parser.add_argument("--out", default=None, help="Output file path for render-ref mode")
    args = parser.parse_args()

    if args.mode == "calibrate":
        run_full_calibration(args.config)
        print("Calibration completed and saved to config.")
        return
    if args.mode == "render-ref":
        out = render_reference_layer(args.config, args.layer, args.out)
        print(f"REFERENCE_RENDERED {out}")
        return

    ok = monitor_layer(args.config, args.layer)
    print("CONTINUE" if ok else "PAUSE")


if __name__ == "__main__":
    main()
