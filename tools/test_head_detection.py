import cv2
import numpy as np
import json
import sys
from pathlib import Path


def compute_camera_params_from_head(frame, config):
    h_cfg = config.get('head_reference', {})
    lower_val = h_cfg.get('color_mask', {}).get('lower', [180, 180, 180])[0]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, lower_val, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Головка не найдена. Попробуй снизить color_mask.lower[0] до 150.")

    cnt = max(contours, key=cv2.contourArea)
    x, y, w_px, h_px = cv2.boundingRect(cnt)

    real_w = h_cfg.get('real_width_mm', 60.0)
    real_h = h_cfg.get('real_height_mm', 104.0)

    scale_x = w_px / real_w
    scale_y = h_px / real_h
    avg_scale = (scale_x + scale_y) / 2.0

    real_aspect = real_h / real_w
    img_aspect = h_px / w_px
    perspective_ratio = img_aspect / real_aspect

    nozzle_offset_mm = 15.0
    nozzle_y_px = int(y + h_px + nozzle_offset_mm * avg_scale)

    return {
        'scale_mm_per_px': 1.0 / avg_scale,
        'perspective_ratio': perspective_ratio,
        'nozzle_y_px': nozzle_y_px,
        'head_pixels': (w_px, h_px)
    }


if __name__ == "__main__":
    # Используем pathlib для безопасной работы с путями
    img_path = Path("samples/photo1.PNG")

    if not img_path.exists():
        print(f"❌ Файл не найден: {img_path.absolute()}")
        sys.exit(1)

    print(f"📷 Загружаю: {img_path}")
    frame = cv2.imread(str(img_path))

    if frame is None:
        print("❌ OpenCV не смог прочитать файл. Возможные причины:")
        print("   1. Файл повреждён или не является изображением")
        print("   2. Кириллица в пути ('пайтон') блокирует декодер OpenCV")
        print("   3. Неправильное расширение (например, .webp вместо .png)")
        sys.exit(1)

    try:
        with open("config2.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        params = compute_camera_params_from_head(frame, config)
        print("\n✅ Расчёт завершён успешно!")
        print("─" * 40)
        print(f"📏 Масштаб:          {params['scale_mm_per_px']:.4f} мм/пиксель")
        print(f"📐 Перспектива:      {params['perspective_ratio']:.2f} (1.00 = профиль)")
        print(f"📍 Сопло Y:          {params['nozzle_y_px']} px")
        print(f"📦 Головка:          {params['head_pixels'][0]}×{params['head_pixels'][1]} px")
        print("─" * 40)
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        sys.exit(1)