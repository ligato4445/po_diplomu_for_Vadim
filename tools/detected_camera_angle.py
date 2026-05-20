#!/usr/bin/env python3
"""
Автоматическое определение угла наклона камеры (Roll) по фото.
Использует детекцию горизонтальных линий (направляющие принтера)
и вычисляет угол коррекции для выравнивания изображения.
Результат сохраняется в config2.json.
"""

import cv2
import numpy as np
import json
import argparse
from pathlib import Path


def detect_roll_angle(image_path: str) -> tuple[float, np.ndarray, list[float]]:
    """Возвращает (угол_коррекции, исходное_изображение, список_углов_линий)"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Изображение не найдено: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Сглаживание для подавления шума
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Детекция краёв
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)

    # Вероятностное преобразование Хафа для поиска отрезков
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180,
                            threshold=100, minLineLength=80, maxLineGap=15)

    angles = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Угол отрезка в градусах (учитываем, что Y в изображении растёт вниз)
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Нормализация в диапазон [-90, 90]
            if angle > 90: angle -= 180
            if angle < -90: angle += 180

            # Берём только линии, близкие к горизонтали (допуск ±25°)
            if -25 <= angle <= 25:
                angles.append(angle)

    if not angles:
        print("⚠️ Не удалось найти достаточно горизонтальных линий. Проверяю освещение и контраст.")
        return 0.0, img, []

    # Медиана устойчивее среднего к выбросам
    median_tilt = np.median(angles)
    # Угол коррекции противоположен наклону
    correction_angle = -median_tilt

    return correction_angle, img, angles


def save_calibration(correction_angle: float, detected_tilt: float, output_path: str = "config2.json"):
    """Сохраняет параметры калибровки в config2.json, не перезаписывая остальное."""
    config_path = Path(output_path)

    # Загружаем существующий или создаём новый
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        config = {}

    # Добавляем/обновляем блок калибровки
    config['camera_calibration'] = {
        "roll_correction_angle_deg": float(correction_angle),
        "detected_horizontal_tilt_deg": float(detected_tilt),
        "method": "HoughLinesP_horizontal_dominant",
        "note": "Применяй этот угол через cv2.getRotationMatrix2D() к каждому кадру перед обработкой",
        "status": "auto_detected"
    }

    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"✅ Параметры сохранены в {config_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Автоопределение угла наклона камеры")
    parser.add_argument("--image", type=str, required=True, help="Путь к фото камеры")
    parser.add_argument("--output", type=str, default="config2.json", help="Файл для сохранения")
    args = parser.parse_args()

    print(f" Анализирую: {args.image}")
    try:
        correction, img, raw_angles = detect_roll_angle(args.image)
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return

    tilt = np.median(raw_angles) if raw_angles else 0.0
    print(f"📐 Обнаруженный наклон: {tilt:.2f}°")
    print(f"🔄 Рекомендуемая коррекция: {correction:.2f}°")

    # Визуализация: применяем поворот
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, correction, 1.0)
    corrected = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    cv2.imshow("Original (Tilted)", img)
    cv2.imshow(f"Corrected (Rotate {correction:.1f}°)", corrected)
    print("💡 Закрой окна просмотра, чтобы продолжить...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    save_calibration(correction, tilt, args.output)
    print(" Готово. Используй angle из config2.json в pipeline обработки кадров.")


if __name__ == "__main__":
    main()