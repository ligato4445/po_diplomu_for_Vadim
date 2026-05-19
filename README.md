# Мониторинг 3D-печати для боковой камеры (X-Z профиль)

## Что изменено концептуально

Система переведена под расположение камеры сбоку у кромки стола.
Сравнение выполняется не по 2D-контуру слоя сверху, а по профилю в плоскости `X-Z`:
- ожидаемый профиль строится из G-code (накопление до целевого слоя);
- реальный профиль извлекается из кадра после вычитания фона;
- метрика отклонения: Hausdorff по верхней границе профиля, в мм.

## Ключевые команды

Установка:
```bash
pip install -r requirements.txt
```

Офлайн-рендер ожидаемого бокового профиля из G-code:
```bash
python main.py --mode render-ref --layer 10 --config config.json
```

Пакетный офлайн-рендер:
```bash
python tools/offline_render_batch.py --config config.json --start 0 --end 200 --step 10
```

Диагностика парсинга слоёв из G-code (Orca):
```bash
python tools/inspect_gcode_layers.py --gcode samples/my_print.gcode --max-layer 400
```

Runtime-мониторинг (с камерой):
```bash
python main.py --mode monitor --layer 10 --config config.json
```

## Настройки в config.json (важно)

- `geometry.homography_image_to_xz`: гомография кадра в плоскость X-Z.
- `geometry.scale_px_per_mm_x`, `geometry.scale_px_per_mm_z`: масштаб по осям.
- `geometry.xz_canvas_size_px`: размер X-Z канвы.
- `geometry.x_origin_mm`, `geometry.z_origin_mm`: начало координат X-Z.
- `paths.background_image_path`: фон именно для боковой камеры.

## Калибровка для боковой камеры

1. Зафиксировать камеру сбоку, без автоподстройки экспозиции/фокуса.
2. Снять шахматку для `K/dist`.
3. Поставить 4+ маркера, известные в координатах X-Z (например, по линейке и высоте).
4. Снять `homography_markers_side.jpg`.
5. Заполнить `homography_image_points_px` и `homography_world_points_mm` в системе X-Z.
6. Запустить:
```bash
python main.py --mode calibrate --config config.json
```

## Выходные данные

- `output/expected/*.png`: эталонные боковые профили из G-code.
- `output/overlays/*.png`: наложение профилей (зелёный ожидаемый, красный реальный).
- `output/metrics/*.json`: численные метрики отклонения.
- `logs/monitor.log`: события, ошибки, решения CONTINUE/PAUSE.
