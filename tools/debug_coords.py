import json
from pathlib import Path
from src.gcode_ref import parse_all_layers_segments

config_path = "config.json"
with open(config_path, 'r', encoding='utf-8-sig') as f:
    cfg = json.load(f)

gcode_path = cfg.get('paths', {}).get('gcode_path', 'samples/cube66.gcode')
layer_idx = 10  # Тестовый слой

layers = parse_all_layers_segments(gcode_path)

if layer_idx in layers:
    segs = layers[layer_idx]
    xs = [x for s in segs for x in [s[0], s[2]]]
    ys = [y for s in segs for y in [s[1], s[3]]]
    zs = [s[4] for s in segs]

    print(f"📊 Слой {layer_idx}:")
    print(f"   X: [{min(xs):.2f}, {max(xs):.2f}] мм")
    print(f"   Y: [{min(ys):.2f}, {max(ys):.2f}] мм  ← ВАЖНО!")
    print(f"   Z: {zs[0]:.2f} мм")
    print(f"   Сегментов: {len(segs)}")

    if min(ys) > 50:
        print(f"⚠️  Деталь печатается далеко от Y=0 (минимум {min(ys):.1f} мм)")
        print(f"💡 Попробуй установить y_origin_mm = {min(ys):.1f}")
else:
    print(f"❌ Слой {layer_idx} не найден. Доступны: {sorted(layers.keys())}")