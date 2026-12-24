"""Генерирует assets/icon.ico (многоразмерный) для ImageEnhancer.

Запуск: python scripts/make_icon.py
Нужен только Pillow (pip install pillow).
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "icon.ico"
SIZE = 256


def make_icon() -> Image.Image:
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Скруглённый квадрат с градиентом (тёмно-синий -> фиолетовый)
    for y in range(SIZE):
        t = y / (SIZE - 1)
        r = int(38 + (88 - 38) * t)
        g = int(64 + (52 - 64) * t)
        b = int(135 + (180 - 135) * t)
        d.line([(0, y), (SIZE, y)], fill=(r, g, b, 255))

    mask = Image.new("L", (SIZE, SIZE), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([8, 8, SIZE - 8, SIZE - 8], radius=52, fill=255)
    img.putalpha(mask)

    # «Кадр» с гористым пейзажем и блик-стрелка вверх
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([44, 92, SIZE - 44, 196], radius=16, fill=(240, 244, 255, 235))
    d.polygon([(56, 188), (104, 128), (138, 170), (162, 142), (200, 188)], fill=(46, 92, 190, 255))
    d.ellipse([160, 106, 184, 130], fill=(255, 196, 84, 255))
    d.rounded_rectangle([44, 92, SIZE - 44, 196], radius=16, outline=(255, 255, 255, 255), width=6)

    # Стрелка апскейла (вверх-вправо)
    arrow = [(150, 52), (212, 52), (212, 114), (192, 114), (192, 84), (152, 124),
             (138, 110), (178, 70), (150, 70)]
    d.polygon(arrow, fill=(255, 255, 255, 255))

    return img


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img = make_icon()
    img.save(OUT, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    # PNG-версия для README/окна
    img.save(OUT.with_suffix(".png"))
    print(f"OK: {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
