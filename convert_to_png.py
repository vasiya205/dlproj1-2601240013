# Helper: converts every JPG/JPEG/BMP/WEBP image inside dataset/ into PNG
# (same file name, .png extension) and deletes the old file.
# Run once after you copy your 20 Kaggle images into the dataset folders:
#   .\.venv\Scripts\python.exe convert_to_png.py
from pathlib import Path
from PIL import Image

CLASSES = ["non_defective", "defective"]
NEEDED = {"train": 8, "test": 2}

for file in Path("dataset").rglob("*"):
    if file.suffix.lower() in (".jpg", ".jpeg", ".bmp", ".webp"):
        Image.open(file).convert("RGB").save(file.with_suffix(".png"))
        file.unlink()
        print(f"Converted: {file.as_posix()} -> {file.with_suffix('.png').name}")

# Check the counts: 8 train + 2 test PNG images in each class folder.
all_ok = True
for split, need in NEEDED.items():
    for name in CLASSES:
        count = len(list((Path("dataset") / split / name).glob("*.png")))
        status = "OK" if count == need else f"WRONG (need {need})"
        all_ok &= count == need
        print(f"dataset/{split}/{name}: {count} PNG images  {status}")
print("All 20 images ready!" if all_ok else "Please fix the folders marked WRONG.")
