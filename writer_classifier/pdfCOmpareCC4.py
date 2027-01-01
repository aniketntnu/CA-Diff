#!/usr/bin/env python3
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps   # ← THIS WAS MISSING
from scipy.ndimage import label

# ============================================================
#                      YOUR PATHS (HARD-CODED)
# ============================================================

#folder1 = "/cluster/datastore/aniketag/allData/CVL/allCrops_preprocess/"

folder1 = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/"
#folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/CVL/cvl"

folder2= "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/icprRebuital/"
output_pdf = "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/original_synthetic_IAM.pdf"

os.makedirs(os.path.dirname(output_pdf), exist_ok=True)

# ============================================================
#           EXACT SAME PARSING YOU WROTE
# ============================================================
def extract_key(filename):
    base = os.path.splitext(filename)[0]
    
    
    if "_" in base:
        return base.split("_")[0]
    else:
        return base.split(".")[0]

images1, images2 = {}, {}

print("Scanning original folder...")
for root, _, files in os.walk(folder1):
    for f in files:
        if f.lower().endswith(".png"):
            key = extract_key(f)
            if key not in images1:
                images1[key] = os.path.join(root, f)

print("Scanning synthetic folder...")
for root, _, files in os.walk(folder2):
    for f in files:
        if f.lower().endswith(".png"):
            key = extract_key(f)
            if key not in images2:
                images2[key] = os.path.join(root, f)

matched = list(set(images1.keys()) & set(images2.keys()))

print(f"\nFound {len(images1)} original images")
print(f"Found {len(images2)} synthetic images")
print(f"Found {len(matched)} matching pairs")

if not matched:
    print("No matches found!")
    exit(1)

selected = random.sample(matched, min(200, len(matched)))
print(f"Selected {len(selected)} random pairs for PDF\n")

# ============================================================
#           CONNECTED COMPONENTS
# ============================================================
def count_connected_components(pil_img):
    gray = np.array(pil_img.convert("L"))
    binary = gray < 255
    _, num_features = label(binary)
    return num_features

# ============================================================
#           SETTINGS
# ============================================================
BORDER = 8
TEXT_HEIGHT = 50

try:
    FONT = ImageFont.truetype("arial.ttf", 24)
except:
    FONT = ImageFont.load_default()

# ============================================================
#                   PROCESS PAIRS
# ============================================================
ROW_IMAGES = []

for idx, name in enumerate(selected, 1):
    print(f"Processing {idx}/{len(selected)}: {name}", end="\r")

    img1 = Image.open(images1[name]).convert("RGB")
    img2 = Image.open(images2[name]).convert("RGB")

    # Resize to same size (smallest common)
    w = min(img1.width, img2.width)
    h = min(img1.height, img2.height)
    img1 = img1.resize((w, h), Image.LANCZOS)
    img2 = img2.resize((w, h), Image.LANCZOS)

    # CC on original files
    cc1 = count_connected_components(Image.open(images1[name]))
    cc2 = count_connected_components(Image.open(images2[name]))

    # Border + label
    img1 = ImageOps.expand(img1, border=BORDER, fill="black")
    img2 = ImageOps.expand(img2, border=BORDER, fill="black")

    def add_label(img, text):
        canvas = Image.new("RGB", (img.width, img.height + TEXT_HEIGHT), "white")
        canvas.paste(img, (0, 0))
        d = ImageDraw.Draw(canvas)
        bbox = d.textbbox((0, 0), text, font=FONT)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        d.text(((img.width - tw)//2, img.height + (TEXT_HEIGHT - th)//2), text, fill="black", font=FONT)
        return canvas

    left  = add_label(img1, f"{name}_REAL     |     CC = {cc1}")
    right = add_label(img2, f"{name}_SYNTH    |     CC = {cc2}")

    # Combine side-by-side
    row_h = max(left.height, right.height)
    row = Image.new("RGB", (left.width + right.width, row_h), "white")
    row.paste(left,  (0, (row_h - left.height)//2))
    row.paste(right, (left.width, (row_h - right.height)//2))
    ROW_IMAGES.append(row)

print("\n\nBuilding PDF...")

# ============================================================
#                   FINAL PDF
# ============================================================
max_width = max(img.width for img in ROW_IMAGES)
header_h = 250
total_h = header_h + sum(img.height for img in ROW_IMAGES)

final = Image.new("RGB", (max_width, total_h), "white")
draw = ImageDraw.Draw(final)

# Header
header_lines = [
    "CVL HANDWRITING – ORIGINAL vs DIFFUSION-GENERATED",
    f"{len(ROW_IMAGES)} random matched pairs",
    f"Original : {folder1}",
    f"Synthetic: {folder2}",
    "CC = connected components count (higher = more noise dots)",
]
y = 30
for line in header_lines:
    bbox = draw.textbbox((0,0), line, font=FONT)
    draw.text(((max_width - (bbox[2]-bbox[0]))//2, y), line, fill="black", font=FONT)
    y += 40

# Paste rows (centered)
y_offset = header_h
for row in ROW_IMAGES:
    x_offset = (max_width - row.width) // 2
    final.paste(row, (x_offset, y_offset))
    y_offset += row.height

# Save
final.save(output_pdf, "PDF", resolution=150.0)
print(f"\nDONE! PDF created with {len(ROW_IMAGES)} pairs and CC counts")
print(f"→ {output_pdf}")