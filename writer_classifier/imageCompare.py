import os
import random
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# PATHS
# ============================================================
folders = [
    "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/",
    "/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModel/",
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/SSAD/iam/",
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/diffPen/",
    "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/oneDm/",   # ← NEW One-DM
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/styCrossAttentionTrain10HeadDiffPenGt_ckpt_diffPenGt/",
]

column_names = ["Original", "WordStylist", "SSAD", "DiffusionPen", "One-DM", "Ours"]

header_colors = [
    (255, 210, 210),
    (210, 255, 210),
    (210, 210, 255),
    (255, 230, 190),
    (200, 220, 255),   # One-DM
    (220, 220, 220),
]

output_image = "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/final_multi_column_image.png"

# ============================================================
# IMAGE PREAMBLES TO KEEP
# ============================================================
allowed_preambles = {
    "a01-000u-00-01", "a01-000u-01-02", "a01-000u-01-04", "a01-000u-01-05",
    "a06-025-02-06", "b06-075-00-00", "g06-037e-05-02", "g06-018f-03-00",
    "r06-049-03-04", "r06-049-05-05", "a03-080-09-00", "r02-038-01-01",
    "a01-091u-05-00", "g06-050j-03-02", "g06-011j-06-03", "m04-152-01-05",
    "a06-152-09-02", "g06-045b-00-06", "a01-026u-10-00", "n04-044-00-02",
    "b05-042-01-00", "b06-152-09-02"
}

# ============================================================
# TABLE PARAMETERS
# ============================================================
NUM_ROWS = 20
CELL_WIDTH = 260
CELL_HEIGHT = 90
HEADER_HEIGHT = 60
CELL_PADDING = 8
GRID_COLOR = (0, 0, 0)
BG_COLOR = (255, 255, 255)

try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
except:
    FONT = ImageFont.load_default()

# ============================================================
# KEY MATCHING
# ============================================================
def get_key(filename, idx):
    base = os.path.splitext(filename)[0]
    if idx == 1:
        return base.split("__")[0]
    if idx == 4:  # One-DM → preamble before _
        return base.split("_")[0]
    if idx == 5:
        return base.split("_")[0]
    return base

# ============================================================
# LOAD IMAGES
# ============================================================
images = [{} for _ in folders]

for idx, folder in enumerate(folders):
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".png"):
                images[idx][get_key(f, idx)] = os.path.join(root, f)

# ============================================================
# FIND COMMON KEYS (INCLUDING One-DM)
# ============================================================
common_keys = set(images[0].keys())
for i in range(1, len(images)):
    common_keys &= set(images[i].keys())

# ============================================================
# FILTER BY PREAMBLE
# ============================================================
filtered_keys = [
    k for k in common_keys
    if any(k.startswith(p) for p in allowed_preambles)
]

if not filtered_keys:
    raise RuntimeError("No common images matched the given preambles.")

selected = random.sample(filtered_keys, min(NUM_ROWS, len(filtered_keys)))

# ============================================================
# CREATE CANVAS
# ============================================================
num_cols = len(folders)
width = num_cols * CELL_WIDTH
height = HEADER_HEIGHT + NUM_ROWS * CELL_HEIGHT

canvas = Image.new("RGB", (width, height), BG_COLOR)
draw = ImageDraw.Draw(canvas)

# ============================================================
# DRAW HEADER
# ============================================================
for col in range(num_cols):
    x0 = col * CELL_WIDTH
    draw.rectangle(
        [x0, 0, x0 + CELL_WIDTH, HEADER_HEIGHT],
        fill=header_colors[col],
        outline=GRID_COLOR,
        width=2
    )
    tw, th = draw.textbbox((0, 0), column_names[col], font=FONT)[2:]
    draw.text(
        (x0 + (CELL_WIDTH - tw) // 2, (HEADER_HEIGHT - th) // 2),
        column_names[col],
        fill="black",
        font=FONT
    )

# ============================================================
# DRAW TABLE CELLS
# ============================================================
for row_idx, key in enumerate(selected):
    for col_idx in range(num_cols):
        x0 = col_idx * CELL_WIDTH
        y0 = HEADER_HEIGHT + row_idx * CELL_HEIGHT
        x1 = x0 + CELL_WIDTH
        y1 = y0 + CELL_HEIGHT

        draw.rectangle([x0, y0, x1, y1], outline=GRID_COLOR, width=2)

        img = Image.open(images[col_idx][key]).convert("RGB")

        scale = min(
            (CELL_WIDTH - 2 * CELL_PADDING) / img.width,
            (CELL_HEIGHT - 2 * CELL_PADDING) / img.height
        )
        new_w = int(img.width * scale)
        new_h = int(img.height * scale)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        px = x0 + (CELL_WIDTH - new_w) // 2
        py = y0 + (CELL_HEIGHT - new_h) // 2
        canvas.paste(img, (px, py))

# ============================================================
# SAVE
# ============================================================
os.makedirs(os.path.dirname(output_image), exist_ok=True)
canvas.save(output_image)

print("✅ FINAL IMAGE CREATED WITH One-DM COLUMN")
print(f"• Rows shown: {len(selected)}")
print(f"• Columns: {num_cols}")
print(f"• Output: {output_image}")
