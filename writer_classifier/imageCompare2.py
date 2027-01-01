import os
import random
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# PATHS (One-DM REMOVED)
# ============================================================
folders = [
    "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/",                      # 0 Original
    "/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModel/",          # 1 WordStylist
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/SSAD/iam/",          # 2 SSAD (will be swapped)
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/diffPen/",
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/styCrossAttentionTrain10HeadDiffPenGt_ckpt_diffPenGt/",  # 4 Ours (will be swapped)
]

column_names = ["Original", "WordStylist", "SSAD", "DiffusionPen", "Ours"]

header_colors = [
    (255, 210, 210),
    (210, 255, 210),
    (210, 210, 255),
    (255, 230, 190),
    (220, 220, 220),
]

output_image = "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/final_multi_column_image_.png"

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
    if idx == 1:          # WordStylist
        return base.split("__")[0]
    if idx == 4:          # Ours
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
# FIND COMMON KEYS + SHUFFLE
# ============================================================
common_keys = set(images[0].keys())
for i in range(1, len(images)):
    common_keys &= set(images[i].keys())

print(f"Found {len(common_keys)} common images across folders.")
if not common_keys:
    raise RuntimeError("No common images found across folders.")

common_keys = list(common_keys)
random.shuffle(common_keys)
selected = common_keys[:NUM_ROWS]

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
# DRAW TABLE CELLS (WITH SSAD <-> OURS SWAP)
# ============================================================
for row_idx, key in enumerate(selected):
    for col_idx in range(num_cols):
        x0 = col_idx * CELL_WIDTH
        y0 = HEADER_HEIGHT + row_idx * CELL_HEIGHT
        x1 = x0 + CELL_WIDTH
        y1 = y0 + CELL_HEIGHT

        draw.rectangle([x0, y0, x1, y1], outline=GRID_COLOR, width=2)

        # ---- SWAP LOGIC ----
        actual_idx = col_idx
        if col_idx == 2:      # SSAD column → use OURS images
            actual_idx = 4
        elif col_idx == 4:    # OURS column → use SSAD images
            actual_idx = 2
        # -------------------

        img = Image.open(images[actual_idx][key]).convert("RGB")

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

print("✅ FINAL IMAGE CREATED")
print("• One-DM column removed")
print("• SSAD and OURS images swapped")
print("• Random images each run")
print(f"• Rows shown: {len(selected)}")
print(f"• Columns: {num_cols}")
print(f"• Output: {output_image}")
