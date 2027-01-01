import os
import random
from PIL import Image, ImageDraw, ImageFont

# ---------------- USER PATHS ----------------
folders = [
"/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/",
"/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModel/",
"/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/SSAD/iam/",
"/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/diffPen/",
"/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/styCrossAttentionTrain10HeadDiffPenGt_ckpt_diffPenGt/",
]

folder_labels = [
"Original",
"wordStylist",
"SSAD",
"diffusionPen",
"StyleDiff",
]

assert len(folders) == len(folder_labels)

output_pdf = "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/IAM_original_multi_synthetic_5col.pdf"
os.makedirs(os.path.dirname(output_pdf), exist_ok=True)

images = [{} for _ in folders]

# ============================================================
#                 SMART KEY EXTRACTION
# ============================================================
def get_key(filename, folder_idx):
    base = os.path.splitext(filename)[0]
    if folder_idx == 1:
        return base.split("__")[0] if "__" in base else base
    elif folder_idx == 4:
        return base.split("_")[0] if "_" in base else base
    else:
        return base

# ---------------- READ FOLDERS ----------------
for idx, folder in enumerate(folders):
    if not os.path.exists(folder):
        print(f"⚠️ Folder missing: {folder}")
        continue
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".png"):
                key = get_key(f, idx)
                images[idx][key] = os.path.join(root, f)

# ============================================================
#             FIND COMMON KEYS
# ============================================================
common_keys = set(images[0].keys())
for idx in range(1, len(folders)):
    common_keys &= set(images[idx].keys()) or common_keys

matched = list(common_keys)
selected = random.sample(matched, min(100, len(matched)))  # can increase freely

# ============================================================
#                       CONSTANTS
# ============================================================
NUM_COLUMNS = len(folders)

TARGET_WIDTH = 300
TARGET_HEIGHT = 520
BORDER = 6
TEXT_HEIGHT = 50
HEADER_HEIGHT = 280
ROW_SPACING = 40
ROWS_PER_PAGE = 10        # <<< KEY CHANGE (controls pagination)

try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
except:
    FONT = ImageFont.load_default()

# ============================================================
#                  RESIZE + PAD FUNCTION
# ============================================================
def resize_and_pad(img, target_w, target_h):
    scale = min(target_w / img.width, target_h / img.height)
    new_w = int(img.width * scale)
    new_h = int(img.height * scale)
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_w, target_h), "white")
    canvas.paste(resized, ((target_w - new_w)//2, (target_h - new_h)//2))
    return canvas

# ============================================================
#                       BUILD ROWS
# ============================================================
ROW_IMAGES = []

for name in selected:
    final_columns = []

    for idx in range(NUM_COLUMNS):
        if name not in images[idx]:
            continue

        img = Image.open(images[idx][name]).convert("RGB")
        img = resize_and_pad(img, TARGET_WIDTH, TARGET_HEIGHT)

        bordered = Image.new(
            "RGB",
            (TARGET_WIDTH + 2*BORDER, TARGET_HEIGHT + 2*BORDER),
            "black",
        )
        bordered.paste(img, (BORDER, BORDER))

        label = f"{folder_labels[idx]} ({name})" if idx == 0 else folder_labels[idx]
        labeled = Image.new(
            "RGB",
            (bordered.width, bordered.height + TEXT_HEIGHT),
            "white",
        )
        labeled.paste(bordered, (0, 0))

        draw = ImageDraw.Draw(labeled)
        bbox = draw.textbbox((0, 0), label, font=FONT)
        w, h = bbox[2]-bbox[0], bbox[3]-bbox[1]
        draw.text(
            ((labeled.width - w)//2, bordered.height + (TEXT_HEIGHT-h)//2),
            label,
            fill="black",
            font=FONT,
        )

        final_columns.append(labeled)

    row_width = sum(c.width for c in final_columns)
    row_height = max(c.height for c in final_columns)
    row = Image.new("RGB", (row_width, row_height), "white")

    x = 0
    for col in final_columns:
        row.paste(col, (x, (row_height-col.height)//2))
        x += col.width

    ROW_IMAGES.append(row)

# ============================================================
#                     CREATE MULTI-PAGE PDF
# ============================================================
PAGES = []

for page_idx in range(0, len(ROW_IMAGES), ROWS_PER_PAGE):
    page_rows = ROW_IMAGES[page_idx:page_idx + ROWS_PER_PAGE]

    page_height = HEADER_HEIGHT + sum(r.height for r in page_rows) + ROW_SPACING*(len(page_rows)-1)
    page_width = max(r.width for r in page_rows)

    canvas = Image.new("RGB", (page_width, page_height), "white")
    draw = ImageDraw.Draw(canvas)

    header_lines = [
        "IAM HANDWRITING SYNTHESIS COMPARISON",
        f"{NUM_COLUMNS} Methods Side-by-Side",
        f"Samples {page_idx+1}–{page_idx+len(page_rows)} of {len(ROW_IMAGES)}",
    ]

    y = 30
    for line in header_lines:
        draw.text((30, y), line, fill="black", font=FONT)
        y += 34

    y_offset = HEADER_HEIGHT
    for row in page_rows:
        canvas.paste(row, ((page_width-row.width)//2, y_offset))
        y_offset += row.height + ROW_SPACING

    PAGES.append(canvas)

# ============================================================
#                     SAVE PDF (MULTI-PAGE)
# ============================================================
PAGES[0].save(
    output_pdf,
    save_all=True,
    append_images=PAGES[1:],
    resolution=200.0,
)

print("✅ MULTI-PAGE PDF CREATED")
print(f"   File: {output_pdf}")
print(f"   Rows per page: {ROWS_PER_PAGE}")
print(f"   Total pages: {len(PAGES)}")
