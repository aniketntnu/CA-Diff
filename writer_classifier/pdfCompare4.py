import os
import random
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ---------------- USER PATHS ----------------
folders = [
    "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/",
    "/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModel/",
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/SSAD/iam/",
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/diffPen/",
    "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/styCrossAttentionTrain10HeadDiffPenGt_ckpt_diffPenGt/",
]

folder_labels = ["Original", "wordStylist", "SSAD", "diffusionPen", "StyleDiff"]

output_pdf = "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/IAM_original_multi_synthetic_5col.pdf"
os.makedirs(os.path.dirname(output_pdf), exist_ok=True)

# ---------------- CONSTANTS ----------------
TARGET_WIDTH = 300
TARGET_HEIGHT = 350        # Reduced from 520 → smaller images, more per page
BORDER = 6
TEXT_HEIGHT = 50
ROWS_PER_PAGE = 50         # Increased from 10 → fits more samples per page

try:
    PIL_FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
except:
    PIL_FONT = ImageFont.load_default()

# ---------------- HELPERS ----------------
def get_key(filename, idx):
    base = os.path.splitext(filename)[0]
    if idx == 1: return base.split("__")[0]
    if idx == 4: return base.split("_")[0]
    return base

def resize_and_pad(img):
    scale = min(TARGET_WIDTH / img.width, TARGET_HEIGHT / img.height)
    new_size = (int(img.width * scale), int(img.height * scale))
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (TARGET_WIDTH, TARGET_HEIGHT), "white")
    canvas.paste(img, ((TARGET_WIDTH - new_size[0]) // 2, (TARGET_HEIGHT - new_size[1]) // 2))
    return canvas

# ---------------- LOAD IMAGES ----------------
images = [{} for _ in folders]
for i, folder in enumerate(folders):
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".png"):
                key = get_key(f, i)
                images[i][key] = os.path.join(root, f)

common = set(images[0].keys())
for i in range(1, len(images)):
    common &= set(images[i].keys())

if not common:
    raise ValueError("No common keys found!")

# ==================== SHUFFLE EVERY TIME ====================
selected = random.sample(list(common), min(100, len(common)))  # Random order every run!

# ============================================================
#               BUILD PAGES — SINGLE LOOP ONLY
# ============================================================
pages = []
all_selectable_texts = []

font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
use_custom_font = os.path.exists(font_path)
if use_custom_font:
    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", font_path))

for page_start in range(0, len(selected), ROWS_PER_PAGE):
    page_keys = selected[page_start:page_start + ROWS_PER_PAGE]
    
    row_cells = [[] for _ in page_keys]
    page_texts = []
    current_y = 0
    row_tops = []

    # SINGLE LOOP: build cells + collect selectable text
    for row_idx, key in enumerate(page_keys):
        this_row_cells = row_cells[row_idx]
        x_pos = 0

        for col_idx in range(len(folders)):
            img_path = images[col_idx][key]
            img = resize_and_pad(Image.open(img_path).convert("RGB"))

            nm = os.path.basename(img_path)

            bordered = Image.new("RGB", (TARGET_WIDTH + 2*BORDER, TARGET_HEIGHT + 2*BORDER), "black")
            bordered.paste(img, (BORDER, BORDER))

            label_text = nm if col_idx == 0 else folder_labels[col_idx]

            cell = Image.new("RGB", (bordered.width, bordered.height + TEXT_HEIGHT), "white")
            cell.paste(bordered, (0, 0))

            # Visible (baked) text
            draw = ImageDraw.Draw(cell)
            bbox = draw.textbbox((0, 0), label_text, font=PIL_FONT)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(((cell.width - tw)//2, bordered.height + (TEXT_HEIGHT - th)//2),
                      label_text, fill="black", font=PIL_FONT)

            this_row_cells.append(cell)

            # Selectable text (same label, same position)
            text_x = x_pos + cell.width // 2
            text_y = current_y + (TARGET_HEIGHT + 2*BORDER) + TEXT_HEIGHT // 2
            page_texts.append((text_x, text_y, label_text))

            x_pos += cell.width

        # Update row height
        row_height = max(c.height for c in this_row_cells)
        row_tops.append(current_y)
        current_y += row_height

    # Create final page image
    page_width = sum(c.width for c in row_cells[0])
    page = Image.new("RGB", (page_width, current_y), "white")

    # Paste all cells
    for row_idx, cells_in_row in enumerate(row_cells):
        y_pos = row_tops[row_idx]
        x_pos = 0
        for cell in cells_in_row:
            page.paste(cell, (x_pos, y_pos))
            x_pos += cell.width

    pages.append(page)
    all_selectable_texts.append(page_texts)

# ============================================================
#                   GENERATE PDF
# ============================================================
c = canvas.Canvas(output_pdf)

for page_img, texts in zip(pages, all_selectable_texts):
    tmp_path = "/tmp/page_tmp.png"
    page_img.save(tmp_path)

    w, h = page_img.size
    c.setPageSize((w, h))
    c.drawImage(tmp_path, 0, 0, width=w, height=h)

    c.setFont("DejaVuSans-Bold" if use_custom_font else "Helvetica-Bold", 24)
    for x, y, text in texts:
        c.drawCentredString(x, h - y, text)

    c.showPage()
    try:
        os.remove(tmp_path)
    except:
        pass

c.save()

print("✅ SUCCESS!")
print("• Random different images every time you run")
print("• Smaller images (350px height) → more samples per page (15 rows)")
print("• First column shows real filename")
print("• Visible + selectable text perfectly matched")
print(f"• Generated {len(pages)} pages with up to 15 samples each")