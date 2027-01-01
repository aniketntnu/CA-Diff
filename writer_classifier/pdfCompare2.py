import os
import random
from PIL import Image, ImageDraw, ImageFont

# ---------------- USER PATHS ----------------
#folder1 = "/cluster/datastore/aniketag/allData/CVL/allCrops_preprocess/"
#folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/CVL/cvl"

#folder1="/cluster/datastore/aniketag/allData/GNHK/allCrops_preprocess/"
#folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/GNHKPhase2/styleDiff/GNHKPhase2/"

folder1="/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/"
folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/SSAD/iam/"

output_pdf = "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf//IAM_comparison_output.pdf"


output_pdf = "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/IAM_original_synthetic.pdf"
os.makedirs("/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/", exist_ok=True)

images1, images2 = {}, {}

# ============================================================
#                 UNIFIED + ROBUST FILE PARSING
# ============================================================

def extract_key(filename):
    base = os.path.splitext(filename)[0]
    return base.split("_")[0]          # UNIVERSAL match key

# ---------------- READ FOLDER 1 ----------------
for root, _, files in os.walk(folder1):
    print("Reading folder1:", len(os.listdir(folder1)))
    for f in files:
        if f.lower().endswith(".png"):
            key = f.split(".png")[0] #extract_key(f)
            images1[key] = os.path.join(root, f)

# ---------------- READ FOLDER 2 ----------------
for root, _, files in os.walk(folder2):
    print("Reading folder2:", len(os.listdir(folder2)))

    for f in files:
        if f.lower().endswith(".png"):
            key = extract_key(f)
            key=f.split(".png")[0]
            images2[key] = os.path.join(root, f)

# ============================================================
#                       DEBUG PRINTS
# ============================================================
matched = list(set(images1.keys()) & set(images2.keys()))

print("🔥 DEBUG:")
print("Folder1 keys:", len(images1)," :", list(images1.keys())[:5])
print("Folder2 keys:", len(images2)," :", list(images2.keys())[:5])
print("Matched keys:", len(matched))

if len(matched) == 0:
    print("\n❌ ERROR: No matching filenames found between folders!")
    print("Fix filename parsing or send sample filenames.")
    exit()

selected = random.sample(matched, min(100, len(matched)))

# ============================================================
#                       CONSTANTS
# ============================================================
BORDER = 5
BORDER_COLOR = "black"
TEXT_HEIGHT = 30
HEADER_HEIGHT = 220   # space for header text

# ---------------- FONT ----------------
try:
    FONT = ImageFont.truetype("arial.ttf", 22)
except:
    FONT = ImageFont.load_default()


# ============================================================
#                       FUNCTIONS
# ============================================================

def add_border(img):
    bordered = Image.new(
        "RGB",
        (img.width + 2 * BORDER, img.height + 2 * BORDER),
        BORDER_COLOR,
    )
    bordered.paste(img, (BORDER, BORDER))
    return bordered


def add_label(img, text):
    labeled = Image.new("RGB", (img.width, img.height + TEXT_HEIGHT), "white")
    labeled.paste(img, (0, 0))
    draw = ImageDraw.Draw(labeled)

    bbox = draw.textbbox((0, 0), text, font=FONT)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    draw.text(
        ((img.width - w) // 2, img.height + (TEXT_HEIGHT - h) // 2),
        text,
        fill="black",
        font=FONT,
    )
    return labeled


ROW_IMAGES = []

# ============================================================
#                 PROCESS IMAGE PAIRS
# ============================================================
for name in selected:
    img1 = Image.open(images1[name]).convert("RGB")
    img2 = Image.open(images2[name]).convert("RGB")

    target_height = min(img1.height, img2.height)
    target_width = min(img1.width, img2.width)

    img1 = img1.resize((target_width, target_height))
    img2 = img2.resize((target_width, target_height))

    img1_b = add_border(img1)
    img2_b = add_border(img2)

    img1_labeled = add_label(img1_b, f"{name}_FOLDER1")
    img2_labeled = add_label(img2_b, f"{name}_FOLDER2")

    total_height = max(img1_labeled.height, img2_labeled.height)

    combined = Image.new(
        "RGB",
        (img1_labeled.width + img2_labeled.width, total_height),
        "white",
    )

    combined.paste(img1_labeled, (0, 0))
    combined.paste(img2_labeled, (img1_labeled.width, 0))

    ROW_IMAGES.append(combined)

# ============================================================
#                     FINAL PDF CANVAS
# ============================================================
total_height = HEADER_HEIGHT + sum(img.height for img in ROW_IMAGES)
max_width = max(img.width for img in ROW_IMAGES)

final_pdf = Image.new("RGB", (max_width, total_height), "white")
draw = ImageDraw.Draw(final_pdf)

# ============================================================
#                        HEADER TEXT
# ============================================================
header_text = (
    f"IMAGE COMPARISON REPORT\n\n"
    f"FOLDER 1 (LEFT COLUMN):\n{folder1}\n\n"
    f"FOLDER 2 (RIGHT COLUMN):\n{folder2}\n\n"
    f"Each row compares the SAME ID (matching before first '_')."
)

y_text = 10
for line in header_text.split("\n"):
    draw.text((10, y_text), line, fill="black", font=FONT)
    y_text += 28

# ============================================================
#                  PASTE IMAGES BELOW HEADER
# ============================================================
y_offset = HEADER_HEIGHT
for img in ROW_IMAGES:
    final_pdf.paste(img, (0, y_offset))
    y_offset += img.height

# ============================================================
#                        SAVE PDF
# ============================================================
final_pdf.save(output_pdf)

print(f"✅ PDF CREATED WITH HEADER + LABELS: {output_pdf}")
