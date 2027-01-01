import os
import random
from PIL import Image, ImageDraw

#folder1 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/cvlMidLayerDeactivate"
#folder1= "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/CVL/"
#folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/CVL/cvl"

folder1="/cluster/datastore/aniketag/allData/GNHK/allCrops_preprocess/"
#folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/GNHKPhase2/styleDiff/GNHKPhase2/"
folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/GNHKPhase2/Diffpen/GNHKPhase2/"
output_pdf = "/cluster/datastore/aniketag/writerClassification/writer-identification/pdf//gnhk_comparison_diffPen.pdf"
os.makedirs("/cluster/datastore/aniketag/writerClassification/writer-identification/pdf/", exist_ok=True)

images1, images2 = {}, {}

for root, _, files in os.walk(folder1):
    for f in files:
        if f.lower().endswith(".png"):
            images1[f.split(".png")[0]] = os.path.join(root, f)
            #images1[f.split("_")[0]] = os.path.join(root, f)


for root, _, files in os.walk(folder2):
    for f in files:
        if f.lower().endswith(".png"):
            # "_".join(a.split("_")[:-1])
            
            images2[f.split(".png")[0]] = os.path.join(root, f)

            #images2["_".join(f.split("_")[:-1])] = os.path.join(root, f)

            #images2[f.split("_")[0]] = os.path.join(root, f)
            #images2[f.split(".png")[0]] = os.path.join(root, f)

print("\n\t images1:", len(images1))
print("\n\t images2:", len(images2))

matched = list(set(images1.keys()) & set(images2.keys()))
print("\n\t matched:", len(matched))
selected = random.sample(matched, min(100, len(matched)))


BORDER = 5
BORDER_COLOR = "black"
ROW_IMAGES = []

for name in selected:
    img1 = Image.open(images1[name]).convert("RGB")
    img2 = Image.open(images2[name]).convert("RGB")

    # ✅ FORCE SAME SIZE
    target_height = min(img1.height, img2.height)
    target_width = min(img1.width, img2.width)
    img1 = img1.resize((target_width, target_height))
    img2 = img2.resize((target_width, target_height))

    # ✅ DRAW BORDER AROUND EACH IMAGE
    def add_border(img):
        bordered = Image.new("RGB",
                             (img.width + 2*BORDER, img.height + 2*BORDER),
                             BORDER_COLOR)
        bordered.paste(img, (BORDER, BORDER))
        return bordered

    img1_b = add_border(img1)
    img2_b = add_border(img2)

    # ✅ PLACE SIDE BY SIDE
    combined = Image.new("RGB",
                         (img1_b.width + img2_b.width, img1_b.height),
                         "white")
    combined.paste(img1_b, (0, 0))
    combined.paste(img2_b, (img1_b.width, 0))

    ROW_IMAGES.append(combined)

# ✅ STACK ROWS INTO PDF
total_height = sum(img.height for img in ROW_IMAGES)
max_width = max(img.width for img in ROW_IMAGES)
final_pdf = Image.new("RGB", (max_width, total_height), "white")

y_offset = 0
for img in ROW_IMAGES:
    final_pdf.paste(img, (0, y_offset))
    y_offset += img.height

final_pdf.save(output_pdf)
print(f"✅ PDF CREATED WITH SEPARATE IMAGE BORDERS: {output_pdf}")
