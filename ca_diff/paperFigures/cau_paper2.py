import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime

def stack_mixed_images_with_labels(output_dir, no_per_column=10):
    os.makedirs(output_dir, exist_ok=True)

    # Dataset paths
    paths = {
        "StyleDiff": "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/styCrossAttentionTrain10Head",
        "CVL": "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/styCrossAttentionTrain10Head/",
        "Norwegian": "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/norwegian/styCrossAttentionTrain10Head/"
    }

    # Step 1: Count and display image availability
    min_images = float('inf')
    valid_exts = ('.png', '.jpg', '.jpeg')

    for key, path in paths.items():
        if not os.path.isdir(path):
            print(f"[ERROR] Folder not found: {path}")
            return
        count = len([f for f in os.listdir(path) if f.lower().endswith(valid_exts)])
        print(f"{key}: {count} images found (.png/.jpg)")
        min_images = min(min_images, count)

    # Compute max possible `no_per_column`
    usable_images = min(min_images, 2 * no_per_column)
    actual_per_column = usable_images // 2
    if actual_per_column < no_per_column:
        print(f"[WARNING] Reducing per-column image count to {actual_per_column} due to limited data")

    # Step 2: Sample images
    samples = {}
    for key, path in paths.items():
        files = sorted([img for img in os.listdir(path) if img.lower().endswith(valid_exts)])
        random.shuffle(files)
        samples[key] = files[:2 * actual_per_column]

    column_sources = [
        ("StyleDiff", 0), ("StyleDiff", 1),
        ("CVL", 0), ("CVL", 1),
        ("Norwegian", 0), ("Norwegian", 1)
    ]

    rows = []
    image_widths = []

    for i in range(actual_per_column):
        row_images = []
        for dataset, _ in column_sources:
            img_path = os.path.join(paths[dataset], samples[dataset].pop(0))
            img = Image.open(img_path).convert("RGB")
            row_images.append(img)

        # Resize to same height
        height = min(img.height for img in row_images)
        row_images = [img.resize((int(img.width * (height / img.height)), height)) for img in row_images]
        image_widths = [img.width for img in row_images]
        stacked_row = np.hstack([np.array(img) for img in row_images])
        rows.append(Image.fromarray(stacked_row))

    if not rows:
        print("No rows formed.")
        return

    single_width = rows[0].width
    single_height = rows[0].height
    header_height = 100
    total_height = header_height + single_height * len(rows)
    final_image = Image.new("RGB", (single_width, total_height), color=(255, 255, 255))

    draw = ImageDraw.Draw(final_image)
    font = ImageFont.truetype("./DejaVuSans-Bold.ttf", 24)

    # Title
    draw.rectangle([(0, 0), (single_width, 40)], fill=(200, 200, 255))
    title = "" #"2 Columns Each: IAM (StyleDiff), CVL, Norwegian"
    draw.text((single_width // 2, 20), title, fill="black", anchor="mm", font=font)

    # Column labels
    column_labels = ["IAM", "IAM", "CVL", "CVL", "Norwegian", "Norwegian"]
    x_pos = 0
    for i, label in enumerate(column_labels):
        col_width = image_widths[i]
        draw.text((x_pos + col_width // 2, 70), label, fill="black", anchor="mm", font=font)
        x_pos += col_width

    # Paste image rows
    y_offset = header_height
    for row in rows:
        final_image.paste(row, (0, y_offset))
        y_offset += single_height

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"mixed_stack_labeled_{timestamp}.png")
    final_image.save(output_path)
    print(f"Saved: {output_path}")

# Run
stack_mixed_images_with_labels(output_dir="./final_stacked_images1/")
