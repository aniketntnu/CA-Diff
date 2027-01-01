import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime

def stack_images_from_single_folder(image_dir, output_dir, border_color=(0, 0, 0), border_thickness=2, noImagesCount=10):
    """
    Stacks images from a single folder (e.g., your method's output) horizontally and vertically,
    and saves them with unique filenames to avoid overwriting.

    Parameters:
        image_dir (str): Directory containing the images from the single folder (your method).
        output_dir (str): Directory to save the final stacked images.
        noImagesCount (int): Number of images per row.
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Get all image filenames
    all_images = sorted([img for img in os.listdir(image_dir) if img.endswith('.png')])

    #all_images = sorted([img for img in os.listdir(image_dir) if img.endswith('.jpg')])


    random.shuffle(all_images)
    all_images = all_images[:100]  # Select a subset of images if needed
    print(f"Total Images Found: {len(all_images)}")

    horizontally_stacked_rows = []

    # Stack images horizontally row by row
    for i in range(0, len(all_images), noImagesCount):
        current_images = all_images[i:i + noImagesCount]
        if len(current_images) < noImagesCount:
            print(f"Skipping row due to insufficient images: {current_images}")
            continue

        # Load images
        images = [Image.open(os.path.join(image_dir, img)) for img in current_images]

        # Resize images to have the same height (keeping aspect ratio)
        height = min(img.height for img in images)
        images = [img.resize((int(img.width * (height / img.height)), height)) for img in images]

        # Horizontally stack the images
        stacked_row = np.hstack([np.array(img) for img in images])
        horizontally_stacked_rows.append(Image.fromarray(stacked_row))

    # Check if there are valid rows
    if not horizontally_stacked_rows:
        print("No valid image groups found.")
        return

    # Calculate dimensions for the header and rows
    single_width = horizontally_stacked_rows[0].width
    single_height = horizontally_stacked_rows[0].height
    header_height = 60  # Height for the header row
    total_height = single_height * len(horizontally_stacked_rows) + header_height

    # Create a blank canvas for the final image
    final_image = Image.new("RGB", (single_width, total_height), color=(255, 255, 255))

    # Draw headers with background colors (no border)
    draw = ImageDraw.Draw(final_image)
    font = ImageFont.truetype("./DejaVuSans-Bold.ttf", 24)  # Larger bold font
    #header = "CVL data by Proposed Method"
    #header = "Norwegian data by Proposed Method"
    header = "IAM data by Proposed Method"


    bg_color = (200, 200, 255)  # Light blue
    draw.rectangle([(0, 0), (single_width, header_height)], fill=bg_color)
    draw.text((single_width // 2, header_height // 2), header, fill="black", anchor="mm", font=font)

    # Paste each row of images below the header
    y_offset = header_height
    for row_img in horizontally_stacked_rows:
        final_image.paste(row_img, (0, y_offset))
        y_offset += single_height

    # Generate a unique filename with timestamp and random number
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    random_number = random.randint(1000, 9999)
    lang = "CVL"
    lang = "IAM"
    output_path = os.path.join(output_dir, f"stacked_image_{timestamp}_{random_number}_{lang}.png")

    # Save the final image
    final_image.save(output_path)
    print(f"Final image saved to: {output_path}")

# Example usage

indx = 1
basePath = ["/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/norwegian//",
            "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/",
            "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/"][indx]
folder11 = basePath + ["styCrossAttentionTrain10Head3","styCrossAttentionTrain10Head",
                       "/styCrossAttentionTrain10Head/"][indx]
output_dir = "./final_stacked_images/"

print("\n\t fraom folder:",os.path.isdir(folder11))
print("\n\t folder11:",folder11)

stack_images_from_single_folder(
    image_dir=folder11,
    output_dir=output_dir,
    border_thickness=1,  # Keeping it for header only
    noImagesCount=10
)

# /cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff