
from PIL import Image

import os
from PIL import Image

def convert_tiff_to_png(tiff_path, png_path):
    try:
        # Open the TIFF file
        with Image.open(tiff_path) as img:
            # Convert the image to RGB mode in case it's not
            img = img.convert('RGB')
            # Save the image as a PNG file
            img.save(png_path, 'PNG')
            #print(f"Successfully converted {tiff_path} to {png_path}.")
    except Exception as e:
        print(f"An error occurred when processing {tiff_path}: {e}")

def convert_all_tiffs(directory):
    # Iterate over all files in the directory
    for filename in os.listdir(directory):
        if filename.endswith(".tif") or filename.endswith(".tiff"):
            # Construct full file path
            full_path = os.path.join(directory, filename)
            # Define the new file path with .png extension
            new_path = os.path.join(directory, filename[:-4] + ".png")
            # Convert the file
            convert_tiff_to_png(full_path, new_path)

# Directory containing the TIFF files
directory_path = "/cluster/datastore/aniketag/allData/CVL/allCrops_preprocess/"

# Convert all TIFF files in the directory
convert_all_tiffs(directory_path)