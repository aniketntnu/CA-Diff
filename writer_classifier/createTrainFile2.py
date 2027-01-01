import os
import csv

# Existing mapping from image_name (e.g., a05-080-08-01) to writer ID
image_to_writer = {}
with open('./data/diffPen.csv', 'r') as f:
    for line in f:
        line = line.strip()
        if line:
            writer_id, image_name = line.split(',')
            image_to_writer[image_name] = writer_id

# Paths
labelfolderTrain = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/generatedData/"
filePath = "./data/diffPen3.csv"

# Ensure output directory exists
os.makedirs(os.path.dirname(filePath), exist_ok=True)

# Process images
allImages = os.listdir(labelfolderTrain)
print("\n\tallImages =", len(allImages))

rows = []
for img in allImages:
    if 1:#'_' in img:
        base_name = img.split(".png")[0]#img.split('_')[0]  # e.g., a05-080-08-01
        writer_id = image_to_writer.get(base_name)
        if writer_id is not None:
            rows.append([writer_id, img])
        else:
            print(f"⚠️ No writer ID found for base name: {base_name}")

# Write to CSV
with open(filePath, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    for row in rows:
        writer.writerow(row)

print(f"\n✅ Written {len(rows)} rows to {filePath}")
