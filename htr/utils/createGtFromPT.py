
import torch
import os

# Input .pt file
path = "/cluster/datastore/aniketag/allData/diffPen/saved_iam_data/train_word_IAM.pt"

# Output text file
out_file = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/iam_onedm.txt"

# Load
data = torch.load(path, map_location='cuda:0')

lines = []

for item in data:
    # item = (img, text, writer_id, image_name)
    text = item[1]
    writer_id = str(item[2])
    img_name = item[3]

    # Remove extension if present
    img_name = os.path.splitext(os.path.basename(img_name))[0]

    # Build final line
    line = f"{writer_id},{img_name} {text}"

    lines.append(line)

# Write output file
with open(out_file, "w") as f:
    for line in lines:
        f.write(line + "\n")

print("Done. Saved to:", out_file)
