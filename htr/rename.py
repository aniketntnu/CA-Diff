
import os

dir_path = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/GNHK/"

for fname in os.listdir(dir_path):
    if ".png_" in fname:
        old_path = os.path.join(dir_path, fname)
        new_name = fname.split(".png_")[0] + ".png"
        new_path = os.path.join(dir_path, new_name)

        if not os.path.exists(new_path):
            os.rename(old_path, new_path)
        else:
            print("Skipping (target exists):", new_name)
