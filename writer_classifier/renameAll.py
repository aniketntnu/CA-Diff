import os

folder = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/SSAD/GnhkClean/"

for fname in os.listdir(folder):
    if fname.endswith(".png.png"):
        old_path = os.path.join(folder, fname)
        new_name = fname[:-4]          # remove last ".png"
        new_path = os.path.join(folder, new_name)

        os.rename(old_path, new_path)
        print(f"{fname} -> {new_name}")

print("Renaming done.")
