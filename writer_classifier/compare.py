import os

# --- configure your folder paths ---
folder1 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/cvlMidLayerDeactivate/"
folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/styCrossAttentionTrain10Head/"

# --- list .png files only ---
files1 = {f for f in os.listdir(folder1) if f.lower().endswith(".png")}
files2 = {f for f in os.listdir(folder2) if f.lower().endswith(".png")}

# --- compare sets ---
matched = sorted(files1 & files2)
only_in_folder1 = sorted(files1 - files2)
only_in_folder2 = sorted(files2 - files1)

# --- print results ---
print(f"✅ Matched ({len(matched)} files):")
for f in matched:
    print("  ", f)

print(f"\n❌ Only in {os.path.basename(folder1)} ({len(only_in_folder1)} files):")
for f in only_in_folder1:
    print("  ", f)

print(f"\n❌ Only in {os.path.basename(folder2)} ({len(only_in_folder2)} files):")
for f in only_in_folder2:
    print("  ", f)

