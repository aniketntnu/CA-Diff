import os

# --- configure your folder paths ---
folder1 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/cvlMidLayerDeactivate/"
folder2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/styCrossAttentionTrain10Head/"

# --- list .png files only ---
files1 = {f for f in os.listdir(folder1) if f.lower().endswith(".png")}
files2 = {f for f in os.listdir(folder2) if f.lower().endswith(".png")}

# --- compare sets ---
matched = files1 & files2
only_in_folder1 = files1 - files2
only_in_folder2 = files2 - files1

# --- print counts only ---
print("📊 Comparison Summary:")
print(f"✅ Matched files: {len(matched)}")
print(f"❌ Only in {os.path.basename(folder1)}: {len(only_in_folder1)}")
print(f"❌ Only in {os.path.basename(folder2)}: {len(only_in_folder2)}")

# Optional total check
print(f"\nTotal unique files across both: {len(files1 | files2)}")

