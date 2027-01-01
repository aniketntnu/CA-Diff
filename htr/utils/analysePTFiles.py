import torch
import numpy as np
from PIL import Image

path = "/cluster/datastore/aniketag/allData/diffPen//saved_GNHK_data//train_word_GNHK.pt"

data = torch.load(path, map_location="cpu")

print("Loaded object type:", type(data))
print("Total elements:", len(data))

if not isinstance(data, list) or len(data) == 0:
    raise RuntimeError("Data is not a non-empty list")

first = data[-2]
print("Type of element:", type(first), "Length:", len(first))

img_part = first[0]
text_part = first[1]
thrd_part = first[2] if len(first) > 2 else None
fourth_part = first[3] if len(first) > 3 else None

print("thrd_part:", thrd_part)
print("fourth_part:", fourth_part)

print("\n--- Image element BEFORE conversion ---")
print("Type:", type(img_part))

# =========================
# CONVERSION (THIS WAS MISSING / WRONG)
# =========================
if isinstance(img_part, Image.Image):
    img_part = np.array(img_part)

elif isinstance(img_part, torch.Tensor):
    img_part = img_part.cpu().numpy()

elif isinstance(img_part, np.ndarray):
    pass

else:
    raise TypeError(f"Unsupported image type: {type(img_part)}")

# =========================
# NOW THIS WILL WORK
# =========================
print("\n--- Image element AFTER conversion ---")
print("Type:", type(img_part))
print("Shape:", img_part.shape," ",img_part.shape[0],"x",img_part.shape[1],"x",img_part.shape[2])
print("Dtype:", img_part.dtype)
print("Min:", img_part.min(), "Max:", img_part.max())

print("\n--- Text element ---")
print("Type:", type(text_part))
print("Text:", text_part)
