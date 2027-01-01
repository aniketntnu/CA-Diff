import os
import cv2
import numpy as np
import shutil

# ----------------------- PARAMETERS YOU CAN TUNE --------------------------------
DENOISE_STRENGTH = 5
BACKGROUND_SMOOTH = 51
PAPER_WHITE_LEVEL = 230
INK_PROTECT_GAIN = 1.35
INK_RECOVERY_GAIN = 1.7
ADAPTIVE_INK_THRESH = 180
# -------------------------------------------------------------------------------


def normalize_background(img):
    """Stage 1: Whiten background using LAB normalization."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    L = cv2.fastNlMeansDenoising(L, None, DENOISE_STRENGTH)

    bg = cv2.GaussianBlur(L, (BACKGROUND_SMOOTH, BACKGROUND_SMOOTH), 0)
    bg = bg.astype(np.float32) + 1
    Lf = L.astype(np.float32)

    L_norm = (Lf / bg) * 255.0
    L_norm = np.clip(L_norm, 0, 255).astype(np.uint8)

    L_norm = cv2.normalize(L_norm, None, PAPER_WHITE_LEVEL, 255, cv2.NORM_MINMAX)

    A[:] = 128
    B[:] = 128

    lab_clean = cv2.merge((L_norm, A, B))
    return cv2.cvtColor(lab_clean, cv2.COLOR_LAB2BGR)


def generate_strength_mask(img):
    """Stage 2: Generate ink mask where white pixels = ink locations."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray

    inv = cv2.convertScaleAbs(inv, alpha=INK_PROTECT_GAIN, beta=0)
    inv2 = cv2.convertScaleAbs(inv, alpha=INK_RECOVERY_GAIN, beta=0)

    strength = 255 - inv2
    strength = cv2.normalize(strength, None, 0, 255, cv2.NORM_MINMAX)

    _, mask = cv2.threshold(strength, ADAPTIVE_INK_THRESH, 255, cv2.THRESH_BINARY)

    return mask


def full_pipeline(root, out):
    os.makedirs(out, exist_ok=True)

    files = sorted([
        f for f in os.listdir(root)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])

    for fname in files:
        ipath = os.path.join(root, fname)
        original = cv2.imread(ipath)

        if original is None:
            print("Cannot read:", ipath)
            continue

        # 1) Stage 1: whiten background
        clean_bg = normalize_background(original)

        # 2) Stage 2: create strength mask
        strength_mask = generate_strength_mask(clean_bg)

        # ONLY SAVE THE _strength IMAGE
        name, ext = os.path.splitext(fname)
        cv2.imwrite(os.path.join(out, f"{name}{ext}"), strength_mask)

        print("Saved:", f"{name}_strength{ext}")

    print("\nALL DONE. Only _strength images saved to:", out)


if __name__ == "__main__":
    ROOT = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/GNHK/"
    OUT = "/cluster/datastore/aniketag/allData/GNHK/allCrops_preprocess2/"
    full_pipeline(ROOT, OUT)
