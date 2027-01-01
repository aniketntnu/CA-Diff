
import os
import torch
import imageio
import numpy as np
from torchvision.transforms import ToTensor
from PIL import Image

# ---------------------------
# writer-specific watermark
# ---------------------------
def writer_id_noise_like_(image, writer_id, std=0.1):
    g = torch.Generator()
    g.manual_seed(int(writer_id))

    C, H, W = image.shape

    fft = torch.fft.fft2(image, dim=(-2, -1))
    mag = torch.abs(fft)
    phase = torch.angle(fft)

    fy = (int(writer_id) % (H // 4)) + 1
    fx = (int(writer_id) % (W // 4)) + 1

    amp = std * (1.0 + torch.rand(1, generator=g).item())

    mag[:, fy, fx] += amp
    mag[:, -fy, -fx] += amp

    fft_marked = mag * torch.exp(1j * phase)
    marked = torch.fft.ifft2(fft_marked, dim=(-2, -1)).real

    return marked

def writer_id_noise_like2( image, writer_id, std=0.1):
    # deterministic seed from writer_id
    g = torch.Generator()
    if isinstance(writer_id, torch.Tensor):
            g.manual_seed(int(writer_id.item()))
    else:
            g.manual_seed(int(writer_id))

    # image shape: (C, H, W)
    C, H, W = image.shape

    # FFT of image
    fft = torch.fft.fft2(image, dim=(-2, -1))
    mag = torch.abs(fft)
    phase = torch.angle(fft)

    # writer-specific frequency index
    fy = (int(writer_id) % (H // 4)) + 1
    fx = (int(writer_id) % (W // 4)) + 1

    # writer-specific amplitude
    amp = std * (1.0 + torch.rand(1, generator=g).item())

    # inject fingerprint symmetrically
    mag[:, fy, fx] += amp
    mag[:, -fy, -fx] += amp

    # reconstruct FFT
    fft_marked = mag * torch.exp(1j * phase)

    # inverse FFT
    marked = torch.fft.ifft2(fft_marked, dim=(-2, -1)).real

    return marked - image



# ---------------------------
# paths
# ---------------------------
src_folder = "/cluster/datastore/aniketag/allData/GNHK/allCrops_preprocess/"
dst_folder = "./watermarked_samples1/"

os.makedirs(dst_folder, exist_ok=True)

# ---------------------------
# processing
# ---------------------------
#files = sorted([f for f in os.listdir(src_folder) if f.endswith(".png")])[:50]

files = os.listdir(src_folder)[:50]#[f for f in os.listdir(src_folder) if f.endswith(".png")][:50]

print("Found", len(files), "files to process.")

to_tensor = ToTensor()

for idx, fname in enumerate(files):
    print(f"Processing {idx+1}/{len(files)}: {fname}")
    if idx > 10 == 0:
        exit()
        
    img_path = os.path.join(src_folder, fname)

    # read grayscale image
    img = imageio.imread(img_path, pilmode="L")
    img = img / 255.0
    img_t = to_tensor(img)  # (1,H,W)

    # fake writer_id (or parse from filename if available)
    writer_id = idx  

    # apply watermark
    marked = writer_id_noise_like2(img_t, writer_id, std=0.08)

    # clamp and convert back
    orig_np = (img_t.squeeze(0).numpy() * 255).astype(np.uint8)
    marked_np = torch.clamp(marked, 0.0, 1.0)
    marked_np = (marked_np.squeeze(0).numpy() * 255).astype(np.uint8)

    # save side-by-side comparison
    concat = np.concatenate([orig_np, marked_np], axis=1)
    Image.fromarray(concat).save(
        os.path.join(dst_folder, f"{fname.replace('.png','')}_orig_vs_marked.png")
    )

print("Saved 50 original vs watermarked image pairs to:", dst_folder)
