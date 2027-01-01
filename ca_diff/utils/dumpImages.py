import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw
import random
import os

def dump_images(tensor, output_dir):
    """
    Save images from a tensor with shape [batch_size, channels, height, width].
    
    Args:
        tensor (torch.Tensor): Tensor containing the images to be saved.
        output_dir (str): Directory path to save the images.
    """
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Denormalize the tensor and convert to PIL images
    denorm = transforms.Normalize((-1, -1, -1), (2, 2, 2))
    tensor = denorm(tensor)
    images = [transforms.ToPILImage()(img.clamp(0, 1)) for img in tensor]
    
    for i, img in enumerate(images):
        draw = ImageDraw.Draw(img)
        width, height = img.size
        num_lines = random.randint(10, 20)  # Random number of lines between 1 and 5
        for _ in range(num_lines):
            x = random.randint(0, width)  # Random x-coordinate
            draw.line([(x, 0), (x, height)], fill=(255, 255, 255), width=6)  # Draw white line
        img_path = os.path.join(output_dir, f"image_{i}.png")
        img.save(img_path)
        
    print(f"Saved {len(images)} images to {output_dir}")