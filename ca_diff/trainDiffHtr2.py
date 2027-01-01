import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision
from tqdm import tqdm
from torch import optim
import copy
import argparse
import json
from transformers import CLIPProcessor, CLIPModel
from diffusers import UNet2DConditionModel
from configDiffHtr import *

import logging

logging.basicConfig(
    level=logging.INFO,
    handlers=[
        logging.FileHandler('./logs/train.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('')
logger.info('--- Handwritten Text Recognition with Diffusion ---')

def setup_logging(args):
    os.makedirs(args.save_path, exist_ok=True)
    os.makedirs(os.path.join(args.save_path, 'models'), exist_ok=True)

class IAMDataset(Dataset):
    def __init__(self, full_dict, image_path, args, transforms=None):
        self.args = args
        self.data_dict = full_dict
        self.image_path = image_path
        self.transforms = transforms
        self.indices = list(full_dict.keys())
        #self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        #self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(args.device)

        self.clip_processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32",
            cache_dir="/cluster/datastore/aniketag/allData/supportingSoftwares/clip"
        )
        self.clip_model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32",
            cache_dir="/cluster/datastore/aniketag/allData/supportingSoftwares/clip"
        ).to(args.device)


        self.clip_model.eval()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image_name = self.data_dict[self.indices[idx]]['image']
        label = self.data_dict[self.indices[idx]]['label']
        img_path = os.path.join(self.image_path, image_name)
        image = Image.open(img_path).convert('RGB')
        image = self.transforms(image).squeeze()

        inputs = self.clip_processor(text=label, return_tensors="pt", padding=True, truncation=True).to(self.args.device)
        with torch.no_grad():
            clip_embedding = self.clip_model.get_text_features(**inputs).squeeze(0)  # [512]

        return image, clip_embedding, label

class Diffusion:
    def __init__(self, noise_steps=600, beta_start=1e-4, beta_end=0.02, args=None):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta = torch.linspace(self.beta_start, self.beta_end, self.noise_steps).to(args.device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)
        self.device = args.device

    def noise_clip(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None]
        ε = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * ε, ε

    def sample_timesteps(self, n):
        return torch.randint(1, self.noise_steps, (n,))

class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.step = 0

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(self, ema_model, model, step_start_ema=2000):
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

    def reset_parameters(self, ema_model, model):
        ema_model.load_state_dict(model.state_dict())

def train(diffusion, model, ema, ema_model, optimizer, mse_loss, loader, args):
    model.train()
    for epoch in range(args.epochs):
        pbar = tqdm(loader)
        for i, (images, clip_embeddings, label) in enumerate(pbar):
            images = images.to(args.device)
            clip_embeddings = clip_embeddings.to(args.device)

            t = diffusion.sample_timesteps(images.shape[0]).to(args.device)
            noisy_embeddings, noise = diffusion.noise_clip(clip_embeddings, t)
            
            ### need a change (64,64)
            noisy_embeddings = noisy_embeddings.reshape(images.shape[0], 1, 512, 1)  # [B, 1, 512, 1]

            encoder_hidden_states = images.view(images.shape[0], 1, -1)  # [B, 1, 3*64*256]
            predicted_noise = model(noisy_embeddings, t, encoder_hidden_states=encoder_hidden_states).sample  # [B, 1, 512, 1]
            
            #         net_input = torch.cat((x, class_cond), 1)  # (bs, 5, 28, 28)

            predicted_noise = predicted_noise.squeeze(-1).squeeze(-1)  # [B, 512]

            loss = mse_loss(predicted_noise, noise)
            # MSE, triplet, cross entropy
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema.step_ema(ema_model, model)

            logger.info("\n\t Total Loss =%f epoch:%d", loss.item(), epoch)
            print(f"Total Loss={loss.item()} epoch:{epoch}")

        torch.save(model.state_dict(), os.path.join(args.save_path, "models", "ckpt1.pt"))
        torch.save(ema_model.state_dict(), os.path.join(args.save_path, "models", "ema_ckpt1.pt"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--img_size', type=int, default=(64, 256))
    parser.add_argument('--dataset', type=str, default='iam')
    parser.add_argument('--channels', type=int, default=4)
    parser.add_argument('--emb_dim', type=int, default=320)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_res_blocks', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--wandb_log', type=bool, default=False)
    parser.add_argument('--latent', type=bool, default=True)
    parser.add_argument('--img_feat', type=bool, default=True)
    parser.add_argument('--interpolation', type=bool, default=False)
    parser.add_argument('--writer_dict', type=str, default='./writers_dict.json')
    parser.add_argument('--stable_dif_path', type=str, default="/cluster/datastore/aniketag/allData/supportingSoftwares/stableDiffusion/")
    parser.add_argument('--iam_path', type=str, default='/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/')
    parser.add_argument('--gt_train', type=str, default=gt_train)
    parser.add_argument('--loadPrev', type=int, default=1)
    parser.add_argument('--save_path', type=str, default=save_path)
    parser.add_argument('--saveModelName', type=str, default=saveModelName)
    parser.add_argument('--trascriptionPlusOCR', type=int, default=0)
    parser.add_argument('--phosc', type=int, default=0)
    parser.add_argument('--phos', type=int, default=0)
    parser.add_argument('--authorBasePath', type=str, default=authorBasePath)
    parser.add_argument('--stopFlag', type=str, default="./flags/stopFlagsameStyleCrop.txt")
    parser.add_argument('--partialLoad', type=int, default=0)
    parser.add_argument('--imgConditioned', type=int, default=0)
    parser.add_argument('--vaeFromDict', type=int, default=0)
    parser.add_argument('--wrdChrWrStyl', type=int, default=0)
    parser.add_argument('--charImages', type=int, default=0)
    parser.add_argument('--augMaps', type=int, default=0)
    parser.add_argument('--attentionMaps', type=int, default=0)
    parser.add_argument('--attentionVisualition', type=int, default=0)
    parser.add_argument('--ocrTraining', type=int, default=0)
    parser.add_argument('--erase', type=int, default=0)
    parser.add_argument('--charLevelEmb', type=int, default=0)
    parser.add_argument('--transformer', type=int, default=0)
    parser.add_argument('--multiHeadAttention', type=int, default=0)
    parser.add_argument('--sameStyleCrop', type=int, default=0)
    parser.add_argument('--addEmb', type=int, default=0)
    parser.add_argument('--diffPen', type=int, default=0)
    parser.add_argument('--contextStyler', type=int, default=0)
    parser.add_argument('--wordEmb', type=int, default=0)
    parser.add_argument('--batchCrossAttention', type=int, default=0)
    args = parser.parse_args()

    print("\nArguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")
    print("\n")

    setup_logging(args)

    transforms = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    with open(args.gt_train, 'r') as f:
        train_data = [i.strip().split(' ') for i in f.readlines()]
        wr_dict = {}
        full_dict = {}
        idx = 0
        for i in train_data:
            s_id = i[0].split(',')[0]
            image = i[0].split(',')[1] + '.png'
            transcription = i[1]
            full_dict[idx] = {'image': image, 's_id': s_id, 'label': transcription}
            idx += 1
            if s_id not in wr_dict:
                wr_dict[s_id] = len(wr_dict)

    train_ds = IAMDataset(full_dict, args.iam_path, args, transforms=transforms)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    unet = UNet2DConditionModel(
        sample_size=(512, 1),  # CLIP embedding size
        in_channels=1,  # Single channel
        out_channels=1,
        cross_attention_dim=3*64*256,  # Flattened image condition
        block_out_channels=(64, 128, 256),
        layers_per_block=2,
        down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"),
    ).to(args.device)

    optimizer = optim.AdamW(unet.parameters(), lr=0.0001)
    mse_loss = nn.MSELoss()
    diffusion = Diffusion(args=args)
    ema = EMA(0.995)
    ema_model = copy.deepcopy(unet).eval().requires_grad_(False)

    if args.loadPrev:
        if os.path.exists(os.path.join(args.save_path, "models", "ckpt.pt")):
            unet.load_state_dict(torch.load(os.path.join(args.save_path, "models", "ckpt.pt"), map_location=args.device))
            ema_model.load_state_dict(torch.load(os.path.join(args.save_path, "models", "ema_ckpt1.pt"), map_location=args.device))
            logger.info("Loaded previous model and EMA state.")
        else:
            logger.warning("No previous model found. Starting fresh.")

    train(diffusion, unet, ema, ema_model, optimizer, mse_loss, train_loader, args)

if __name__ == "__main__":
    main()