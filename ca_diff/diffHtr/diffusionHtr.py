import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Constants
MAX_SEQ_LEN = 25
CHARSET_SIZE = 94
NUM_SPECIAL_TOKENS = 3
VOCAB_SIZE = CHARSET_SIZE + NUM_SPECIAL_TOKENS
EMBED_DIM = 384
NUM_HEADS = 16
NUM_LAYERS = 6
TIME_STEPS = 1000
IMG_HEIGHT = 64
IMG_WIDTH = 256
PATCH_SIZE = 4

# Special tokens
EOS_TOKEN = CHARSET_SIZE
PAD_TOKEN = CHARSET_SIZE + 1
MASK_TOKEN = CHARSET_SIZE + 2

class VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_patches = (IMG_HEIGHT // PATCH_SIZE) * (IMG_WIDTH // PATCH_SIZE)
        self.patch_embed = nn.Conv2d(3, EMBED_DIM, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, EMBED_DIM))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(EMBED_DIM, NUM_HEADS, EMBED_DIM*4, batch_first=True), num_layers=12)
    
    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        return self.transformer(x)  # (B, num_patches, EMBED_DIM)

class TimePositionalEncoding(nn.Module):
    def __init__(self):
        super().__init__()
        pe = torch.zeros(TIME_STEPS, EMBED_DIM)
        position = torch.arange(0, TIME_STEPS, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, EMBED_DIM, 2).float() * (-math.log(10000.0) / EMBED_DIM))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        self.linear = nn.Linear(EMBED_DIM, EMBED_DIM)
    
    def forward(self, t):
        return self.linear(self.pe[t])  # (B, EMBED_DIM)

class DiffusionSTR(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = VisionEncoder()
        self.time_pos = TimePositionalEncoding()
        self.token_embed = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
        self.pos_embed = nn.Parameter(torch.randn(1, MAX_SEQ_LEN, EMBED_DIM))
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(EMBED_DIM, NUM_HEADS, EMBED_DIM*4, batch_first=True), NUM_LAYERS)
        self.ffn = nn.Linear(EMBED_DIM, VOCAB_SIZE)
        self.char_head = nn.Linear(EMBED_DIM, 1)
        # Diffusion noise schedule
        self.beta = torch.linspace(0.0001, 0.02, TIME_STEPS)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)
    
    def forward(self, images, x_t, t):
        # Visual features
        z = self.vision_encoder(images)  # (B, num_patches, EMBED_DIM)
        # Time and token embeddings
        time_embed = self.time_pos(t)  # (B, EMBED_DIM)
        token_embed = self.token_embed(x_t) + self.pos_embed + time_embed.unsqueeze(1)
        # Transformer decoding
        out = self.transformer(token_embed, z)  # (B, seq_len, EMBED_DIM)
        return self.ffn(out), torch.sigmoid(self.char_head(out))  # Char logits, presence
    
    def add_noise(self, x_0, t, device):
        # Forward diffusion: add noise to x_0
        B = x_0.size(0)

        print("t:", t, "B:", B,device)
        #alpha_bar_t = self.alpha_bar[t].view(-1, 1).to(device)
        alpha_bar_t = self.alpha_bar.to(device)[t].view(-1, 1)  # Move alpha_bar to device
        noise_mask = torch.rand(B, MAX_SEQ_LEN, device=device) < alpha_bar_t
        return torch.where(noise_mask, torch.full_like(x_0, MASK_TOKEN), x_0)
    
    def denoise_step(self, x_t, images, t, device):
        # Reverse diffusion: predict x_{t-1}
        t_tensor = torch.full((x_t.size(0),), t, device=device)
        char_logits, char_presence = self.forward(images, x_t, t_tensor)
        probs = F.softmax(char_logits, dim=-1)
        x_t_minus_1 = torch.multinomial(probs.view(-1, VOCAB_SIZE), 1).view_as(x_t)
        mask = char_presence.squeeze(-1) > 0.5
        return torch.where(mask, x_t_minus_1, torch.full_like(x_t_minus_1, PAD_TOKEN))
    
    def sample(self, images, device):
        # Full reverse diffusion process
        x_t = torch.full((images.size(0), MAX_SEQ_LEN), MASK_TOKEN, dtype=torch.long, device=device)
        for t in reversed(range(TIME_STEPS)):
            x_t = self.denoise_step(x_t, images, t, device)
        return x_t

def compute_loss(model, images, targets, device):
    B = images.size(0)
    t = torch.randint(0, TIME_STEPS, (B,), device=device)
    x_t = model.add_noise(targets, t, device)  # Forward diffusion
    char_logits, char_presence = model(images, x_t, t)
    char_loss = F.cross_entropy(char_logits.view(-1, VOCAB_SIZE), targets.view(-1))
    presence_target = (targets != PAD_TOKEN).float().unsqueeze(-1)
    presence_loss = F.binary_cross_entropy(char_presence, presence_target)
    return char_loss + presence_loss

# Example training
if __name__ == "__main__":
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    model = DiffusionSTR().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    images = torch.randn(16, 3, IMG_HEIGHT, IMG_WIDTH).to(device)
    targets = torch.randint(0, CHARSET_SIZE, (16, MAX_SEQ_LEN)).to(device)

    print("Initial targets:", targets.shape)
    targets[:, -5:] = PAD_TOKEN
    
    model.train()
    optimizer.zero_grad()
    loss = compute_loss(model, images, targets, device)
    loss.backward()
    optimizer.step()
    print(f"Loss: {loss.item()}")