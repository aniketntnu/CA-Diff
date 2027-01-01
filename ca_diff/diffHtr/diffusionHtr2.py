import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class VisionEncoder(nn.Module):
    def __init__(self, img_height, img_width, patch_size, embed_dim, num_heads):
        super().__init__()
        self.num_patches = (img_height // patch_size) * (img_width // patch_size)
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(embed_dim, num_heads, embed_dim*4, batch_first=True), num_layers=12)
    
    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        return self.transformer(x)  # (B, num_patches, EMBED_DIM)

class TimePositionalEncoding(nn.Module):
    def __init__(self, time_steps, embed_dim):
        super().__init__()
        pe = torch.zeros(time_steps, embed_dim)
        position = torch.arange(0, time_steps, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        self.linear = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, t):
        return self.linear(self.pe[t])  # (B, EMBED_DIM)

class DiffusionSTR(nn.Module):
    def __init__(self, vocab_size, max_seq_len, embed_dim, num_heads, num_layers, time_steps, img_height=64, img_width=256, patch_size=4):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.vision_encoder = VisionEncoder(img_height, img_width, patch_size, embed_dim, num_heads)
        self.time_pos = TimePositionalEncoding(time_steps, embed_dim)
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, embed_dim))
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(embed_dim, num_heads, embed_dim*4, batch_first=True), num_layers)
        self.noise_predictor = nn.Linear(embed_dim, vocab_size)  # Predict noise distribution
        # Diffusion noise schedule
        self.beta = torch.linspace(0.0001, 0.02, time_steps)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)
    
    def forward(self, images, x_t, t):
        z = self.vision_encoder(images)  # (B, num_patches, EMBED_DIM)
        time_embed = self.time_pos(t)  # (B, EMBED_DIM)
        token_embed = self.token_embed(x_t) + self.pos_embed + time_embed.unsqueeze(1)  # (B, seq_len, EMBED_DIM)
        out = self.transformer(token_embed, z)  # (B, seq_len, EMBED_DIM)
        predicted_noise = self.noise_predictor(out)  # (B, seq_len, VOCAB_SIZE)
        return predicted_noise
    
    def add_noise(self, x_0, t, device):
        B = x_0.size(0)
        alpha_bar_t = self.alpha_bar.to(device)[t].view(-1, 1)  # (B, 1)
        noise_mask = torch.rand(B, self.max_seq_len, device=device) < alpha_bar_t
        return torch.where(noise_mask, torch.full_like(x_0, self.vocab_size-1), x_0)  # Use last token as MASK_TOKEN

def compute_loss(model, images, targets, device):
    B = images.size(0)
    t = torch.randint(0, model.time_steps, (B,), device=device)  # [B]
    x_t = model.add_noise(targets, t, device)  # [B, seq_len]
    predicted_noise = model(images, x_t, t)  # [B, seq_len, VOCAB_SIZE]
    loss = F.cross_entropy(predicted_noise.view(-1, model.vocab_size), targets.view(-1))
    return loss

def dummy_test_model(vocab_size=82, max_seq_len=10, embed_dim=384, num_heads=16, num_layers=6, time_steps=1000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DiffusionSTR(vocab_size, max_seq_len, embed_dim, num_heads, num_layers, time_steps).to(device)
    
    batch_size = 16
    images = torch.randn(batch_size, 3, 64, 256).to(device)  # [16, 3, 64, 256]
    labels = torch.randint(0, vocab_size-1, (batch_size, max_seq_len)).to(device)  # [16, 10]
    labels[:, -2:] = vocab_size-1  # Pad with MASK_TOKEN
    t = torch.randint(0, time_steps, (batch_size,), device=device)  # [16]
    
    noisy_labels = model.add_noise(labels, t, device)  # [16, 10]
    predicted_noise = model(images, noisy_labels, t)  # [16, 10, 82]
    
    print(f"Input image shape: {images.shape}")
    print(f"Noisy label shape: {noisy_labels.shape}")
    print(f"Timestep shape: {t.shape}")
    print(f"Predicted noise shape: {predicted_noise.shape}")
    return predicted_noise

if __name__ == "__main__":
    dummy_test_model()