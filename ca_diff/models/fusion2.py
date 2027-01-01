import torch
from torch import Tensor
import torch.nn as nn
import torchvision.models as models

try:
    from models.transformer import *
except Exception as e:
    from transformer import *
    
from einops import rearrange, repeat
import math
import os
os.environ['TORCH_HOME'] = '/cluster/datastore/aniketag/newWordStylist/One-DM/data/'
from torchvision.models import resnet18

# remove the Laplace part and directly perform the interaction between style and content
try:
    from models.resnet_dilation import resnet18 as resnet18_dilation
except Exception as e:
    from resnet_dilation import resnet18 as resnet18_dilation
    
### merge the handwriting style and printed content
class Mix_TR(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=3, num_decoder_layers=3,
                 dim_feedforward=2048, dropout=0.1, activation="relu", return_intermediate_dec=False,
                 normalize_before=True):
        super(Mix_TR, self).__init__()
        
        
        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        style_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.style_encoder = TransformerEncoder(encoder_layer, num_encoder_layers, style_norm)

        fre_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.fre_encoder = TransformerEncoder(encoder_layer, num_encoder_layers, fre_norm)

        ### fusion the content and style in the transformer decoder
        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                        return_intermediate=return_intermediate_dec)
        
        fre_decoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.fre_decoder = TransformerDecoder(decoder_layer, num_decoder_layers, fre_decoder_norm,
                                        return_intermediate=return_intermediate_dec)
        
        self.add_position1D = PositionalEncoding(dropout=0.1, dim=d_model) # add 1D position encoding
        self.add_position2D = PositionalEncoding2D(dropout=0.1, d_model=d_model) # add 2D position encoding
        self.high_pro_mlp = nn.Sequential(
            nn.Linear(512, 4096), nn.GELU(), nn.Linear(4096, 256))
        self.low_pro_mlp = nn.Sequential(
            nn.Linear(512, 4096), nn.GELU(), nn.Linear(4096, 256))
        self.low_feature_filter = nn.Sequential(nn.Linear(512, 1), nn.Sigmoid())

        self._reset_parameters()

        ### low frequency style encoder
        self.Feat_Encoder = self.initialize_resnet18()
        self.style_dilation_layer = resnet18_dilation().conv5_x
        
        ### hig frequency style encoder
        self.freq_encoder = self.initialize_resnet18()
        self.freq_dilation_layer = resnet18_dilation().conv5_x

        ### content encoder
        self.content_encoder = nn.Sequential(*([nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)] +list(models.resnet18(weights='ResNet18_Weights.DEFAULT').children())[1:-2]))

        self.conv320 = nn.Conv2d(64, 320, kernel_size=3) #, kernel_size=3, stride=1, padding=3, bias=False)


    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def initialize_resnet18(self,):
        #resnet = models.resnet18(weights='ResNet18_Weights.DEFAULT')
        
        resnet = resnet18(weights=None)

        # Load the custom weights manually (assuming you have them saved locally)
        weights_path = "/cluster/datastore/aniketag/newWordStylist/One-DM/data/weights.pth"
        resnet.load_state_dict(torch.load(weights_path))
        
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        resnet.layer4 = nn.Identity()
        resnet.fc = nn.Identity()
        resnet.avgpool = nn.Identity()
        return resnet

    def process_style_feature(self, encoder, dilation_layer, style, add_position2D, style_encoder):
        style = encoder(style) # 1.anchor_style.shape = torch.Size([2, 1, 64, 256]) -> 11.style = torch.Size([2, 16384])
        print("\n\t 11.style =",style.shape)

        try:
            style = rearrange(style, 'n (c h w) ->n c h w', c=256, h=4).contiguous()
        except Exception as e:
            style = rearrange(style, 'n (c h w) ->n c h w', c=256, h=3).contiguous()

        print("\n\t 12.style =",style.shape) # 12.style = torch.Size([2, 256, 4, 16])
            
        style = dilation_layer(style)
        print("\n\t 13.style =",style.shape) # 13.style = torch.Size([2, 512, 4, 16])

        style = add_position2D(style)
        print("\n\t 14.style =",style.shape) # 14.style = torch.Size([2, 512, 4, 16])
        
        style = rearrange(style, 'n c h w ->(h w) n c').contiguous()
        print("\n\t 15.style =",style.shape) # 15.style = torch.Size([64, 2, 512])

        style = style_encoder(style)
        print("\n\t 16.style =",style.shape) # 16.style = torch.Size([64, 2, 512])

        #style = self.conv320(style)
        print("\n\t 17.style =",style.shape) # 16.style = torch.Size([64, 2, 512])
        
        return style

    
    def get_low_style_feature(self, style):
        return self.process_style_feature(self.Feat_Encoder, self.style_dilation_layer, style, self.add_position2D, self.style_encoder)

    def get_high_style_feature(self, laplace):
        return self.process_style_feature(self.freq_encoder, self.freq_dilation_layer, laplace, self.add_position2D, self.fre_encoder)

    
    def forward(self, style, content):
        
        #print("\n\t 1.style.shape:",style.shape," laplace.shape:",laplace.shape," content.shape:",content.shape)
        
        #	 1.style.shape: torch.Size([96, 2, 64, 352])  laplace.shape: torch.Size([96, 2, 64, 352])  content.shape: torch.Size([96, 9, 16, 16])

        # Get the low-frequency style feature
        anchor_style = style[:, 0, :, :].clone().unsqueeze(1).contiguous()
        print("\n\t 1.anchor_style.shape =",anchor_style.shape) # 1.anchor_style.shape = torch.Size([BS, 1, 64, 256])
        # 	 1.anchor_style.shape = torch.Size([96, 1, 64, 352])
        #    1.anchor_style.shape = torch.Size([96, 1, 8, 36])
        # (64*352)/88 = 256
        
        anchor_low_feature = self.get_low_style_feature(anchor_style)  # Only use low-frequency feature
        print("\n\t 2.anchor_low_feature.shape =",anchor_low_feature.shape) # 2.anchor_low_feature.shape = ([64, BS, 512])
        # 2.anchor_low_feature.shape = torch.Size([88, 96, 512])
        # 2.anchor_low_feature.shape = torch.Size([3, 96, 512])
        # Content encoding
        
        print("\n\t 0.content.shape =",content.shape) # [ BS,9, 16, 16]
        # 0.content.shape = torch.Size([96, 9, 16, 16])
        # 0.content.shape = torch.Size([96, 9, 16, 16])
        
        content = rearrange(content, 'n t h w -> (n t) 1 h w').contiguous()
        print("\n\t 1.content.shape =",content.shape) # 1.content.shape = torch.Size([9*BS, 1, 16, 16])
        # 1.content.shape = torch.Size([864, 1, 16, 16])
        # 1.content.shape = torch.Size([864, 1, 16, 16])
        
        content = self.content_encoder(content)
        print("\n\t 2.content.shape =",content.shape) # 2.content.shape = torch.Size([9*BS, 512, 1, 1])
        # 2.content.shape = torch.Size([864, 512, 1, 1])
        # 2.content.shape = torch.Size([864, 512, 1, 1])
        
        content = rearrange(content, '(n t) c h w -> t n (c h w)', n=style.shape[0])
        print("\n\t 3.content.shape =",content.shape) # 3.content.shape = torch.Size([9, BS, 512])
        # 3.content.shape = torch.Size([9, 96, 512])
        # 3.content.shape = torch.Size([9, 96, 512])
        
        content = self.add_position1D(content)
        print("\n\t 4.content.shape =",content.shape) # 4.content.shape = torch.Size([9, BS, 512])
        # 4.content.shape = torch.Size([9, 96, 512])
        # 4.content.shape = torch.Size([9, 96, 512])
        
        # Fuse content and low-frequency style feature
        # # content.shape = torch.Size([9, 96, 512]) anchor_low_feature.shape: torch.Size([88, 96, 512])
        #  4.content.shape = torch.Size([9, 96, 512]) 2.anchor_low_feature.shape = torch.Size([3, 96, 512])
        
        style_hs = self.decoder(content, anchor_low_feature, tgt_mask=None)
        print("\n\t style_hs.shape =",style_hs.shape) # style_hs.shape = torch.Size([1, 9, BS, 512])
        # style_hs.shape = torch.Size([1, 9, 96, 512])
        # style_hs.shape = torch.Size([1, 9, 96, 512])
        
        # Return only the fused result
        high_nce_emb, low_nce_emb = 0,0 
        return style_hs[0].permute(1, 0, 2).contiguous(), high_nce_emb, low_nce_emb  # Shape: [n, t, c]

    
    def generate(self, style, laplace, content):
        if style.shape[1] == 1:
            anchor_style = style
            anchor_high = laplace
        else:
            anchor_style = style[:, 0, :, :].unsqueeze(1).contiguous()
            anchor_high = laplace[:, 0, :, :].unsqueeze(1).contiguous()
        
        # get the highg frequency and style feature
        anchor_high_feature = self.get_high_style_feature(anchor_high) # t n c
        # get the low frequency and style feature
        anchor_low = anchor_style
        anchor_low_feature = self.get_low_style_feature(anchor_low)
        anchor_mask = self.low_feature_filter(anchor_low_feature)
        anchor_low_feature = anchor_low_feature * anchor_mask

        # content encoder
        content = rearrange(content, 'n t h w ->(n t) 1 h w').contiguous()
        content = self.content_encoder(content)
        content = rearrange(content, '(n t) c h w ->t n (c h w)', n=style.shape[0]).contiguous() # n is batch size
        content = self.add_position1D(content)
        # fusion of content and style features
        style_hs = self.decoder(content, anchor_low_feature, tgt_mask=None)
        hs = self.fre_decoder(style_hs[0], anchor_high_feature, tgt_mask=None)
        
        return hs[0].permute(1, 0, 2).contiguous()
    
if __name__=="__main__":
    

    # Assume you have Mix_TR model from your provided code
    # Instantiate the model

    # Set the batch size (BS) and tensor dimensions
    BS = 5  # Batch size
    device = 'cuda:1' if torch.cuda.is_available() else 'cpu'
    model = Mix_TR().to(device)

    # Generate random tensors with the same shapes as your input size example
    #laplace = torch.randn(BS, 2, 64, 256).to(device)  # Shape [96, 2, 64, 352]

    style = torch.randn(BS, 2, 108, 384).to(device)  # Shape [96, 2, 64, 352]
    content = torch.randn(BS, 10, 16, 16).to(device)  # Shape [96, 9, 16, 16]
    #content = torch.randn(BS, 10, 320).to(device)  # Shape [96, 9, 16, 16]


    # Forward pass through the model
    style_hs, high_nce_emb, low_nce_emb = model(style, content)

    # Print the output shapes
    print("style_hs.shape:", style_hs.shape) # style_hs.shape: torch.Size([5, 10, 512])
    print("high_nce_emb:", high_nce_emb)
    print("low_nce_emb:", low_nce_emb)
