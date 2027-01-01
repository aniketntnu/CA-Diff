from abc import abstractmethod
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
from einops import rearrange, repeat
from inspect import isfunction
import math
import random
import argparse

"""
this has style encoding module along with crossAttention

"""
def checkpoint(func, inputs, params, flag):
    """
    Evaluate a function without caching intermediate activations, allowing for
    reduced memory at the expense of extra compute in the backward pass.
    :param func: the function to evaluate.
    :param inputs: the argument sequence to pass to `func`.
    :param params: a sequence of parameters `func` depends on but does not
                   explicitly take as arguments.
    :param flag: if False, disable gradient checkpointing.
    """
    if flag:
        args = tuple(inputs) + tuple(params)
        return CheckpointFunction.apply(func, len(inputs), *args)
    else:
        return func(*inputs)


class CheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, length, *args):
        ctx.run_function = run_function
        ctx.input_tensors = list(args[:length])
        ctx.input_params = list(args[length:])

        with torch.no_grad():
            output_tensors = ctx.run_function(*ctx.input_tensors)
        return output_tensors

    @staticmethod
    def backward(ctx, *output_grads):
        
        ctx.input_tensors = [x.float().detach().requires_grad_(True) for x in ctx.input_tensors]
        with torch.enable_grad():
            # Fixes a bug where the first op in run_function modifies the
            # Tensor storage in place, which is not allowed for detach()'d
            # Tensors.
            shallow_copies = [x.view_as(x) for x in ctx.input_tensors]
            output_tensors = ctx.run_function(*shallow_copies)
        input_grads = torch.autograd.grad(
            output_tensors,
            ctx.input_tensors + ctx.input_params,
            output_grads,
            allow_unused=True,
        )
        del ctx.input_tensors
        del ctx.input_params
        del output_tensors
        return (None, None) + input_grads

def exists(val):
    return val is not None


def uniq(arr):
    return{el: True for el in arr}.keys()


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def max_neg_value(t):
    return -torch.finfo(t.dtype).max


def init_(tensor):
    dim = tensor.shape[-1]
    std = 1 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor


def timestep_embedding(timesteps, dim, max_period=10000, repeat_only=False):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    if not repeat_only:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=timesteps.device)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    else:
        embedding = repeat(timesteps, 'b -> b d', d=dim)
    return embedding




# feedforward
class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim),
            nn.GELU()
        ) if not glu else GEGLU(dim, inner_dim)

        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)

torch.manual_seed(100)

class CrossAttention222(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        
        self.flag = None
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads
        self.num_select = 8
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
        self.shuffle_indices = None
    
    def extend_sequence(self, x):
        # Extending the sequence length from 256 to 260 by copying the last 4 pixels
        if x.size(1) == 256:
            x_extra = x[:, -4:, :]  # Get the last 4 pixels
            x_extended = torch.cat([x, x_extra], dim=1)  # Concatenate along the sequence length dimension
            return x_extended
        return x

    def forward(self, x, context=None, mask=None):
        h = self.heads
        
        # Extend x if required
        x = self.extend_sequence(x)
        q = self.to_q(x)
        
        context = default(context, x)
        
        # Determine if self-attention or special cross-attention case
        apply_custom_operation = False
        if context is x:
            apply_custom_operation = True
        elif context.size(1) == 10:
            apply_custom_operation = True

        if apply_custom_operation:
            # Extending the sequence length of x from 256 to 260
            if x.size(1) == 260:
                q = self.to_q(x)  # Recalculate q with the extended x
            
            # Divide spatial dimensions by the number of heads
            b, seq_len, feature_dim = x.shape
            spatial_split_size_x = seq_len // 10  # 260 // 10 = 26
            spatial_split_size_context = context.size(1) // 10  # 10 // 10 = 1
            print(" ::",q.shape," ",context.shape)
            # Reshape query, key, and value to split spatial dimensions by heads
            q = q.view(10* b, spatial_split_size_x, feature_dim // h)
            k = self.to_k(context).view(10*h* b, spatial_split_size_context, feature_dim // h)
            v = self.to_v(context).view(10*h* b, spatial_split_size_context, feature_dim // h)
            
            # Flatten batch and heads dimension for computation
            q, k, v = [t.reshape(b * 10, -1, feature_dim // h) for t in (q, k, v)]
        else:
            # Standard cross-attention path
            k = self.to_k(context)
            v = self.to_v(context)

        #print(f"\n\t 1.q.shape: {q.shape} k.shape: {k.shape} v.shape: {v.shape} h: {h}")

        # Continue with multi-head attention calculation
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        #print(f"\n\t 2.q.shape: {q.shape} k.shape: {k.shape} v.shape: {v.shape}")
        
        if exists(mask):
            mask = rearrange(mask, 'b j -> b 1 1 j')
            max_neg_value = -torch.finfo(sim.dtype).max
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        
        return self.to_out(out)


class CrossAttentionORG(nn.Module):
    def __init__(self,args, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        
        self.args = args
        self.flag= None
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads
        self.num_select = 8
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias = False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
        self.shuffle_indices = None
    
    def shuffle_context(self, context):
        #print("\n\t shuffling!!:",context.shape)
        # Check if shuffle indices need to be initialized or resized for the current context size
        if 1:#self.shuffle_indices is None or self.shuffle_indices.size(0) != context.size(1):
            # Generate a fixed permutation for the current sequence length of context
            self.shuffle_indices = torch.randperm(context.size(0), device=context.device)
        
        # Apply the permutation to context
        return context[:, self.shuffle_indices, :]

    def select_and_concat_context(self, context):
        batch_size, seq_len, feature_dim = context.size()
        
        # Randomly select `num_select` distinct images from the batch
        selected_indices = torch.randperm(batch_size)[:self.num_select]
        selected_context = context[selected_indices]  # Shape: [num_select, seq_len, feature_dim]
        
        #print("\n\t context.shape:",context.shape,"\n selected_context.shape:",selected_context.shape,"\n self.num_select:",self.num_select)
        # Concatenate selected images along the sequence dimension
        concatenated_context = selected_context.view(1, self.num_select * seq_len, feature_dim)
        
        #print("\n\t 1.concatenated_context.shape =",concatenated_context.shape)        
        # Expand to match batch size for broadcasting (same concatenated context for each batch element)
        concatenated_context = concatenated_context.expand(batch_size, -1, -1)
        
        #print("\n\t 2.concatenated_context.shape =",concatenated_context.shape)        

        #print("\n\t concatenated_context.shape:=",concatenated_context.shape)
        
        return concatenated_context

    def forward(self, x, context=None, mask=None):
        
        
        h = self.heads
        q = self.to_q(x)
        
        context = default(context, x)
                
        
        #print("\n\t 1.context.shape:",context.shape," x.shape:",x.shape)

        
        if self.args.batchCrossAttention and context.size() == x.size():# and self.args.selfAttentionShuffle:
            context = self.shuffle_context(context)  # Shuffle context to break cell potential
            context = self.select_and_concat_context(context)

        #print("\n\t 2.context.shape:",context.shape," x.shape:",x.shape)

        
        k = self.to_k(context)
        v = self.to_v(context)
        
        #print("\n\t 3.q.shape:",q.shape," k.shape:",k.shape," v.shape:",v.shape," h:",h)
                
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        #print("\n\t 2.q.shape:",q.shape," k.shape:",k.shape," v.shape:",v.shape)
        
        if exists(mask):
            mask = rearrange(mask, 'b j -> b 1 1 j')
            max_neg_value = -torch.finfo(sim.dtype).max
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        
        #out = self.to_out(out)
        
        
        return self.to_out(out)
        

class CrossAttention(nn.Module):
    def __init__(self,args, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        
        self.args = args
        self.flag= None
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads
        self.num_select = 64
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias = False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
        self.shuffle_indices = None
    
    def shuffle_context(self, context):
        #print("\n\t shuffling!!:",context.shape)
        # Check if shuffle indices need to be initialized or resized for the current context size
        if 1:#self.shuffle_indices is None or self.shuffle_indices.size(0) != context.size(1):
            # Generate a fixed permutation for the current sequence length of context
            self.shuffle_indices = torch.randperm(context.size(0), device=context.device)
        
        # Apply the permutation to context
        #return context[:, self.shuffle_indices, :]

        return context[self.shuffle_indices,:, :]


    def select_and_concat_context(self, context):
        batch_size, seq_len, feature_dim = context.size()
        
        # Randomly select `num_select` distinct images from the batch
        selected_indices = torch.randperm(batch_size)[:self.num_select]
        selected_context = context[selected_indices]  # Shape: [num_select, seq_len, feature_dim]
        
        #print("\n\t context.shape:",context.shape,"\n selected_context.shape:",selected_context.shape,"\n self.num_select:",self.num_select)
        # Concatenate selected images along the sequence dimension
        concatenated_context = selected_context.view(1, self.num_select * seq_len, feature_dim)
        
        #print("\n\t 1.concatenated_context.shape =",concatenated_context.shape)        
        # Expand to match batch size for broadcasting (same concatenated context for each batch element)
        concatenated_context = concatenated_context.expand(batch_size, -1, -1)
        
        #print("\n\t 2.concatenated_context.shape =",concatenated_context.shape)        

        #print("\n\t concatenated_context.shape:=",concatenated_context.shape)
        
        return concatenated_context

    def forward(self, x, context=None, mask=None):
        
        h = self.heads
        q = self.to_q(x)
        
        context = default(context, x)
                
        print("\n\t 1.context.shape:",context.shape," x.shape:",x.shape)

        if self.args.batchCrossAttention and context.size() == x.size():# and self.args.selfAttentionShuffle:
                        
            context = self.shuffle_context(context)  # Shuffle context to break cell potential
            print("\n\t 11.context.shape:",context.shape)

            context = self.select_and_concat_context(context)

        print("\n\t 2.context.shape:",context.shape," x.shape:",x.shape)

        k = self.to_k(context)
        v = self.to_v(context)
        
        #print("\n\t 3.q.shape:",q.shape," k.shape:",k.shape," v.shape:",v.shape," h:",h)
                
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        
        # Initialize the attention map
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        
        # Modify attention map for odd indices if x and context have different sizes
        if x.size() != context.size() and self.args.spatialCross:
            # Create a mask to select even and odd indices
            even_indices = torch.arange(0, sim.size(0), 2, device=sim.device)
            odd_indices = even_indices + 1
            
            # Ensure odd_indices are within bounds
            odd_indices = odd_indices[odd_indices < sim.size(0)]
            
            # Copy attention maps for odd indices from the previous even index
            sim[odd_indices] = sim[even_indices]
            #sim[even_indices] = sim[odd_indices]
            
            

        if exists(mask):
            mask = rearrange(mask, 'b j -> b 1 1 j')
            max_neg_value = -torch.finfo(sim.dtype).max
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        
        return self.to_out(out)




def get_subsequent_mask(seq):
    ''' For masking out the subsequent info. '''
    #'seq shape', seq.shape)
    sz_b, len_s = seq.size()
    subsequent_mask = torch.triu(
        torch.ones((len_s, len_s), device=seq.device, dtype=torch.uint8), diagonal=1)
    subsequent_mask = subsequent_mask.unsqueeze(0).expand(sz_b, -1, -1)  # b x ls x ls

    return subsequent_mask

def conv_nd(dims, *args, **kwargs):
    """
    Create a 1D, 2D, or 3D convolution module.
    """
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")


class BasicTransformerBlock(nn.Module):
    def __init__(self,args, dim, n_heads, d_head, dropout=0., context_dim=None, gated_ff=True, checkpoint=True):
        super().__init__()
        self.args= args
        self.attn1 = CrossAttention(args,query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention for the image
        self.attnc = CrossAttention(args,query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention for the context
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        self.attn2 = CrossAttention(args,query_dim=dim, context_dim=context_dim,
                                    heads=n_heads, dim_head=d_head, dropout=dropout)  # is self-attn if context is none
        
        self.attn22 = CrossAttention(args,query_dim=dim, context_dim=context_dim,
                                    heads=n_heads, dim_head=d_head, dropout=dropout)  # is self-attn if context is none

        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, context=None,allStyImgAvg=None):
        return checkpoint(self._forward, (x, context,allStyImgAvg), self.parameters(), self.checkpoint)
    
    def _forward(self, x, context=None,allStyImgAvg=None):
        
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context=context, mask=None) + x
        x = self.ff(self.norm3(x)) + x

        if self.args.diffPen:
            
            if self.args.allStyImgAvg:
                
                # Create a mask to select even and odd indices
                even_indices = torch.arange(0, allStyImgAvg.size(0), 2, device=allStyImgAvg.device)
                odd_indices = even_indices + 1
                
                # Ensure odd_indices are within bounds
                odd_indices = odd_indices[odd_indices < allStyImgAvg.size(0)]
                
                # Copy attention maps for odd indices from the previous even index
                #allStyImgAvg[odd_indices] = #(allStyImgAvg[even_indices] + allStyImgAvg[odd_indices])/2
                #sim[even_indices] = sim[odd_indices]
                
                allStyImgAvg =  allStyImgAvg
                
            try:
                temp = self.attn22(self.norm2(x), context=allStyImgAvg, mask=None)
                x =  temp + x 
            except Exception as e:
                print("\n\t x.shape:",x.shape," temp.shape:",temp.shape)
            
               
        #print("\n\t self.args:",self.args)
        return x



class SpatialTransformer(nn.Module):
    """
    Transformer block for image-like data.
    First, project the input (aka embedding)
    and reshape to b, t, d.
    Then apply standard transformer action.
    Finally, reshape to image
    """
    def __init__(self,args, in_channels, n_heads, d_head,
                 depth=1, dropout=0., context_dim=None, part='encoder', vocab_size=None):
        super().__init__()
        self.args = args
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)

        self.proj_in = nn.Conv2d(in_channels,
                                 inner_dim,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)

        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock(self.args ,inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim)
                for d in range(depth)]
        )

        self.proj_out = zero_module(nn.Conv2d(inner_dim,
                                              in_channels,
                                              kernel_size=1,
                                              stride=1,
                                              padding=0))
        self.part = part
    def forward(self, x, context=None,allStyImgAvg=None):
        # note: if no context is given, cross-attention defaults to self-attention
        #print('x spatial trans in', x.shape)
        
        
        # note: if no context is given, cross-attention defaults to self-attention
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        x = self.proj_in(x)
        if self.part != 'sca':
            x = rearrange(x, 'b c h w -> b (h w) c')
    
        for block in self.transformer_blocks:
            x = block(x, context=context,allStyImgAvg=allStyImgAvg)
        if self.part != 'sca':
            x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        x = self.proj_out(x)
        return x + x_in



# dummy replace
def convert_module_to_f16(x):
    pass

def convert_module_to_f32(x):
    pass

def normalization(channels):
    """
    Make a standard normalization layer.
    :param channels: number of input channels.
    :return: an nn.Module for normalization.
    """
    return GroupNorm32(32, channels)

class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb, context):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb, context=None,allStyImgAvg=None):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
                
            elif isinstance(layer, SpatialTransformer):
                x = layer(x, context,allStyImgAvg)
                
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None, padding=1):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = nn.Conv2d(self.channels, self.out_channels, 3, padding=padding)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x

class TransposedUpsample(nn.Module):
    'Learned 2x upsampling without padding'
    def __init__(self, channels, out_channels=None, ks=5):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels

        self.up = nn.ConvTranspose2d(self.channels,self.out_channels,kernel_size=ks,stride=2)

    def forward(self,x):
        return self.up(x)


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None,padding=1):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = nn.Conv2d(#dims,
                 self.channels, self.out_channels, 3, stride=stride, padding=padding
            )
        else:
            assert self.channels == self.out_channels
            self.op = nn.AvgPool2d(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = nn.Conv2d(
                channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = nn.Conv2d(channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.
        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )


    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
            
        # if context is None:
        #     context= torch.zeros(emb.shape).to(emb.device)
        
        # emb = torch.cat([emb, context], dim=-1)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h





class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.
    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        if use_new_attention_order:
            # split qkv before split heads
            self.attention = QKVAttention(self.num_heads)
        else:
            # split heads before split qkv
            self.attention = QKVAttentionLegacy(self.num_heads)

        self.proj_out = zero_module(nn.Conv2d(channels, channels, 1))

    def forward(self, x):
        return checkpoint(self._forward, (x,), self.parameters(), True)   # TODO: check checkpoint usage, is True # TODO: fix the .half call!!!
        #return pt_checkpoint(self._forward, x)  # pytorch

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


def count_flops_attn(model, _x, y):
    """
    A counter for the `thop` package to count the operations in an
    attention operation.
    Meant to be used like:
        macs, params = thop.profile(
            model,
            inputs=(inputs, timestamps),
            custom_ops={QKVAttention: QKVAttention.count_flops},
        )
    """
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    # We perform two matmuls with the same number of ops.
    # The first computes the weight matrix, the second computes
    # the combination of the value vectors.
    matmul_ops = 2 * b * (num_spatial ** 2) * c
    model.total_ops += torch.DoubleTensor([matmul_ops])


class QKVAttentionLegacy(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )  # More stable with f16 than dividing afterwards
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = torch.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention and splits in a different order.
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (3 * H * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )  # More stable with f16 than dividing afterwards
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = torch.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


##################################################################################

    
class Word_Attention(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(Word_Attention, self).__init__()
        self.linear_query = nn.Linear(input_size, hidden_size)
        self.linear_key = nn.Linear(input_size, hidden_size)
        self.linear_value = nn.Linear(input_size, hidden_size)
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        query = self.linear_query(x)
        key = self.linear_key(x)
        value = self.linear_value(x)
        
        # Calculate attention scores
        scores = query @ key.transpose(-2, -1)
        scores = self.softmax(scores)
        
        # Calculate weighted sum of the values
        word_embedding = scores @ value
        return word_embedding


class CharacterEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, max_seq_len):
        super(CharacterEncoder, self).__init__()
        self.embedding = nn.Embedding(input_size, hidden_size)
        self.attention = Word_Attention(hidden_size, hidden_size)

        self.embedding_dim = hidden_size
        self.max_seq_len = max_seq_len
        self.positional_encoding = self.get_positional_encoding()

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        x = self.embedding(x)
        #Remove positional encoding for ablation study
        x += self.positional_encoding[:x.size(1), :].to(x.device)
        word_embedding = self.attention(x)
        return word_embedding
    
    def get_positional_encoding(self):
        positional_encoding = torch.zeros(self.max_seq_len, self.embedding_dim)
        for pos in range(self.max_seq_len):
            for i in range(0, self.embedding_dim, 2):
                positional_encoding[pos, i] = math.sin(pos / (10000 ** (i / self.embedding_dim)))
                positional_encoding[pos, i + 1] = math.cos(pos / (10000 ** ((i + 1) / self.embedding_dim)))
        return positional_encoding



class Style_Image_Encoder(nn.Module):
    def __init__(self, dim, n_heads, d_head, dropout=0., context_dim=None, gated_ff=True, checkpoint=True):
        super().__init__()
        #self.weights = ResNet18_Weights.DEFAULT
        
        #num_ftrs = self.image_encoder.fc.in_features
        #self.attn1 = CrossAttention(query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention for the image
        #self.attnc = CrossAttention(query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention for the context
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        self.attn2 = CrossAttention(query_dim=dim, context_dim=context_dim,
                                    heads=n_heads, dim_head=d_head, dropout=dropout)  # is self-attn if context is none
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, styleEmb=None):
        return checkpoint(self._forward, (x, styleEmb), self.parameters(), self.checkpoint)
    
    # x:(BS,256,320) styleEmb:(BS,10,320)
    
    def _forward(self, x, styleEmb=None):
        
        #x = self.attn1(self.norm1(x)) + x
        x = self.attn2(x, styleEmb=styleEmb, mask=None) + x
        #x = self.attn2(self.norm2(x), context=context, mask=None) + x
        x = self.ff(self.norm3(x)) + x
        return x


##################################################################################

class UNetModel(nn.Module):
    """
    The full UNet model with attention and timestep embedding.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param num_res_blocks: number of residual blocks per downsample.
    :param attention_resolutions: a collection of downsample rates at which
        attention will take place. May be a set, list, or tuple.
        For example, if this contains 4, then at 4x downsampling, attention
        will be used.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param conv_resample: if True, use learned convolutions for upsampling and
        downsampling.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param num_classes: if specified (as an int), then this model will be
        class-conditional with `num_classes` classes.
    :param use_checkpoint: use gradient checkpointing to reduce memory usage.
    :param num_heads: the number of attention heads in each attention layer.
    :param num_heads_channels: if specified, ignore num_heads and instead use
                               a fixed channel width per attention head.
    :param num_heads_upsample: works with num_heads to set a different number
                               of heads for upsampling. Deprecated.
    :param use_scale_shift_norm: use a FiLM-like conditioning mechanism.
    :param resblock_updown: use residual blocks for up/downsampling.
    :param use_new_attention_order: use a different attention pattern for potentially
                                    increased efficiency.
    """

    def __init__(
        self,        
        args,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=-1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        use_spatial_transformer=True,    # custom transformer support
        transformer_depth=1,              # custom transformer support
        context_dim=768,                 # custom transformer support
        vocab_size=256,                  # custom transformer support
        n_embed=None,                     # custom support for prediction of discrete ids into codebook of first stage vq model
        legacy=False, 
        max_seq_len=20,
        #mix_rate=0.5
    ):
        super().__init__()
        
        #print("\n\t args:",args)
        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        if num_heads == -1:
            assert num_head_channels != -1, 'Either num_heads or num_head_channels has to be set'

        if num_head_channels == -1:
            assert num_heads != -1, 'Either num_heads or num_head_channels has to be set'

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.predict_codebook_ids = n_embed is not None
        self.args = args

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        
        self.norm = nn.LayerNorm(320)

        self.max_seq_len = max_seq_len
        if self.args.transformer==1:
            #print("1.")
            from models.fusion2 import Mix_TR
            self.mix_net = Mix_TR(d_model=512)
        elif self.args.multiHeadAttention==1:
            from models.fusion3 import Mix_TR
            #print("\n\t QKV")
            self.mix_net = Mix_TR(d_model=320)
        elif self.args.sameStyleCrop==1:
            #print("2.")

            from models.fusion4 import Mix_TR
            self.mix_net = Mix_TR(d_model=320)

        self.word_emb = CharacterEncoder(vocab_size, context_dim, max_seq_len).to(args.device)
        
        #==================== INPUT BLOCK ====================
        if self.num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_embed_dim)

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        #num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=dim_head,
                            use_new_attention_order=use_new_attention_order,
                        ) if not use_spatial_transformer else SpatialTransformer(self.args,
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        if num_head_channels == -1:
            dim_head = ch // num_heads
        else:
            num_heads = ch // num_head_channels
            dim_head = num_head_channels
        if legacy:
            #num_heads = 1
            dim_head = ch // num_heads if use_spatial_transformer else num_head_channels

        #==================== MIDDLE BLOCK ====================
        
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=dim_head,
                use_new_attention_order=use_new_attention_order,
            ) if not use_spatial_transformer else SpatialTransformer(self.args,
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
                        ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch

        
        #==================== OUTPUT BLOCK ====================
        
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=model_channels * mult,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        #num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=dim_head,
                            use_new_attention_order=use_new_attention_order,
                        ) if not use_spatial_transformer else SpatialTransformer(self.args,
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
                        )
                    )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1)),
        )
        if self.predict_codebook_ids:
            self.id_predictor = nn.Sequential(
            normalization(ch),
            nn.Conv2d(model_channels, n_embed, 1),
            nn.LogSoftmax(dim=1)  # change to cross_entropy and produce non-normalized logits
        )
        
        self.interpolation = args.interpolation
        
    
    def convert_to_fp16(self):
        """
        Convert the torso of the model to float16.
        """
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """
        Convert the torso of the model to float32.
        """
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)
  
    #   forward(     x,style,style, timesteps ,context, y)

    def forward(self, i,x,allStyImgAvg,new_style_images=None, original_images=None, timesteps=None, context=None, y=None,epoch = None, original_context=None, or_images=None, mix_rate=None, **kwargs):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param context: conditioning plugged in via crossattn
        :param y: an [N] Tensor of labels, if class-conditional.
        :return: an [N x C x ...] Tensor of outputs.
        """
        #print("allStyImgAvg.shape:",allStyImgAvg.shape)
        #print("\n \t x.shape:",x.shape," new_style_images.shape.shape:",new_style_images.shape," original_images.shape:",original_images.shape)
        #print("\n \t timesteps.shape.shape:",timesteps.shape)
        #print("\n \t context.shape:",context.shape)
        
        #print('y', y.shape)        
        #print('y', y)
        #print("\n \t 2.context.shape:",context.shape)
        
        if not allStyImgAvg.shape[-1] == 320:
            allStyImgAvg = allStyImgAvg.permute(0,2,1)
        
        assert (y is not None) == (
            self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"
        hs = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)
        
        
        if self.num_classes is not None:
            assert y.shape == (x.shape[0],)
        
        #if you want to explore interpolation between 2 random styles you can go to the --interpolation argument in the train.py file
        if self.interpolation:
            mix_rate = None
            if mix_rate is not None:
                print('interpolation')
                s1 = random.randint(0, 338)
                s2 = random.randint(0, 338)
                while s1 == s2:
                    s2 = random.randint(0, 338)
                y1 = torch.tensor([s1]).long().to(x.device)
                y2 = torch.tensor([s2]).long().to(x.device)
                y1 = self.label_emb(y1).to(x.device)
                y2 = self.label_emb(y2).to(x.device)
            
                y = (1-mix_rate)*y1 + mix_rate*y2
                
                y = y.to(x.device)
                emb = emb + y #self.label_emb(y)
            else:
                emb = emb + self.label_emb(y) 
        else:
            
            if not self.args.diffPen:
                emb = emb #+ self.label_emb(y)  
            else:
                pass
            
            
        if context is not None:
            #Word embedding
            context = self.word_emb(context)
        
        if self.args.sameStyleCrop or ((self.args.multiHeadAttention or self.args.transformer) and self.args.addEmb):
            contextStyle, high_nce_emb, low_nce_emb = self.mix_net(new_style_images,context)
            #print(" context.shape:",context.shape," contextStyle.shape:",contextStyle.shape," epoch:",epoch)
            
            # context.shape: torch.Size([512, 10, 320])  contextStyle.shape: torch.Size([512, 10, 320])
            
            if self.args.addEmb:
                
                context = self.norm(context)        # Normalizes across the embedding dimension (dim=2)
                contextStyle = self.norm(contextStyle)

                context = context + contextStyle
            else:
                context = contextStyle

        if self.args.multiHeadAttention:
            
            #print("\n\t multihead attention!!!")
            contextStyle, high_nce_emb, low_nce_emb = self.mix_net(new_style_images,context)
            #print(" context.shape:",context.shape," contextStyle.shape:",contextStyle.shape," epoch:",epoch)
            
            # context.shape: torch.Size([512, 10, 320])  contextStyle.shape: torch.Size([512, 10, 320])
            
            if self.args.addEmb:
                
                context = self.norm(context)        # Normalizes across the embedding dimension (dim=2)
                contextStyle = self.norm(contextStyle)

                context = context + contextStyle
            else:
                context = contextStyle

        
        h = x.type(self.dtype)
        
        #INPUT BLOCKS
        for module in self.input_blocks:
            h = module(h, emb, context,allStyImgAvg)
            hs.append(h)
        
        #MIDDLE BLOCK
        
        """
            2.
        """       
        if i<self.args.featureInjectionSteps and self.args.featureInjection:

            #steps = 0
            strength = self.args.featureInjection            
            # Split tensor into even and odd tensors
            even_indices = h[0::2]  # Select every even-indexed tensor (0, 2, 4, ...)
            odd_indices = h[1::2]   # Select every odd-indexed tensor (1, 3, 5, ...)

            # Add consecutive tensors (even with the next odd one)
            result = strength * even_indices + odd_indices

            # If you want to keep the shape consistent, you can concatenate the result in the appropriate format
            #new_h = torch.zeros_like(h)
            h[0::2] = result
            #h[1::2] = h[1::2]

        h = self.middle_block(h, emb, context,allStyImgAvg)
        
        #print("\n\t h.shape:",h.shape)
        
        hReturn = h.clone()
        
        if i<self.args.featureInjectionSteps and self.args.featureInjection:
            
            """
                1.
            """        
            strength = self.args.featureInjection            

            # Split tensor into even and odd tensors
            even_indices = h[0::2]  # Select every even-indexed tensor (0, 2, 4, ...)
            odd_indices = h[1::2]   # Select every odd-indexed tensor (1, 3, 5, ...)

            # Add consecutive tensors (even with the next odd one)
            result = strength * even_indices + odd_indices

            # If you want to keep the shape consistent, you can concatenate the result in the appropriate format
            #new_h = torch.zeros_like(h)
            h[0::2] = result
            #h[1::2] = h[1::2]

        
        #OUTPUT BLOCKS
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, emb, context,allStyImgAvg)
            
        h = h.type(x.dtype)
        
        if self.predict_codebook_ids:
            
            if self.args.wordEmb:
                return self.id_predictor(h),hReturn
            else:
                return self.id_predictor(h),hReturn
        else:
            

            if self.args.wordEmb:
                return self.out(h),hReturn
            else:
                return self.out(h)

def dummy_forward_call(unetmodel,opt):
    
    # Dummy inputs based on the shapes you provided
    BS = 2
    x = torch.randn(BS, 4, 8, 36).to(opt.device)  # Shape [BS, 4, 8, 36]
    style = torch.randn(BS, 3, 64, 256).to(opt.device)  # Shape [BS, 2, 64, 352]
    laplace = torch.randn(BS, 2, 64, 352).to(opt.device)  # Shape [BS, 2, 64, 352]
    content = torch.randn(BS, 9, 16, 16).to(opt.device)  # Shape [BS, 9, 16, 16]
    wid = torch.randint(0, 100, (BS,)).to(opt.device)  # Shape [BS] (random integer tensor for wid)
    context = torch.randn(BS, 512).to(opt.device)  # Example shape for context (you can adjust)
    y = torch.randn(BS).to(opt.device)  # Dummy target tensor
    timesteps = torch.randint(0, 10, (BS,)).to(opt.device)  # Random timesteps tensor
    tag = 'train'  # Tag string indicating the training phase


    # Dummy inputs based on the shapes you provided
    x = torch.randn(BS, 4, 8, 36).to(opt.device)  # Shape [BS, 4, 8, 36]
    #style = torch.randn(BS, 2, 8, 36).to(opt.device)  # Shape [BS, 2, 64, 352]
    laplace = torch.randn(BS, 2, 8, 36).to(opt.device)  # Shape [BS, 2, 64, 352]
    content = torch.randn(BS, 9, 16, 16).to(opt.device)  # Shape [BS, 9, 16, 16]
    wid = torch.randint(0, 100, (BS,)).to(opt.device)  # Shape [BS] (random integer tensor for wid)
    #context = torch.randn(BS, 320).to(opt.device)  # Example shape for context (you can adjust)

    text_features = torch.Size([BS, 10])
    #context = torch.randint(text_features).to(opt.device)

    context = torch.randint(0,52, (BS, 10)).to(opt.device)  # Random integers between 0 and 100 with shape [BS, 10]


    y = torch.randint(0, 339, (BS,), dtype=torch.long).to(opt.device)  # Integer tensor

    #y = torch.randn(BS).to(opt.device)  # Dummy target tensor
    timesteps = torch.randint(0, 10, (BS,)).to(opt.device)  # Random timesteps tensor
    tag = 'train'  # Tag string indicating the training phase


    # Calling the forward method of UNetModel with these dummy inputs
    
    #print(x.shape,y.shape)
    #                   forward(x,style,original_images, timesteps=None, context=None, y=None, original_context=None, or_images=None, mix_rate=None, **kwargs)
    
    styleAvg = torch.randn([x.shape[0],16,320])
    styleAvg = styleAvg.to(opt.device)
    output = unetmodel.forward(x,styleAvg,style,style, timesteps ,context, y)
    
    print("\n\t output.shape =",output.shape)
        
    # Print the output or return it for further processing
    output = list(output)[0]
    print(f"Forward pass output: {output.shape}")



if __name__ == "__main__":
    
    '''Main function'''
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--num_workers', type=int, default=4) 
    parser.add_argument('--img_size', type=int, default=(64, 256))  
    parser.add_argument('--dataset', type=str, default='iam', help='iam or other dataset') 
    #UNET parameters
    parser.add_argument('--channels', type=int, default=4, help='if latent is True channels should be 4, else 3')  
    parser.add_argument('--emb_dim', type=int, default=320)
    parser.add_argument('--num_heads', type=int, default=10)
    parser.add_argument('--num_res_blocks', type=int, default=1)
    #parser.add_argument('--save_path', type=str, default='./save_path/')
    parser.add_argument('--device', type=str, default='cuda:0') 
    parser.add_argument('--wandb_log', type=bool, default=False)
    parser.add_argument('--latent', type=bool, default=True)
    parser.add_argument('--img_feat', type=bool, default=True)
        
    parser.add_argument('--interpolation', type=bool, default=False)
    parser.add_argument('--writer_dict', type=str, default='./writers_dict.json') #
    parser.add_argument('--stable_dif_path', type=str, default="/cluster/datastore/aniketag/allData/supportingSoftwares/stableDiffusion/", help='path to stable diffusion')
    parser.add_argument('--iam_path', type=str, default='/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/', help='path to iam dataset (images 64x256)')

    # experiment wise changing parameter
    

    parser.add_argument('--stopFlag', type=str, default = "./flags/stopFlag.txt",help ="flag to stop program") # partialLoad
    parser.add_argument('--partialLoad',  type=int, default=0)

    parser.add_argument('--imgConditioned', type=int, default=0,help = "entire original image passed through preprocessing part and those embedding added with text embeddings")
    parser.add_argument('--vaeFromDict', type=int, default=1)
    parser.add_argument('--wrdChrWrStyl', type=int, default=0)
    parser.add_argument('--charImages', type=int, default=0)
    parser.add_argument('--augMaps', type=int, default=0,help = "This augments the feature map ath the training time")
    parser.add_argument('--attentionMaps', type=int, default=0,help= "return attention maps")
    parser.add_argument('--attentionVisualition', type=int, default=0,help= "visualise attention maps")
    #parser.add_argument('--noWriter', type=int, default=0,help= "visualise attention maps")
    parser.add_argument('--ocrTraining', type=int, default=0) 
    parser.add_argument('--erase', type=int, default=0,help = "draw verticle lines which erases input image ") 
    parser.add_argument('--charLevelEmb', type=int, default=0,help = "the word level embeddings are calculated by concatenating char level embeddings")
    parser.add_argument('--transformer', type=int, default=0, help='uses transformer to extract style')
    parser.add_argument('--multiHeadAttention', type=int, default=0, help='uses multiHeadAttention to extract style')
    parser.add_argument('--sameStyleCrop', type=int, default=0, help='uses same image crop fraom writer as a style instead of random crop')
    parser.add_argument('--addEmb', type=int, default=0, help='add context and stylre embedding')

    args = parser.parse_args()
    
    print("\n Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")    

    print("\n")

    unet = UNetModel(args,image_size = args.img_size, in_channels=args.channels, model_channels=args.emb_dim,
                     out_channels=args.channels, num_res_blocks=args.num_res_blocks,
                     attention_resolutions=(1,1), channel_mult=(1, 1), num_heads=args.num_heads, 
                     num_classes=339, context_dim=args.emb_dim, vocab_size=53,max_seq_len=20).to(args.device)    

    dummy_forward_call(unet,args)






