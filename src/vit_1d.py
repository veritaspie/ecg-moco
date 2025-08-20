"""
PyTorch Implementation of Vision Transformer
("An Image is Worth 16X16 Words: Transformers for Image Recognition at Scale")

Reference
- Paper: https://arxiv.org/abs/2010.11929
- Code: https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit_1d.py
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from drop import DropPath


__all__ = ['ViT']

@torch.no_grad()
def get_1d_sincos_pos_embed(embed_dim: int,
                            grid_size: int,
                            temperature: float = 10000,
                            num_extra_tokens: int = 0):
    """Positional embedding for 1D patches.
    """
    assert (embed_dim % 2) == 0, 'feature dimension must be multiple of 2 for sincos emb'
    grid = torch.arange(grid_size, dtype=torch.float32)

    omega = torch.arange(embed_dim // 2, dtype=torch.float32) / (embed_dim / 2.)
    omega = 1. / (temperature ** omega)

    grid = grid.flatten()[:, None] * omega[None, :]
    pos_embed = torch.cat((grid.sin(), grid.cos()), dim=1)

    if num_extra_tokens:
        pos_embed = torch.cat((torch.zeros(num_extra_tokens, embed_dim), pos_embed), dim=0)

    return pos_embed.unsqueeze(0)  # (1, L, D)



class PreNorm(nn.Module):
    def __init__(self,
                 dim: int,
                 fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    """
    MLP Module with GELU activation fn + dropout.
    """
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 hidden_dim: int,
                 drop_out_rate=0.):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                 nn.GELU(),
                                 nn.Dropout(drop_out_rate),
                                 nn.Linear(hidden_dim, output_dim),
                                 nn.Dropout(drop_out_rate))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 heads: int = 8,
                 dim_head: int = 64,
                 qkv_bias: bool = True,
                 drop_out_rate: float = 0.,
                 attn_drop_out_rate: float = 0.,
                 use_flash_attention = False):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == input_dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(attn_drop_out_rate)
        self.to_qkv = nn.Linear(input_dim, inner_dim * 3, bias=qkv_bias)

        if project_out:
            self.to_out = nn.Sequential(nn.Linear(inner_dim, output_dim),
                                        nn.Dropout(drop_out_rate))
        else:
            self.to_out = nn.Identity()

        self.attn_drop_out_rate = attn_drop_out_rate
        self.use_flash_attention = use_flash_attention

    def forward(self, x):
        with torch.autocast(device_type=x.device.type):
            # if torch version >= "2.0.0" use F.scaled_dot_product_attention
            if hasattr(F, 'scaled_dot_product_attention'):
                qkv = self.to_qkv(x).chunk(3, dim=-1)
                b, n, _ = qkv[0].shape
                q, k, v = map(lambda t: t.view(b, n, self.heads, -1).transpose(1, 2), qkv)
                out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
            else:
                if self.use_flash_attention:
                    from flash_attn import flash_attn_qkvpacked_func
                    b, n, _ = x.shape
                    qkv = self.to_qkv(x).view(b, n, 3, self.heads, -1)  # (batch_size, seqlen, 3, nheads, headdim)
                    out = flash_attn_qkvpacked_func(qkv, self.attn_drop_out_rate)   # (batch_size, seqlen, nheads, headdim)
                else:
                    qkv = self.to_qkv(x).chunk(3, dim=-1)
                    b, n, _ = qkv[0].shape
                    q, k, v = map(lambda t: t.view(b, n, self.heads, -1).transpose(1, 2), qkv)
                    dots = torch.matmul(q.float(), k.float().transpose(-1, -2)) * self.scale
                    attn = self.attend(dots)
                    attn = self.dropout(attn)
                    out = torch.matmul(attn, v.float())
                    out = out.transpose(1, 2)

            out = out.reshape(b, n, -1)
            out = self.to_out(out)
            
            return out


class TransformerBlock(nn.Module):
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 hidden_dim: int,
                 heads: int = 8,
                 dim_head: int = 32,
                 qkv_bias: bool = True,
                 drop_out_rate: float = 0.,
                 attn_drop_out_rate: float = 0.,
                 drop_path_rate: float = 0.,
                 use_flash_attention: bool = False):
        super().__init__()
        attn = Attention(input_dim=input_dim,
                         output_dim=output_dim,
                         heads=heads,
                         dim_head=dim_head,
                         qkv_bias=qkv_bias,
                         drop_out_rate=drop_out_rate,
                         attn_drop_out_rate=attn_drop_out_rate,
                         use_flash_attention=use_flash_attention)
        self.attn = PreNorm(dim=input_dim,
                            fn=attn)
        self.droppath1 = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

        ff = FeedForward(input_dim=output_dim,
                         output_dim=output_dim,
                         hidden_dim=hidden_dim,
                         drop_out_rate=drop_out_rate)
        self.ff = PreNorm(dim=output_dim,
                          fn=ff)
        self.droppath2 = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x):
        x = self.droppath1(self.attn(x)) + x
        x = self.droppath2(self.ff(x)) + x
        return x


class OverlapPatchEmbed(nn.Module):
    """Signal to Patch Embedding with Overlapping
    Reference:
        paper: https://arxiv.org/abs/2106.13797
        code: https://github.com/whai362/PVT
    """
    def __init__(self, patch_size=75, stride=75, in_chans=12, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            fan_out = m.kernel_size[0] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        return x


class ViT(nn.Module):
    def __init__(self,
                 in_channels: int,
                 num_classes: int,
                 seq_len: int,
                 patch_size: int,
                 embed_dim: int = 768,
                 depth: int = 12,
                 mlp_dim: int = 3072,
                 heads: int = 12,
                 dim_head: int = 64,
                 normalize_input: bool = True,
                 qkv_bias: bool = True,
                 drop_out_rate: float = 0.,
                 attn_drop_out_rate: float = 0.,
                 drop_path_rate: float = 0.,
                 sinusoid_pos_embed: bool = False,
                 use_cls_token: bool = True,
                 use_flash_attention: bool = False,
                 pooling: str = "CLS OR MEAN",
                ):
        super().__init__()
        self.sinusoid_pos_embed = sinusoid_pos_embed
        self.use_cls_token = use_cls_token
        self.embed_dim = embed_dim
        assert embed_dim == heads * dim_head
        self.in_channels = in_channels

        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        assert seq_len % patch_size == 0, 'The sequence length must be divisible by the patch size.'
        
        patch_dim = in_channels * patch_size
        
        if normalize_input:
            self.to_patch_embedding = nn.Sequential(
                nn.Identity(),
                nn.LayerNorm(patch_dim),
                nn.Linear(patch_dim, embed_dim),
                nn.LayerNorm(embed_dim)
            )
        else:
            self.to_patch_embedding = nn.Sequential(
                nn.Linear(patch_dim, embed_dim),
                nn.LayerNorm(embed_dim)
            )

        if not self.sinusoid_pos_embed:
            self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + int(self.use_cls_token), embed_dim))
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(embed_dim))
        self.dropout = nn.Dropout(drop_out_rate)

        self.depth = depth
        drop_path_rate_list = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        for i in range(depth):
            block = TransformerBlock(input_dim=embed_dim,
                                     output_dim=embed_dim,
                                     hidden_dim=mlp_dim,
                                     heads=heads,
                                     dim_head=dim_head,
                                     qkv_bias=qkv_bias,
                                     drop_out_rate=drop_out_rate,
                                     attn_drop_out_rate=attn_drop_out_rate,
                                     drop_path_rate=drop_path_rate_list[i],
                                     use_flash_attention=use_flash_attention)
            self.add_module(f'block{i}', block)

        self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, num_classes) ### placeholder for later finetuning
        
        if self.sinusoid_pos_embed:
            pos_embed = get_1d_sincos_pos_embed(
                embed_dim, self.num_patches,
                num_extra_tokens = int(self.use_cls_token)
            )
            self.register_buffer('pos_embedding', pos_embed, persistent=False)
            
        self.pooling = pooling.lower()
        if self.pooling == "attention":
            self.pool_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim), requires_grad=False)
        
    def get_pos_embed(self):
        return self.pos_embedding
        
    def patchify(self, x:torch.Tensor) -> torch.Tensor:
        B, C, N = x.shape; P =self.patch_size
        assert N % P == 0
        x = x.transpose(1, 2).reshape(B, -1, C * P) # rearrange(x, "b c (n p) -> b n (p c)", p = P)
        return x 
    
    def run_transformer_blocks(self, x:torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        for i in range(self.depth):
            x = getattr(self, f'block{i}')(x)
        x = self.norm(x)
        return x

    def forward_features(self, input:torch.Tensor) -> torch.Tensor:
        x = self.patchify(input)  # (b, num_patches, patch_dim)
        x = self.to_patch_embedding(x)
        B, _, __ = x.shape
        
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1)
            x = torch.cat((cls_tokens.unsqueeze(1), x), dim=1)
        
        x += self.get_pos_embed().to(x.device)  # add positional embedding
        x = self.run_transformer_blocks(x)  # transformer blocks
        return x

    def pool_features(self, input:torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls or mean" and self.use_cls_token:
            return input[:, 0]
        elif self.pooling == "cls or mean":
            return input.mean(dim=1)
        elif self.pooling == "mean":
            return input.mean(dim=1)
        elif self.pooling == "attention":
            # Use the pool token for attention pooling
            B, N, D = input.shape
            query = self.pool_token.expand(B, -1, -1).to(input.device)
            h = torch.matmul(query, input.transpose(1, 2)) * (self.embed_dim ** -0.5)
            h = F.softmax(h, dim=-1) # (B, 1, N)
            h = torch.matmul(h, input)  # (B, 1, D)
            return h.squeeze(1)  # (B, D)
        else:
            raise ValueError(f"Unsupported pooling method: {self.pooling}")
            
    def forward(self, input, **kwargs): ### function defined for finetuning
        x = self.forward_features(input)  # (b, num_patches + 1, embed_dim)
        out = self.pool_features(x)  # (b, embed_dim)
        return self.fc(out)

    @torch.no_grad()
    def forward_features_no_grad(self, input):
        return self.forward_features(input)

