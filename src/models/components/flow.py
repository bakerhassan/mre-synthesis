import torch
import math
import torch.nn as nn
import torch.nn.functional as F


def compute_3d_rope_frequencies(D: int, H: int, W: int, head_dim: int, base: float = 10000.0) -> torch.Tensor:
    """
    Computes mathematically sound 3D Rotary Positional Frequencies (RoPE) 
    for a flattened 3D spatial grid. Consistent across all axes.
    
    Args:
        D, H, W: Dimensions of the 3D volume (Depth, Height, Width)
        head_dim: Total hidden dimension size of a single attention head
        base: The geometric frequency base (default: 10000.0)
        
    Returns:
        freqs_3d: Tensor of shape [D*H*W, head_dim] ready for rotation multiplication
    """
    assert head_dim % 2 == 0, "Head dimension must be even for RoPE rotation pairs."
    half_dim = head_dim // 2

    dim_alloc = [half_dim // 3] * 3
    for i in range(half_dim % 3):
        dim_alloc[i] += 1
    dim_d, dim_h, dim_w = dim_alloc

    common_max_dim = max(dim_alloc)
    
    inv_freq_d = 1.0 / (base ** (torch.arange(0, dim_d, dtype=torch.float32) / common_max_dim))
    inv_freq_h = 1.0 / (base ** (torch.arange(0, dim_h, dtype=torch.float32) / common_max_dim))
    inv_freq_w = 1.0 / (base ** (torch.arange(0, dim_w, dtype=torch.float32) / common_max_dim))
    
    pos_d = torch.arange(D, dtype=torch.float32)
    pos_h = torch.arange(H, dtype=torch.float32)
    pos_w = torch.arange(W, dtype=torch.float32)
    
    angles_d = torch.einsum('i,j->ij', pos_d, inv_freq_d)
    angles_h = torch.einsum('i,j->ij', pos_h, inv_freq_h)
    angles_w = torch.einsum('i,j->ij', pos_w, inv_freq_w)
    
    angles_d = angles_d.view(D, 1, 1, dim_d).expand(D, H, W, dim_d)
    angles_h = angles_h.view(1, H, 1, dim_h).expand(D, H, W, dim_h)
    angles_w = angles_w.view(1, 1, W, dim_w).expand(D, H, W, dim_w)
    
    freqs_3d = torch.cat([angles_d, angles_h, angles_w], dim=-1)
    
    freqs_3d = freqs_3d.reshape(-1, half_dim)

    freqs_3d = torch.repeat_interleave(freqs_3d, repeats=2, dim=-1)
    
    return freqs_3d


def apply_rotary_emb_3d(q, k, freqs_3d):
    # q, k shapes: [B, N, num_heads, head_dim]
    # freqs_3d shape: [N, head_dim] (interleaved pairs)
    
    # Reshape freqs for broadcasting -> [1, N, 1, head_dim]
    freqs = freqs_3d.unsqueeze(0).unsqueeze(2) 
    
    # CONCEPTUALLY CORRECT: Isolate interleaved pairs
    # q1 contains even indices [0, 2, 4...], q2 contains odd indices [1, 3, 5...]
    q1 = q[..., ::2]
    q2 = q[..., 1::2]
    
    k1 = k[..., ::2]
    k2 = k[..., 1::2]
    
    # Interleave the swapped pairs back together: [-q2, q1, -q4, q3...]
    # stack along a new dimension and flatten to maintain adjacent pairing
    q_rot = torch.stack([-q2, q1], dim=-1).flatten(start_dim=-2)
    k_rot = torch.stack([-k2, k1], dim=-1).flatten(start_dim=-2)
    
    # Apply cosine and sine frequencies uniformly
    cos, sin = freqs.cos(), freqs.sin()
    q_out = (q * cos) + (q_rot * sin)
    k_out = (k * cos) + (k_rot * sin)
    
    return q_out, k_out




class Attention(nn.Module):
    def __init__(self, dim, num_heads=6, qkv_bias=False, attn_drop=0., proj_drop=0., DHW=(4, 8, 8)):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    # NEW: Accept freqs_3d from the main block
    def forward(self, x, freqs_3d=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        
        # --- APPLY 3D ROPE HERE ---
        if freqs_3d is not None:
            q, k = apply_rotary_emb_3d(q, k, freqs_3d)
            
        # Transpose for PyTorch's optimized attention: [B, num_heads, N, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-torch.arange(0, half, dtype=torch.float32) * math.log(10000) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.frequency_embedding_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return self.mlp(embedding)


def modulate_token_wise(x, shift, scale):
    return x * (1 + scale) + shift

class FinalLayer(nn.Module):
    # cond_dim is now larger because it holds both Time and T1 features
    def __init__(self, model_channels, out_channels, cond_dim):
        super().__init__()
        self.norm_final = RMSNorm(model_channels)
        self.linear = nn.Linear(model_channels, out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * model_channels)
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, c):
        # Chunk along dim=2 because c is [B, N, cond_dim]
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=2)
        x = modulate_token_wise(self.norm_final(x), shift, scale)
        return self.linear(x)

class Block_v1(nn.Module):
    def __init__(self, dim, num_heads, cond_dim,p, mlp_ratio=4.0, qkv_bias=False, attn_drop=0.0, proj_drop=0.0, DHW=(4, 8, 8)):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, num_heads, qkv_bias, attn_drop, proj_drop, DHW)
        self.norm2 = RMSNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )
        
        # Takes the fused (Time) condition
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * dim)
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)
        self.p = p

    def forward(self, x, c, freqs_3d=None):
        # Chunk along dim=2 for sequence length
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=2)
        
        if self.training:
            shift_msa = F.dropout(shift_msa, p=self.p)
            scale_msa = F.dropout(scale_msa, p=self.p)
            gate_msa  = F.dropout(gate_msa, p=self.p)
            shift_mlp = F.dropout(shift_mlp, p=self.p)
            scale_mlp = F.dropout(scale_mlp, p=self.p)
            gate_mlp  = F.dropout(gate_mlp, p=self.p)

        x_mod = modulate_token_wise(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa * self.attn(x_mod, freqs_3d=freqs_3d) # Removed unsqueeze from gates too
        
        x_mod2 = modulate_token_wise(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.mlp(x_mod2)
        return x

class SimpleTransformerAdaLN(nn.Module):
    def __init__(self, in_channels, model_channels, out_channels, num_res_blocks, num_heads, DHW, p=.2, cond_channels=32):
        super().__init__()
        self.model_channels = model_channels
        self.out_channels = out_channels
        
        # 1. Separate Projections
        self.time_embed = TimestepEmbedder(model_channels)
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.cond_proj = nn.Linear(cond_channels, model_channels)
        
        # The fused condition dimension (Time)
        self.cond_dim = 2*model_channels #TODO I multiplied by two assuming we will always have conditional signal. It will break
        
        head_dim = model_channels // num_heads
        freqs_3d = compute_3d_rope_frequencies(DHW[0], DHW[1], DHW[2], head_dim)
        self.register_buffer("freqs_3d", freqs_3d, persistent=False)
        
        num_tokens = DHW[0] * DHW[1] * DHW[2]
        # self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, model_channels))
        # nn.init.normal_(self.pos_embed, std=0.02)
        
        self.blocks = nn.ModuleList([
            Block_v1(model_channels, num_heads, self.cond_dim, p, DHW=DHW) for _ in range(num_res_blocks)
        ])

        self.final_layer = FinalLayer(model_channels, out_channels, self.cond_dim)

    def forward(self, x, t, condition=None):
        B, Cx, Dx, Hx, Wx = x.shape
        N = Dx * Hx * Wx
        
        # 1. Time Embedding: [B, model_channels]
        if t.ndim == 0:
            t = t * torch.ones(B, device=x.device)
        t_emb = self.time_embed(t * 1000)
        
        # 2. Process Noise: [B, N, model_channels]
        x_seq = x.view(B, Cx, -1).transpose(1, 2)
        x_seq = self.input_proj(x_seq) 
        
                # --- THE FUSION ---
        # Expand Time to match sequence length: [B, N, model_channels]
        t_emb_expanded = t_emb.unsqueeze(1).expand(-1, N, -1)
        
        if condition is not None:
            # 3. Process T1 Condition: [B, N, model_channels]
            B_c, C_c, D_c, H_c, W_c = condition.shape
            cond_seq = condition.view(B_c, C_c, -1).transpose(1, 2)
            cond_seq = self.cond_proj(cond_seq)
            # Concatenate Time and T1 along the channel dimension: [B, N, 2 * model_channels]
            c_fused = torch.cat([t_emb_expanded, cond_seq], dim=-1)
        else:
            c_fused = t_emb_expanded

        # 4. Pass through blocks
        for block in self.blocks:
            x_seq = block(x_seq, c_fused,freqs_3d=self.freqs_3d)

        out = self.final_layer(x_seq, c_fused)
        
        return out.transpose(1, 2).reshape(B, self.out_channels, Dx, Hx, Wx)
    
        