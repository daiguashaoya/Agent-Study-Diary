"""把 RMSNorm、RoPE、GQA 与 SwiGLU 组成一个 Pre-Norm 块。"""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Day10" / "理论与实践讲解"))
from gqa_cache import GQA


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        z = x.float()
        inv_rms = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + self.eps)
        return (z * inv_rms * self.weight).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class RoPE(nn.Module):
    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        if head_dim <= 0 or head_dim % 2:
            raise ValueError("RoPE 需要正偶数头维度")
        exponent = torch.arange(0, head_dim, 2).float() / head_dim
        self.register_buffer("inv_freq", base ** (-exponent))

    def forward(self, x, offset=0):
        t = x.size(-2)
        positions = torch.arange(offset, offset + t, device=x.device).float()
        angles = torch.outer(positions, self.inv_freq.float())
        cos, sin = angles.cos(), angles.sin()
        a, b = x[..., 0::2].float(), x[..., 1::2].float()
        pairs = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
        return pairs.flatten(-2).to(x.dtype)


class TransformerBlock(nn.Module):
    def __init__(self, dim=64, heads=8, kv_heads=2, hidden=128):
        super().__init__()
        if heads <= 0 or dim % heads:
            raise ValueError("头数须为正且能整除模型宽度")
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.attn = GQA(dim, heads, kv_heads, rope=RoPE(dim // heads))
        self.ffn = SwiGLU(dim, hidden)

    def forward(self, x, past_key_value=None, attention_mask=None):
        delta, cache = self.attn(self.norm1(x), past_key_value, attention_mask)
        h = x + delta
        return h + self.ffn(self.norm2(h)), cache


def main():
    torch.manual_seed(11)
    rope = RoPE(8)
    q, k = torch.randn(2, 1, 1, 8), torch.randn(2, 1, 1, 8)
    torch.testing.assert_close(rope(q, 2).norm(dim=-1), q.norm(dim=-1))
    left = (rope(q, 2) * rope(k, 5)).sum(-1)
    right = (rope(q, 9) * rope(k, 12)).sum(-1)
    torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)

    block = TransformerBlock()
    x = torch.randn(2, 6, 64)
    full, _ = block(x)
    with torch.no_grad():
        prefix, cache = block(x[:, :4])
        tail, _ = block(x[:, 4:], cache)
        torch.testing.assert_close(torch.cat((prefix, tail), 1), full, atol=1e-5, rtol=1e-5)
    full.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
    print("旋转保长、相对位置、分段推理和梯度检查通过。输出", list(full.shape))


if __name__ == "__main__":
    main()
