"""Day 29 闭卷题。完整序列的因果 GQA，以及可合并的 LoRA 线性层。"""
import math

import torch
from torch import nn


class GQA(nn.Module):
    def __init__(self, dim=32, num_q_heads=4, num_kv_heads=2):
        super().__init__()
        if (min(dim, num_q_heads, num_kv_heads) < 1 or dim % num_q_heads
                or num_q_heads % num_kv_heads):
            raise ValueError("要求正整数头数，且 dim 能被 Q 头数整除，Q 头数能被 KV 头数整除")
        self.hq, self.hk = num_q_heads, num_kv_heads
        self.d = dim // self.hq
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, self.hk * self.d, bias=False)
        self.v = nn.Linear(dim, self.hk * self.d, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        b, t, c = x.shape
        q = self.q(x).reshape(b, t, self.hq, self.d).transpose(1, 2)
        k = self.k(x).reshape(b, t, self.hk, self.d).transpose(1, 2)
        v = self.v(x).reshape(b, t, self.hk, self.d).transpose(1, 2)
        # 连续的多个 Q 头共享一个 KV 头。闭卷版显式扩头，便于核对顺序。
        group = self.hq // self.hk
        k, v = (z.repeat_interleave(group, dim=1) for z in (k, v))
        scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.d)
        future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(-1)
        context = weights.to(v.dtype) @ v
        return self.out(context.transpose(1, 2).reshape(b, t, c))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=8.0):
        super().__init__()
        if not 1 <= r <= min(base.in_features, base.out_features):
            raise ValueError("秩超出本题范围")
        self.base = base.requires_grad_(False)
        self.scale = alpha / r
        self.A = nn.Parameter(base.weight.new_empty(r, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, r))
        nn.init.normal_(self.A, std=0.02)

    def forward(self, x):
        return self.base(x) + self.scale * ((x @ self.A.T) @ self.B.T)


def main():
    torch.manual_seed(29)
    x = torch.randn(2, 6, 32)
    attention = GQA()
    with torch.no_grad():
        y = attention(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
        torch.testing.assert_close(y[:, :3], attention(x[:, :3]))
        # 第一个位置只能看自己，两个 V 头各连续服务两个 Q 头。
        first = attention.v(x[:, :1]).reshape(2, 1, 2, 8)
        expected = attention.out(first.repeat_interleave(2, dim=2).reshape(2, 1, 32))
        torch.testing.assert_close(y[:, :1], expected)
    layer = LoRALinear(nn.Linear(32, 16))
    torch.testing.assert_close(layer(x), layer.base(x))
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 192
    layer(x).square().mean().backward()
    assert all(p.grad is None for p in layer.base.parameters())
    assert layer.A.grad.norm() == 0 and layer.B.grad.norm() > 0
    with torch.no_grad():
        layer.B.add_(layer.B.grad, alpha=-0.1)
        merged = layer.base.weight + layer.scale * (layer.B @ layer.A)
        torch.testing.assert_close(layer(x), nn.functional.linear(x, merged, layer.base.bias))
    print("通过 GQA 因果性与分组检查，LoRA 通过初始化、梯度、合并检查")


if __name__ == "__main__":
    main()
