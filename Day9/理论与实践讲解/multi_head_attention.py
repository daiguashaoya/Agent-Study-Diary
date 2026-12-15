"""用布尔掩码实现因果自注意力。True 表示可见。"""
import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, dim=64, heads=4):
        super().__init__()
        if heads <= 0 or dim <= 0 or dim % heads:
            raise ValueError("模型宽度必须是头数的正整数倍")
        self.heads, self.d = heads, dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, attention_mask=None, trace=False):
        b, t, c = x.shape
        if attention_mask is None:
            attention_mask = torch.ones(b, t, dtype=torch.bool, device=x.device)
        if attention_mask.shape != (b, t):
            raise ValueError("attention_mask 需要 [B,T]")
        valid = attention_mask.to(device=x.device, dtype=torch.bool)

        def split(layer):
            return layer(x).reshape(b, t, self.heads, self.d).transpose(1, 2)

        q, k, v = split(self.q), split(self.k), split(self.v)
        scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.d)
        causal = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        allow = causal & valid[:, None, None, :] & valid[:, None, :, None]
        scores = scores.masked_fill(~allow, -torch.inf)
        # 全行被遮住时先把分数换成 0，softmax 后再将权重清零。
        safe = torch.where(allow.any(-1, keepdim=True), scores, 0.0)
        weights = safe.softmax(-1).masked_fill(~allow, 0.0)
        context = weights.to(v.dtype) @ v
        merged = context.transpose(1, 2).reshape(b, t, c)
        y = self.out(merged)
        if trace:
            for name, tensor in (("input", x), ("Q", q), ("K", k), ("V", v),
                                 ("scores", scores), ("allow", allow), ("weights", weights),
                                 ("context", context), ("merged", merged), ("output", y)):
                print(f"{name:>8}  {list(tensor.shape)}")
        return y, weights


@torch.no_grad()
def main():
    torch.manual_seed(9)
    model = MultiHeadAttention().eval()
    x = torch.randn(2, 10, 64)
    mask = torch.tensor([[1] * 10, [0, 0] + [1] * 7 + [0]], dtype=torch.bool)
    y, weights = model(x, mask, trace=True)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert (weights.triu(1) == 0).all() and (y[~mask] == 0).all()
    assert (weights[1, :, :, ~mask[1]] == 0).all()
    torch.testing.assert_close(weights.sum(-1), mask[:, None, :].expand(-1, 4, -1).float())
    changed = x.clone()
    changed[:, 6:] += 100
    torch.testing.assert_close(model(changed, mask)[0][:, :6], y[:, :6])
    print("通过：形状、因果性、填充隔离和逐行归一化。")


if __name__ == "__main__":
    main()
