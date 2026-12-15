"""闭卷后对照。独立实现 GQA 与 RMSNorm，再与库函数交叉验证。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        z = x.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
                * self.weight).to(x.dtype)


class ExamGQA(nn.Module):
    def __init__(self, dim=32, hq=4, hkv=2):
        super().__init__()
        if min(dim, hq, hkv) <= 0 or dim % hq or hq % hkv:
            raise ValueError("检查维度与头数的整除关系")
        self.hq, self.hkv, self.d = hq, hkv, dim // hq
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, hkv * self.d, bias=False)
        self.v = nn.Linear(dim, hkv * self.d, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def project(self, x):
        b, t, _ = x.shape
        q = self.q(x).reshape(b, t, self.hq, self.d).transpose(1, 2)
        k = self.k(x).reshape(b, t, self.hkv, self.d).transpose(1, 2)
        v = self.v(x).reshape(b, t, self.hkv, self.d).transpose(1, 2)
        copies = self.hq // self.hkv
        return q, k.repeat_interleave(copies, 1), v.repeat_interleave(copies, 1)

    def forward(self, x, mask):
        b, t, c = x.shape
        if mask.shape != (b, t):
            raise ValueError("只接收 [B,T] 的有效位掩码")
        valid = mask.to(device=x.device, dtype=torch.bool)
        q, k, v = self.project(x)
        causal = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        allow = causal & valid[:, None, :, None] & valid[:, None, None, :]
        scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.d)
        scores.masked_fill_(~allow, -torch.inf)
        safe = torch.where(allow.any(-1, keepdim=True), scores, 0.0)
        weights = safe.softmax(-1).masked_fill(~allow, 0)
        ctx = weights.to(v.dtype) @ v
        return self.o(ctx.transpose(1, 2).reshape(b, t, c))


def check_boundaries():
    torch.manual_seed(14)
    norm, model = RMSNorm(32), ExamGQA()
    x = torch.randn(3, 5, 32, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]]).bool()
    y = model(norm(x), mask)
    assert y.shape == x.shape and torch.isfinite(y).all() and (y[~mask] == 0).all()
    # 分别抽取每条样本的真实位置，绕开自写掩码，交给官方实现。
    with torch.no_grad():
        for i in (0, 1):
            real = x[i, mask[i]].unsqueeze(0)
            z = F.rms_norm(real, (32,), norm.weight, norm.eps)
            q, k, v = model.project(z)
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            ref = model.o(ref.transpose(1, 2).reshape_as(real))
            torch.testing.assert_close(y[i, mask[i]], ref[0], atol=1e-5, rtol=1e-5)
    y.square().sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad[~mask] == 0).all()
    for hkv in (1, 2, 4):
        single = ExamGQA(hkv=hkv)(x[:1, :1], mask[:1, :1])
        assert single.shape == (1, 1, 32) and torch.isfinite(single).all()
    for invalid in (lambda: ExamGQA(hkv=3), lambda: model(x, mask[:, None, :])):
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError("错误输入未被拒绝")
    print("通过：归一化、因果性、混合填充、全空行、单 token、梯度和非法参数。")


@torch.no_grad()
def check_half():
    large = torch.full((1, 2, 32), 1000.0, dtype=torch.float16)
    assert torch.isinf(large.square()).all()
    assert torch.isfinite(RMSNorm(32).half()(large)).all()
    model = ExamGQA().half()
    for layer in (model.q, model.k, model.v, model.o):
        nn.init.eye_(layer.weight)
    q, k, _ = model.project(large)
    raw = q @ k.transpose(-2, -1)
    assert torch.isinf(raw).all()
    y = model(large, torch.ones(1, 2, dtype=torch.bool))
    torch.testing.assert_close(y, large)
    print("通过：半精度直接点积溢出，提前升至 float32 后结果正确。")


if __name__ == "__main__":
    check_boundaries()
    check_half()
