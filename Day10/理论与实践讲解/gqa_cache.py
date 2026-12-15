"""分组查询注意力。每层缓存均为尚未扩头的 (K, V)。"""
import math

import torch
from torch import nn


class GQA(nn.Module):
    def __init__(self, dim=64, num_q_heads=8, num_kv_heads=2, rope=None):
        super().__init__()
        if min(dim, num_q_heads, num_kv_heads) <= 0 or dim % num_q_heads or num_q_heads % num_kv_heads:
            raise ValueError("要求 dim 能整除为多个 Q 头，Q 头数为 KV 头数的正整数倍")
        self.hq, self.hk = num_q_heads, num_kv_heads
        self.d = dim // num_q_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, self.hk * self.d, bias=False)
        self.v = nn.Linear(dim, self.hk * self.d, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.rope = rope

    def forward(self, x, past_key_value=None, attention_mask=None):
        b, t, c = x.shape
        if t == 0:
            raise ValueError("本轮至少需要一个 token")
        q = self.q(x).reshape(b, t, self.hq, self.d).transpose(1, 2)
        k = self.k(x).reshape(b, t, self.hk, self.d).transpose(1, 2)
        v = self.v(x).reshape(b, t, self.hk, self.d).transpose(1, 2)
        past = 0
        if past_key_value is not None:
            old_k, old_v = past_key_value
            if (old_k.ndim != 4 or old_k.shape != old_v.shape
                    or old_k.shape[:2] != (b, self.hk) or old_k.size(-1) != self.d):
                raise ValueError("K、V 缓存应同为 [B,Hkv,P,D]")
            past = old_k.size(-2)
        if self.rope is not None:
            q, k = self.rope(q, past), self.rope(k, past)
        if past_key_value is not None:
            k, v = torch.cat((old_k, k), dim=-2), torch.cat((old_v, v), dim=-2)

        length = past + t
        if attention_mask is None:
            attention_mask = torch.ones(b, length, dtype=torch.bool, device=x.device)
        if attention_mask.shape != (b, length):
            raise ValueError("掩码需要同时覆盖历史与新增位置 [B,P+T]")
        valid = attention_mask.to(device=x.device, dtype=torch.bool)
        rows = torch.arange(past, length, device=x.device)
        cols = torch.arange(length, device=x.device)
        allow = (cols[None, :] <= rows[:, None]) & valid[:, None, :]
        allow = (allow & valid[:, past:, None])[:, None, None, :, :]

        # 每组 G 个查询头共享一份 KV。保留组轴，不复制缓存。
        q = q.reshape(b, self.hk, self.hq // self.hk, t, self.d)
        scores = (q.float() @ k.float().unsqueeze(2).transpose(-2, -1)) / math.sqrt(self.d)
        scores = scores.masked_fill(~allow, -torch.inf)
        safe = torch.where(allow.any(-1, keepdim=True), scores, 0.0)
        weights = safe.softmax(-1).masked_fill(~allow, 0.0)
        context = weights.to(v.dtype) @ v.unsqueeze(2)
        merged = context.reshape(b, self.hq, t, self.d).transpose(1, 2).reshape(b, t, c)
        return self.out(merged), (k, v)


@torch.no_grad()
def main():
    torch.manual_seed(10)
    model = GQA().eval()
    x = torch.randn(2, 10, 64)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[1, :2] = False
    full, _ = model(x, attention_mask=mask)
    cache, parts = None, []
    for start, end in [(0, 4), (4, 5), (5, 8), (8, 10)]:
        y, cache = model(x[:, start:end], cache, mask[:, :end])
        assert cache[0].shape == cache[1].shape == (2, 2, end, 8)
        print("新增长度", end - start, "缓存 K", list(cache[0].shape))
        parts.append(y)
    incremental = torch.cat(parts, dim=1)
    torch.testing.assert_close(incremental, full, rtol=1e-5, atol=1e-6)
    print("最大绝对误差", (incremental - full).abs().max().item())


if __name__ == "__main__":
    main()
