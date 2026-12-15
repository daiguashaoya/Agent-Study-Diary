"""在 CPU 上检验低秩增量、初始梯度与冻结参数。"""
import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        if not 1 <= r <= min(base.in_features, base.out_features):
            raise ValueError("本练习要求 1 <= r <= min(in_features, out_features)")
        self.base = base.requires_grad_(False)
        self.scale = alpha / r
        self.A = nn.Parameter(base.weight.new_empty(r, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, r))
        nn.init.normal_(self.A, std=0.02)

    def forward(self, x):
        return self.base(x) + self.scale * ((x @ self.A.T) @ self.B.T)


def main():
    torch.manual_seed(17)
    layer = LoRALinear(nn.Linear(64, 32))
    x = torch.randn(2, 5, 64)
    target = torch.randn(2, 5, 32)
    original = layer.base.weight.detach().clone()
    torch.testing.assert_close(layer(x), layer.base(x))
    trainable = [p for p in layer.parameters() if p.requires_grad]
    n = sum(p.numel() for p in trainable)
    total = sum(p.numel() for p in layer.parameters())
    assert n == 4 * (64 + 32)
    print(f"可训练 {n}/{total} = {n/total:.2%}")
    optimizer = torch.optim.AdamW(trainable, lr=0.01, weight_decay=0)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(layer(x), target)
        loss.backward()
        ga, gb = layer.A.grad.norm().item(), layer.B.grad.norm().item()
        print(f"step={step} loss={loss.item():.6f} A.grad={ga:.6f} B.grad={gb:.6f}")
        assert (ga == 0 if step == 0 else ga > 0) and gb > 0
        assert all(p.grad is None for p in layer.base.parameters())
        optimizer.step()
    assert torch.equal(original, layer.base.weight)
    merged = original + layer.scale * (layer.B @ layer.A)
    torch.testing.assert_close(layer(x), nn.functional.linear(x, merged, layer.base.bias))
    print("初始化、梯度、冻结和合并等价性检查通过")


if __name__ == "__main__":
    main()
