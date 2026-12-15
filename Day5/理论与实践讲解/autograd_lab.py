import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, width=8, hidden=16, classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, classes),
        )

    def forward(self, x):
        return self.net(x)


def inspect_grads(model, stage):
    print(stage)
    for name, param in model.named_parameters():
        norm = None if param.grad is None else round(param.grad.norm().item(), 6)
        print(name, tuple(param.shape), "叶子", param.is_leaf, "梯度范数", norm)


def experiment():
    torch.manual_seed(7)
    model = MLP()
    x = torch.randn(6, 8)
    y = torch.tensor([0, 1, 2, 0, 1, 2])
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    inspect_grads(model, "反向前")
    logits = model(x)
    logits.retain_grad()
    loss_fn(logits, y).backward()
    inspect_grads(model, "训练模式反向后")
    print("中间张量", logits.is_leaf, logits.grad[0])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    model.eval()  # 固定 Dropout，仍然可以求导
    model.zero_grad(set_to_none=True)
    loss_fn(model(x), y).backward()
    first = {name: p.grad.clone() for name, p in model.named_parameters()}
    loss_fn(model(x), y).backward()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, 2 * first[name])
    inspect_grads(model, "两次相同前向与反向，未清零")
    model.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters())

    tracked = model(x)
    frozen = tracked.detach()
    with torch.no_grad():
        prediction = model(x)
    assert tracked.requires_grad and not frozen.requires_grad and not prediction.requires_grad
    torch.testing.assert_close(frozen, prediction)
    print("跟踪 / detach / no_grad", tracked.requires_grad, frozen.requires_grad, prediction.requires_grad)


if __name__ == "__main__":
    experiment()
