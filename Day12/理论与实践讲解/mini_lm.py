"""在 CPU 上记住一句话，验证 next-token 训练与生成是否对齐。"""
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Day11" / "理论与实践讲解"))
from transformer_block import RMSNorm, TransformerBlock

TEXT = "春风吹过小桥，河水映着月光。"
PROMPT = "春风"
VOCAB = ["<eos>"] + sorted(set(TEXT))
TO_ID = {char: i for i, char in enumerate(VOCAB)}


def encode(text):
    return torch.tensor([[TO_ID[char] for char in text]], dtype=torch.long)


def decode(ids):
    return "".join(VOCAB[i] for i in ids[0].tolist() if i != 0)


class MiniLM(nn.Module):
    def __init__(self, vocab_size, dim=32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([TransformerBlock(dim, 4, 2, 64) for _ in range(2)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, ids, attention_mask=None):
        x = self.embed(ids)
        for block in self.layers:
            x, _ = block(x, attention_mask=attention_mask)
        return self.head(self.norm(x))


def next_loss(logits, labels):
    if logits.shape[:2] != labels.shape or labels.size(1) < 2:
        raise ValueError("需要对齐的 [B,T,V] 和 [B,T]，且 T 至少为 2")
    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    if not (shift_labels != -100).any():
        raise ValueError("没有参与监督的位置")
    return nn.CrossEntropyLoss(ignore_index=-100)(shift_logits, shift_labels)


def fit(steps=80, verbose=True):
    torch.manual_seed(12)
    ids = torch.cat((encode(TEXT), torch.tensor([[0]])), dim=1)
    labels = ids.clone()
    labels[:, :len(PROMPT)] = -100
    model = MiniLM(len(VOCAB)).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = next_loss(model(ids), labels)
        loss.backward()
        optimizer.step()
        if verbose and (step == 1 or step % 20 == 0):
            print(f"step={step:02d}  loss={loss.item():.5f}")
    return model.eval()


@torch.no_grad()
def greedy(model, ids, budget=24):
    for _ in range(budget):
        token = model(ids)[:, -1].argmax(dim=-1, keepdim=True)
        if token.item() == 0:
            break
        ids = torch.cat((ids, token), dim=1)
    return ids


def main():
    torch.set_num_threads(1)
    probe = torch.zeros(1, 4, 3, requires_grad=True)
    next_loss(probe, torch.tensor([[-100, -100, 1, 0]])).backward()
    assert probe.grad[0, [0, 3]].abs().sum() == 0 and probe.grad[0, 1:3].abs().sum() > 0
    model = fit()
    result = decode(greedy(model, encode(PROMPT)))
    print("提示", PROMPT, "完整生成", result)
    assert result == TEXT, "未能复现训练句，请检查标签错位、学习率和训练步数"


if __name__ == "__main__":
    main()
