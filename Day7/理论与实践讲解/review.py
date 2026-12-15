"""第一周闭卷复盘。通过后再看 README.md 中的整理步骤。"""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Day2" / "理论与实践讲解"))
from agent import replay, run


def collate_fn(rows):
    seqs, labels = zip(*rows)
    ids = pad_sequence(seqs, batch_first=True, padding_value=0)
    return ids, ids.ne(0), torch.tensor(labels)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(5, 4, padding_idx=0)
        self.fc = nn.Linear(4, 2)

    def forward(self, ids, mask):
        counts = mask.sum(1, keepdim=True).clamp_min(1)
        pooled = (self.emb(ids) * mask.unsqueeze(-1)).sum(1) / counts
        return self.fc(pooled)


def train_step(model, optimizer, batch):
    ids, mask, labels = batch
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(ids, mask)
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()
    return loss.item()


def review():
    reply = run(replay, "算 17 + 25 并查 JSONL")
    assert "42" in reply and "每行" in reply
    torch.manual_seed(7)
    batch = collate_fn([(torch.tensor([1, 2]), 0), (torch.tensor([4]), 1)])
    ids, mask, _ = batch
    assert ids.tolist() == [[1, 2], [4, 0]] and mask.sum().item() == 3
    model = TinyClassifier()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    before = model.fc.weight.detach().clone()
    start = train_step(model, optimizer, batch)
    assert not torch.equal(before, model.fc.weight)
    for _ in range(19):
        end = train_step(model, optimizer, batch)
    assert end < start
    with torch.no_grad():
        solo = model(ids[1:, :1], mask[1:, :1])
        torch.testing.assert_close(solo, model(ids, mask)[1:])
    print(f"工具、合批、训练和补齐不变性通过。损失 {start:.4f} → {end:.4f}")


if __name__ == "__main__":
    review()
