"""变长序列二分类。默认使用 CPU，--cuda 可开启 GPU 混合精度。"""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


class ToyData(Dataset):
    def __init__(self, size=128):
        self.rows = []
        for i in range(size):
            label = i % 2
            length = int(torch.randint(2, 9, ()).item())
            tokens = torch.randint(1, 5, (length,)) + 4 * label
            self.rows.append((tokens, label))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate_fn(rows):
    tokens, labels = zip(*rows)
    ids = pad_sequence(tokens, batch_first=True, padding_value=0)
    return ids, ids.ne(0), torch.tensor(labels, dtype=torch.long)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(9, 12, padding_idx=0)
        self.head = nn.Linear(12, 2)

    def forward(self, ids, attention_mask):
        weights = attention_mask.unsqueeze(-1)
        features = self.embedding(ids) * weights
        pooled = features.sum(1) / weights.sum(1).clamp_min(1)
        return self.head(pooled)


def train(output, use_cuda=False):
    torch.manual_seed(42)
    device = torch.device("cuda" if use_cuda else "cpu")
    data = ToyData()
    loader = DataLoader(data, batch_size=16, shuffle=True, collate_fn=collate_fn)
    model = Classifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6, eta_min=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    objective = nn.CrossEntropyLoss()
    losses = []
    for epoch in range(6):
        model.train()
        total = 0.0
        for batch in loader:
            ids, mask, y = (v.to(device) for v in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_cuda):
                logits = model(ids, mask)
                loss = objective(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(y)
        losses.append(total / len(data))
        print(f"epoch={epoch+1} lr={schedule.get_last_lr()[0]:.5f} loss={losses[-1]:.6f}")
        schedule.step()
    assert losses[-1] < losses[0]

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)
    restored = Classifier().to(device)
    restored.load_state_dict(torch.load(output, map_location=device, weights_only=True))
    model.eval()
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(ids, mask), model(ids, mask))
    print("同一批输入的输出一致，已保存到", output)
    return losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/day6/weights.pt"))
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    train(args.output, args.cuda)
