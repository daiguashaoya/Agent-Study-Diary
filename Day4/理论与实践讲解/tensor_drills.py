import torch


def check(number, x, shape):
    assert tuple(x.shape) == shape, (number, x.shape, shape)
    print(f"{number:02} · {tuple(x.shape)} · {x.dtype} · 连续={x.is_contiguous()}")


def drills():
    B, T, H, D = 2, 3, 2, 4
    x = torch.arange(B * T * H * D, dtype=torch.float32).reshape(B, T, H * D)
    check(1, x, (2, 3, 8))

    split = x.view(B, T, H, D)
    check(2, split, (2, 3, 2, 4))
    heads = split.transpose(1, 2)
    check(3, heads, (2, 2, 3, 4))
    merged = heads.transpose(1, 2).contiguous().view(B, T, H * D)
    check(4, merged, (2, 3, 8))
    assert torch.equal(x, merged)

    mask = torch.tensor([[True, True, False], [True, True, True]], device=x.device)
    keys = mask.unsqueeze(1).unsqueeze(2)
    check(5, keys, (2, 1, 1, 3))
    recovered = keys.squeeze(2).squeeze(1)
    check(6, recovered, (2, 3))
    assert torch.equal(mask, recovered)

    shifted = x + torch.arange(8, device=x.device)
    check(7, shifted, (2, 3, 8))
    assert shifted[1, 2, 7].item() == 54
    doubled = torch.cat([x, x], dim=1)
    check(8, doubled, (2, 6, 8))
    pair = torch.stack([x, x], dim=1)
    check(9, pair, (2, 2, 3, 8))

    time_first = x.permute(1, 0, 2)
    check(10, time_first, (3, 2, 8))
    flat = time_first.reshape(-1, 8)
    check(11, flat, (6, 8))
    assert torch.equal(flat[1], x[1, 0])

    last = mask.long().sum(1) - 1
    index = last[:, None, None].expand(-1, 1, x.size(-1))
    selected = x.gather(1, index).squeeze(1)
    check(12, selected, (2, 8))
    assert selected[:, 0].tolist() == [8, 40]

    scores = heads @ heads.transpose(-1, -2) / D**0.5
    check(13, scores, (2, 2, 3, 3))
    causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
    allowed = causal & keys
    masked = scores.masked_fill(~allowed, float("-inf"))
    check(14, masked, (2, 2, 3, 3))
    probs = masked.softmax(-1)
    values = (probs @ heads).masked_fill(~mask[:, None, :, None], 0)
    check(15, values, (2, 2, 3, 4))
    assert torch.isfinite(values).all() and (values[0, :, 2] == 0).all()
    assert (probs.masked_select(~allowed) == 0).all()


if __name__ == "__main__":
    drills()
