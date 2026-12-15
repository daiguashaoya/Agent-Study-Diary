"""先用手算分布验证候选集，再在 Day12 的微型模型上采样。"""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Day12" / "理论与实践讲解"))
from mini_lm import PROMPT, decode, encode, fit


def probabilities(logits, temperature=1.0, top_k=0, top_p=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("采样温度应为有限正数")
    if not isinstance(top_k, int) or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("top_k 应为非负整数，top_p 应在 (0,1] 内")
    if logits.ndim != 2 or logits.size(-1) == 0 or not torch.isfinite(logits).all():
        raise ValueError("需要有限且词表非空的 [B,V] logits")
    scores = logits.float()
    scores = (scores - scores.amax(dim=-1, keepdim=True)) / temperature
    if top_k:
        k = min(top_k, scores.size(-1))
        values, indices = scores.topk(k, dim=-1)
        scores = torch.full_like(scores, -torch.inf).scatter(-1, indices, values)
    if top_p < 1:
        ordered, indices = scores.sort(dim=-1, descending=True)
        cumulative = ordered.softmax(-1).cumsum(-1)
        remove = torch.zeros_like(ordered, dtype=torch.bool)
        # 只在前一个位置已经达到阈值时删除当前位置。
        remove[:, 1:] = cumulative[:, :-1] >= top_p
        ordered = ordered.masked_fill(remove, -torch.inf)
        scores = torch.empty_like(scores).scatter(-1, indices, ordered)
    return scores.softmax(-1)


@torch.no_grad()
def generate(model, ids, budget=24, temperature=1.0, top_k=0, top_p=1.0):
    if ids.ndim != 2 or ids.size(0) != 1 or ids.size(1) == 0 or budget < 0:
        raise ValueError("本例只生成一条非空序列，预算不能为负")
    model.eval()
    for _ in range(budget):
        logits = model(ids)[:, -1, :]
        if temperature == 0:
            token = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = probabilities(logits, temperature, top_k, top_p)
            token = torch.multinomial(probs, num_samples=1)
        if token.item() == 0:
            break
        ids = torch.cat((ids, token), dim=1)
    return ids


def main():
    torch.set_num_threads(1)
    logits = torch.tensor([[0.1, 0.6, 0.3], [0.85, 0.1, 0.05]]).log()
    p = probabilities(logits, top_p=0.8)
    torch.testing.assert_close(p, torch.tensor([[0., 2/3, 1/3], [1., 0., 0.]]))
    torch.testing.assert_close(probabilities(logits, top_k=99), logits.exp())
    assert (probabilities(logits, top_k=1) > 0).sum().item() == 2
    print("Top-P 手算检查", p)
    model = fit(steps=12, verbose=False)
    ids = encode(PROMPT)
    for temp, k, p_cut in [(0, 0, 1.), (0.7, 5, 0.9), (1.8, 0, 1.)]:
        torch.manual_seed(13)
        result = generate(model, ids, temperature=temp, top_k=k, top_p=p_cut)
        print(f"T={temp}, K={k}, P={p_cut}  {decode(result)}")


if __name__ == "__main__":
    main()
