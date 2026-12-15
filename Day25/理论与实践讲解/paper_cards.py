"""复核两篇论文表 2 的差值，并用小例子检查双向裁判聚合。"""
from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True)
class Card:
    title: str
    problem: str
    limitation: str
    method: str
    metric: str
    baseline: float
    variant: float
    lower_is_better: bool
    source: str

    def improvement(self) -> float:
        delta = self.variant - self.baseline
        return -delta if self.lower_is_better else delta

    def render(self) -> str:
        return "\n".join([
            f"## [{self.title}]({self.source})",
            f"- 痛点 · {self.problem}",
            f"- 旧方法的局限 · {self.limitation}",
            f"- 机制 · {self.method}",
            f"- 表 2 · {self.metric} 从 {self.baseline:.2f}% 变为 {self.variant:.2f}%，"
            f"按指标方向改善 {self.improvement():+.2f} 个百分点。",
        ])


def aggregate(forward, reverse, tolerance=0.0):
    """输入分别为两个顺序下的 [前者胜, 后者胜, 平局] 概率。"""
    for probs in (forward, reverse):
        if len(probs) != 3 or not all(0 <= p <= 1 for p in probs) or not isclose(sum(probs), 1):
            raise ValueError("需要三个非负且和为 1 的概率")
    totals = {"A": forward[0] + reverse[1], "B": forward[1] + reverse[0],
              "tie": forward[2] + reverse[2]}
    first, second, _ = sorted(totals, key=totals.get, reverse=True)
    return "tie" if totals[first] - totals[second] <= tolerance else first


def main():
    cards = [
        Card("TrustJudge", "换序与粗粒度评分可能产生冲突",
             "硬标签丢掉了相近候选间的置信度", "交换输入顺序，映射回同一候选后累加概率",
             "Llama-3.1-8B 的 NTR₄，基线对比 +Likelihood", 20.26, 3.79, True,
             "https://arxiv.org/html/2509.21117v1#S4.T2"),
        Card("Harness Policy Distillation", "同一动作在不同运行状态下可能失效",
             "只拟合动作，缺少运行约束的显式监督", "联合学习原生动作、带文档动作与文档重建",
             "Qwen3-8B/Pi 的 TS，HPD-T 对比完整方法", 20.58, 22.98, False,
             "https://arxiv.org/html/2610.20261v1#S4.T2"),
    ]
    assert isclose(cards[0].improvement(), 16.47)
    assert isclose(cards[1].improvement(), 2.40)
    for card in cards:
        print(card.render(), end="\n\n")
    ab, ba = (0.55, 0.35, 0.10), (0.25, 0.60, 0.15)
    assert aggregate(ab, ba) == "A" and aggregate(ba, ab) == "B"
    assert aggregate(ab, ab) == "tie"
    print("双向聚合的教学示例，胜者为", aggregate(ab, ba))


if __name__ == "__main__":
    main()
