"""从前 28 天的中等题中不放回抽取 3 题。"""
import argparse
import json
from pathlib import Path
import random
from time import monotonic


BANK = Path(__file__).resolve().parents[1] / "理论与实践讲解" / "questions.json"


def draw(seed=None):
    questions = json.loads(BANK.read_text(encoding="utf-8"))
    pool = [q for q in questions if q["day"] <= 28 and q["level"] == "Medium"]
    if len({q["id"] for q in pool}) != len(pool) or len(pool) < 3:
        raise ValueError("题号重复或中等题数量不足")
    return random.Random(seed).sample(pool, 3)


def exam(seed=None, timed=False):
    paper = draw(seed)
    print("限时 60 分钟，按力扣题号检索，先独立作答。")
    for i, question in enumerate(paper, 1):
        print(f"{i}. 第 {question['id']} 题 · {question['title']}")
    if not timed:
        return
    start = last = monotonic()
    for question in paper:
        input(f"交卷或跳过第 {question['id']} 题后按回车 ")
        now = monotonic()
        print(f"本题 {(now-last)/60:.1f} 分钟，剩余 {(3600-(now-start))/60:.1f} 分钟")
        last = now
    print("在时限内交卷" if last - start <= 3600 else "已超时，请记录卡点")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, help="17988 对应参考卷")
    parser.add_argument("--timed", action="store_true")
    args = parser.parse_args()
    exam(args.seed, args.timed)
