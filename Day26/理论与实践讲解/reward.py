"""为 Day20 的单次工具调用评分，只读 JSONL，不执行模型给出的动作。"""
import argparse
import json
from collections import Counter
from pathlib import Path


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"重复键 {key}")
        obj[key] = value
    return obj


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def score(prediction: str, gold: dict, tools: list) -> tuple[float, str]:
    allowed = {tool["function"]["name"] for tool in tools}
    if gold["name"] not in allowed or not isinstance(gold["arguments"], dict):
        raise ValueError("参考调用必须声明在工具表中，且 arguments 为对象")
    expected = canonical(gold["arguments"])
    try:
        call = json.loads(prediction, object_pairs_hook=unique_keys)
        if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
            return 0.0, "format"
        name, args = call["name"], call["arguments"]
        if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
            return 0.0, "format"
        actual = canonical(args)
    except (ValueError, TypeError, RecursionError):
        return 0.0, "format"
    if name not in allowed:
        return 0.1, "hallucination"
    if name != gold["name"]:
        return 0.2, "tool"
    if actual != expected:
        return 0.5, "arguments"
    return 1.0, "correct"


def evaluate(rows, model):
    counts = Counter()
    total = 0.0
    for row in rows:
        if model != "all" and row["model"] != model:
            continue
        reward, label = score(row["prediction"], row["gold"], row["tools"])
        counts[label] += 1
        total += reward
        print(row["id"], row["model"], row.get("error", "-"), "→", label, reward)
    n = sum(counts.values())
    return dict(counts), total / n if n else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--model", choices=["base", "sft", "all"], default="sft")
    args = parser.parse_args()
    if args.input:
        with args.input.open(encoding="utf-8-sig") as f:
            result = evaluate((json.loads(line) for line in f if line.strip()), args.model)
    else:
        gold = {"name": "weather", "arguments": {"city": "南京"}}
        tools = [{"type": "function", "function": {"name": n}} for n in ("weather", "time")]
        outputs = ["bad", '{"name":"ghost","arguments":{}}', '{"name":"time","arguments":{}}',
                   '{"name":"weather","arguments":{}}', canonical(gold)]
        rows = [dict(id=i, model="sft", tools=tools, gold=gold, prediction=out)
                for i, out in enumerate(outputs)]
        print("合成示例，包含一条正确输出")
        result = evaluate(rows, args.model)
    counts, mean = result
    print("计数", counts, "均值", "无匹配样本" if mean is None else f"{mean:.3f}")


if __name__ == "__main__":
    main()
