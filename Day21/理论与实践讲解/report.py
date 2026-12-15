"""核对实验产物并汇总 Markdown，人工复核内容以 review.csv 为准。"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def load(out, real):
    meta, train, scores = [json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
                           for name in ("manifest", "training", "metrics")]
    if any(item["real"] != real for item in (meta, train, scores)):
        raise ValueError("演示和真实模式不能混用")
    if (train["sha256"] != meta["sha256"] or meta["sha256"]["test"] != scores["test_sha256"]
            or scores["n"] != meta["counts"]["test"] or train["model"] != meta["model"]):
        raise ValueError("模型或数据版本不一致")
    errors = [json.loads(s) for s in (out / "badcases.jsonl").read_text(
        encoding="utf-8").splitlines()]
    with (out / "review.csv").open(encoding="utf-8-sig", newline="") as f:
        review = list(csv.DictReader(f))
    keys = {(r["model"], r["id"]) for r in errors}
    subset = {(r["model"], r["id"]) for r in review}
    if len(subset) != len(review) or not subset <= keys:
        raise ValueError("人工表重复或找不到相应的错误记录")
    return meta, train, scores, errors, review


def table_cell(value):
    return " ".join(str(value).splitlines()).replace("|", r"\|")


def build(meta, train, scores, errors, review):
    real = meta["real"]
    lines = ["# 单次工具调用的 LoRA SFT 对比实验", "",
             "本报告使用真实推理记录。" if real else
             "**演示报告。数据和预测均为合成样例，未训练模型，分数不能作为实验成绩。**",
             "", "## 任务和数据", "",
             f"数据源 `{meta['source']}`，版本 `{meta['revision']}`，切分种子 {meta['seed']}。",
             f"训练、验证、测试数量分别为 {meta['counts']['train']}、"
             f"{meta['counts']['eval']}、{meta['counts']['test']}。",
             f"长度分布为 `{meta['lengths']}`，测试文件哈希为 `{scores['test_sha256']}`。",
             "仅保留单调用，按规范化问题去重。训练监督 assistant 的 JSON 和 EOS，"
             "提示及补齐标签为 -100。测试只用提示前缀。", ""]
    if real:
        lines.extend(["## 训练记录", "", f"模型 `{train['model']}`，"
                      f"设备 {train['gpu']}，PyTorch {train['torch']}。",
                      f"参数 `{train['params']}`。实际更新 {train['steps']} 步，"
                      f"训练阶段峰值 {train['peak_gib']:.2f} GiB。",
                      f"全程训练损失 {train['train_loss']:.4f}，末次验证损失 "
                      f"{train['eval_loss']:.4f}。详细曲线见 tb 目录。", ""])
    lines.extend(["## 配对评测", "", "三个指标均以本模型的全部测试题为分母。"
                  "参数完全匹配要求工具名也正确。",
                  "", "| 指标 | Base | SFT | 差值（百分点） |", "|---|---:|---:|---:|"])
    metrics = scores["metrics"]
    for key in ("json_parse", "tool_acc", "param_em"):
        base, sft = (metrics[m][key] for m in ("base", "sft"))
        lines.append(f"| {key} | {base:.2%} | {sft:.2%} | {(sft-base)*100:+.2f} |")
    counts = Counter((r["model"], r["error"]) for r in errors)
    lines.extend(["", "## 错误分布", "", "| 类型 | Base | SFT |", "|---|---:|---:|"])
    for error in ("format", "hallucination", "tool", "arguments"):
        a, b = (counts[m, error] for m in ("base", "sft"))
        lines.append(f"| {error} | {a} | {b} |")
    done = [r for r in review if r["human_category"].strip() and r["note"].strip()]
    lines.extend(["", f"## 人工复核已完成 {len(done)}/{len(review)} 条", ""])
    if done:
        lines.extend(["| 模型 | 样本 ID 前缀 | 人工归因 | 证据 |", "|---|---|---|---|"])
        for row in done:
            cells = [row["model"], row["id"][:12], row["human_category"], row["note"]]
            lines.append("| " + " | ".join(map(table_cell, cells)) + " |")
    elif review:
        lines.append("复核尚未完成。填写 review.csv 后重新生成报告。")
    else:
        lines.append("复核样本为空。请结合 badcases.jsonl 确认原因。")
    lines.extend(["", "## 局限与复现", "",
                  "精确匹配未覆盖语义等价参数或真实工具执行，单调用得分不能外推为多轮成功率。",
                  "按顺序运行 prepare_data.py、train_lora.py、evaluate.py、report.py。"
                  "四步使用同一输出目录，" + ("均传 --real。" if real else "均省略 --real。"),
                  "下一轮可固定数据与解码方式，只改变 LoRA 目标层，在验证集比较参数错误率。"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("runs/week3" if args.real else "runs/week3-demo")
    report = build(*load(out, args.real))
    path = out / "report.md"
    path.write_text(report, encoding="utf-8")
    print("报告已写入", path)


if __name__ == "__main__":
    main()
