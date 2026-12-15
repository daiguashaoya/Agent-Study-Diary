"""在完全相同的测试输入上，先评原模型，再挂载适配器。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def score(text, gold, tools):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("JSON 含重复键")
        return result

    try:
        call = json.loads(text, object_pairs_hook=unique_keys)
        canonical(call)
    except (ValueError, RecursionError):
        return False, "format"
    if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
            or not isinstance(call["name"], str) or not call["name"].strip()
            or not isinstance(call["arguments"], dict)):
        return True, "format"
    if call["name"] not in {t["function"]["name"] for t in tools}:
        return True, "hallucination"
    if call["name"] != gold["name"]:
        return True, "tool"
    if canonical(call["arguments"]) != canonical(gold["arguments"]):
        return True, "arguments"
    return True, "ok"


def fake(rows, offset):
    for i, row in enumerate(rows):
        wrong = {"name": row["gold"]["name"], "arguments": {}}
        unknown = {"name": "missing", "arguments": {}}
        yield ["{", canonical(unknown), canonical(wrong), canonical(row["gold"])][(i+offset) % 4]


def predict(rows, out, model_id):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()

    @torch.inference_mode()
    def generate(model, row):
        x = torch.tensor([row["prompt_ids"]], device=model.device)
        y = model.generate(x, do_sample=False, max_new_tokens=256,
                           pad_token_id=tokenizer.pad_token_id)
        return tokenizer.decode(y[0, x.shape[1]:], skip_special_tokens=True)

    before = [generate(base, row) for row in rows]
    tuned = PeftModel.from_pretrained(base, str(out / "adapter")).eval()
    return {"base": before, "sft": [generate(tuned, row) for row in rows]}


def summarize(rows, predictions):
    metrics, records = {}, []
    for model, texts in predictions.items():
        parsed = correct_name = exact = 0
        for row, text in zip(rows, texts, strict=True):
            ok, error = score(text, row["gold"], row["tools"])
            parsed += ok
            correct_name += error in ("arguments", "ok")
            exact += error == "ok"
            record = {k: row[k] for k in ("id", "query", "tools", "gold")}
            records.append(dict(record, prediction=text, error=error, model=model))
        n = len(rows)
        metrics[model] = {"json_parse": parsed/n, "tool_acc": correct_name/n,
                          "param_em": exact/n}
    return metrics, records


def export_review(out, errors):
    sample = random.Random(20).sample(errors, min(20, len(errors)))
    with (out / "review.csv").open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "model", "query", "gold", "prediction", "error",
                         "human_category", "note"])
        for row in sample:
            cells = [row["id"], row["model"], row["query"], canonical(row["gold"]),
                     row["prediction"], row["error"], "", ""]
            writer.writerow(["'" + s if s.lstrip().startswith(("=", "+", "-", "@"))
                             else s for s in cells])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("runs/week3" if args.real else "runs/week3-demo")
    if (out / "review.csv").exists():
        raise FileExistsError("请保留原有复核表，在新实验目录运行")
    meta, log = [json.loads((out / name).read_text(encoding="utf-8"))
                 for name in ("manifest.json", "training.json")]
    if args.real != meta["real"] or args.real != log["real"] or log["sha256"] != meta["sha256"]:
        raise ValueError("数据与实验记录不一致")
    seen = set()
    for split in ("train", "eval", "test"):
        data = (out / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["sha256"][split]:
            raise ValueError(f"{split} 文件已更改")
        rows = [json.loads(line) for line in data.splitlines()]
        ids = {r["id"] for r in rows}
        if len(ids) != len(rows) or seen & ids:
            raise ValueError("发现重复样本")
        seen.update(ids)
    if len(rows) != (200 if args.real else 20):
        raise ValueError("测试集数量错误")
    predictions = (predict(rows, out, meta["model"]) if args.real else
                   {"base": list(fake(rows, 0)), "sft": list(fake(rows, 1))})
    metrics, records = summarize(rows, predictions)
    errors = [r for r in records if r["error"] != "ok"]
    for name, values in (("predictions", records), ("badcases", errors)):
        (out / f"{name}.jsonl").write_text("".join(canonical(r) + "\n" for r in values),
                                           encoding="utf-8")
    export_review(out, errors)
    report = {"real": args.real, "test_sha256": meta["sha256"]["test"],
              "n": len(rows), "metrics": metrics}
    (out / "metrics.json").write_text(canonical(report), encoding="utf-8")
    print("实测" if args.real else "合成输出，仅校验评分", metrics, "错误条数", len(errors))


if __name__ == "__main__":
    main()
