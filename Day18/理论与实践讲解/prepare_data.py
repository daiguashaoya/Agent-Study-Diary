"""整理单调用监督数据。--real 读取获准访问的 xLAM 数据与 Qwen 分词器。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

MODEL = "Qwen/Qwen2.5-3B-Instruct"
SOURCE = "Salesforce/xlam-function-calling-60k"
REVISION = "26d14ebfe18b1f7b524bd39b404b50af5dc97866"
TYPES = {"int": "integer", "float": "number", "str": "string", "bool": "boolean",
         "list": "array", "dict": "object"}
SYSTEM = "Return exactly one JSON object with name and arguments. Available tools:\n"


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def parse(value):
    return json.loads(value) if isinstance(value, str) else value


def demo_rows():
    tool = {"name": "add", "description": "Add integers", "parameters": {
        key: {"type": "int", "required": True} for key in ("a", "b")}}
    for i in range(60):
        yield {"query": f"请把 {i} 加 2", "tools": dumps([tool]),
               "answers": dumps([{"name": "add", "arguments": {"a": i, "b": 2}}])}


def convert(tool):
    name, params = tool["name"], tool["parameters"]
    if not isinstance(name, str) or not name.strip() or not isinstance(params, dict):
        raise ValueError("工具定义无效")
    props, required = {}, []
    for key, spec in params.items():
        kind = spec["type"].lower()
        kind = TYPES.get(kind, kind)
        if kind not in {"integer", "number", "string", "boolean", "array", "object"}:
            raise ValueError("暂不处理复合类型")
        props[key] = {"type": kind, "description": str(spec.get("description", ""))}
        if spec.get("required", False):
            required.append(key)
    schema = {"type": "object", "properties": props, "required": required,
              "additionalProperties": False}
    return {"type": "function", "function": {"name": name,
            "description": str(tool.get("description", "")), "parameters": schema}}


def clean(row):
    query = row["query"].strip()
    answers, raw_tools = parse(row["answers"]), parse(row["tools"])
    if not query or not isinstance(answers, list) or len(answers) != 1:
        raise ValueError("仅保留非空单调用问题")
    tools = [convert(t) for t in raw_tools]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    gold = answers[0]
    if len(schemas) != len(tools) or set(gold) != {"name", "arguments"}:
        raise ValueError("工具重名或答案字段错误")
    schema, args = schemas[gold["name"]], gold["arguments"]
    if not isinstance(args, dict) or not set(schema["required"]) <= args.keys():
        raise ValueError("缺少必要参数")
    types = {"integer": (int,), "number": (float, int), "string": (str,),
             "boolean": (bool,), "array": (list,), "object": (dict,)}
    for key, value in args.items():
        if type(value) not in types[schema["properties"][key]["type"]]:
            raise ValueError("参数类型不符")
    identity = " ".join(query.casefold().split())
    return {"id": hashlib.sha256(identity.encode()).hexdigest(), "query": query,
            "tools": tools, "gold": gold}


def encode(messages, tokenizer=None):
    """按对话前缀找边界，保留 assistant 正文与 EOS，拒绝不稳定的模板。"""
    def render(turns, start_reply):
        if tokenizer is not None:
            return tokenizer.apply_chat_template(turns, tokenize=True,
                                                 add_generation_prompt=start_reply)
        text = "".join(f"<{m['role']}>{m['content']}~" for m in turns)
        return list(map(ord, text + ("<assistant>" if start_reply else "")))

    ids = render(messages, False)
    labels = [-100] * len(ids)
    eos = tokenizer.eos_token_id if tokenizer is not None else ord("~")
    prompt = None
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt, full = render(messages[:i], True), render(messages[:i+1], False)
        if full[:len(prompt)] != prompt or ids[:len(full)] != full:
            raise RuntimeError("模板前缀不稳定，需重新定位边界")
        end = full.index(eos, len(prompt)) + 1
        labels[len(prompt):end] = ids[len(prompt):end]
    if prompt is None or not any(x != -100 for x in labels):
        raise ValueError("无训练目标")
    return {"input_ids": ids, "labels": labels, "prompt_ids": prompt}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("runs/week3" if args.real else "runs/week3-demo")
    if (out / "manifest.json").exists():
        raise FileExistsError("已有数据，请用 --out 另选实验目录")
    tokenizer, rows, limit = None, demo_rows(), 60
    if args.real:
        from datasets import load_dataset
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        rows = load_dataset(SOURCE, split="train", revision=REVISION).shuffle(seed=18)
        limit = 2000
    data, seen, rejected = [], set(), Counter()
    for row in rows:
        try:
            item = clean(row)
            if item["id"] in seen:
                raise ValueError("重复问题")
            turns = [{"role": "system", "content": SYSTEM + dumps(item["tools"])},
                     {"role": "user", "content": item["query"]},
                     {"role": "assistant", "content": dumps(item["gold"])}]
            if any(x in m["content"] for m in turns for x in ("<|im_", "~" if not args.real else "<|endoftext|>")):
                raise ValueError("正文包含保留标记")
            item.update(encode(turns, tokenizer))
            if len(item["input_ids"]) > 1024:
                raise ValueError("超过 1024")
            if len(item["input_ids"]) - len(item["prompt_ids"]) > 256:
                raise ValueError("参考回复过长")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            rejected[str(exc) if isinstance(exc, ValueError) else type(exc).__name__] += 1
            continue
        data.append(item)
        seen.add(item["id"])
        if len(data) == limit:
            break
    if len(data) != limit:
        raise ValueError(f"合格数据只有 {len(data)} 条，拒绝统计 {rejected}")
    random.Random(18).shuffle(data)
    n, m = (200, 100) if args.real else (20, 8)
    splits = {"test": data[:n], "eval": data[n:n+m], "train": data[n+m:]}
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, subset in splits.items():
        content = "".join(dumps(item) + "\n" for item in subset).encode()
        (out / f"{name}.jsonl").write_bytes(content)
        files[name] = hashlib.sha256(content).hexdigest()
    lengths = sorted(len(item["input_ids"]) for item in data)
    stats = {"real": args.real, "model": MODEL if args.real else "demo",
             "source": SOURCE if args.real else "synthetic", "seed": 18,
             "revision": REVISION if args.real else None, "sha256": files,
             "counts": {k: len(v) for k, v in splits.items()}, "rejected": rejected,
             "lengths": {"p50": lengths[(limit-1)//2], "p95": lengths[int(.95*(limit-1))],
                         "max": lengths[-1]}}
    (out / "manifest.json").write_text(dumps(stats), encoding="utf-8")
    print(stats)
    first = splits["train"][0]
    target = [x for x in first["labels"] if x != -100]
    print("有效标签", tokenizer.decode(target) if args.real else "".join(map(chr, target)))
    sample = [{"role": role, "content": text} for role, text in [
        ("system", "rule"), ("user", "ask"), ("assistant", "call"),
        ("tool", "observation"), ("assistant", "final")]]
    probe = encode(sample, tokenizer)
    selected = [x for x in probe["labels"] if x != -100]
    shown = tokenizer.decode(selected) if args.real else "".join(map(chr, selected))
    assert "call" in shown and "final" in shown and "observation" not in shown
    print("多轮掩码自测", shown)


if __name__ == "__main__":
    main()
