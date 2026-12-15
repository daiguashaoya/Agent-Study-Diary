"""把个人填写的进度表汇总成 Markdown。默认只在终端输出。"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "Day29" / "理论与实践讲解" / "questions.json"
FIELDS = ["day", "id", "title", "topic", "level", "status", "minutes", "mistake"]
STATES = ("未记录", "未通过", "看提示通过", "独立通过")


def template(path, questions):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for q in questions:
            writer.writerow({**q, "status": STATES[0], "minutes": "", "mistake": ""})


def read_progress(path, questions):
    expected = {str(q["id"]): q for q in questions}
    seen, records = set(), []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS:
            raise ValueError("请保留进度表原有列名和顺序")
        for line, row in enumerate(reader, 2):
            key = row["id"]
            if key not in expected or key in seen:
                raise ValueError(f"第 {line} 行题号未知或重复")
            if any(row[field] != str(expected[key][field]) for field in FIELDS[:5]):
                raise ValueError(f"第 {line} 行基础题目信息已更改")
            if row["status"] not in STATES or row["mistake"] is None or None in row:
                raise ValueError(f"第 {line} 行状态或列数不对")
            duration = row["minutes"]
            if duration and (not duration.isdecimal() or int(duration) < 1):
                raise ValueError(f"第 {line} 行分钟数必须为正整数或留空")
            seen.add(key)
            records.append(row)
    if seen != set(expected):
        raise ValueError("进度表有缺行，请保留尚未作答的题目")
    return records


def report(records, gaps):
    counts = Counter(r["status"] for r in records)
    total = len(records)
    passed = counts["独立通过"] + counts["看提示通过"]
    logged = total - counts["未记录"]
    review = [r for r in records if r["status"] in ("未通过", "看提示通过")]
    topics = Counter(r["topic"] for r in review)
    times = [int(r["minutes"]) for r in records if r["minutes"] and r["status"] != "未记录"]
    lines = ["# 我的首月复盘", "", f"已记录 {logged}/{total}，通过 {passed}/{total}，"
             f"独立通过 {counts['独立通过']}/{total}。", "",
             f"有计时的 {len(times)} 题共 {sum(times)} 分钟。", "",
             "## 优先重做的专题", ""]
    lines.extend(f"- {topic} · {n} 题" for topic, n in topics.most_common())
    if not topics:
        lines.append("当前没有已登记的待重做题。")
    lines += ["", "## 待重做清单", ""]
    for r in review:
        note = r["mistake"].strip().replace("\n", " ") or "补写失败原因"
        lines.append(f"- [ ] {r['id']} {r['title']}（{r['status']}） · {note}")
    if not review:
        lines.append("暂无记录。")
    lines += ["", "## 工程短板", ""]
    lines.extend(f"- [ ] {gap}" for gap in gaps or ["待补充一次独立复现的失败记录"])
    schedule = ROOT / "Day30" / "理论与实践讲解" / "第二个月排期.md"
    return "\n".join(lines) + "\n\n" + schedule.read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, help="创建一张全新空白进度表")
    parser.add_argument("--input", type=Path, help="读取填过的进度表")
    parser.add_argument("--gap", action="append", help="可重复，记录一个工程短板")
    parser.add_argument("--output", type=Path, help="把 Markdown 保存为新文件")
    args = parser.parse_args()
    questions = json.loads(BANK.read_text(encoding="utf-8"))
    if args.init:
        if args.input or args.output or args.gap:
            parser.error("--init 单独使用，以免误读或覆盖记录")
        template(args.init, questions)
        print("已生成待填写表格", args.init)
        return
    records = (read_progress(args.input, questions) if args.input else
               [{**q, "status": STATES[0], "minutes": "", "mistake": ""} for q in questions])
    text = report(records, args.gap)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
