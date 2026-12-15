"""把第三周的可复现实验复制到一个新项目。不会推送，也不会复制训练数据或模型。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]
FILES = {
    18: "scripts/prepare_data.py",
    19: "src/train_lora.py",
    20: "eval/evaluate.py",
    21: "scripts/report.py",
    26: "eval/reward.py",
    27: "src/dpo_demo.py",
}


def snapshot(run):
    records = [json.loads((run / name).read_text(encoding="utf-8"))
               for name in ("manifest.json", "training.json", "metrics.json")]
    data, training, scores = records
    if not (data["real"] and training["real"] and scores["real"]):
        raise ValueError("不能把离线演示标成真实基线")
    if (training["sha256"] != data["sha256"] or scores["test_sha256"] != data["sha256"]["test"]
            or scores["n"] != data["counts"]["test"] or training["model"] != data["model"]):
        raise ValueError("模型或数据切分不一致")
    return {"model": data["model"], "data_revision": data["revision"],
            "split_sha256": data["sha256"], "params": training["params"],
            "n": scores["n"], "metrics": scores["metrics"]}


def create(target, run=None, init_git=False):
    inputs = {}
    for day, destination in FILES.items():
        folder = ROOT / f"Day{day}" / "理论与实践讲解"
        source = folder / Path(destination).name
        if not source.is_file():
            raise FileNotFoundError(source)
        inputs[destination] = source
    card = {"version": "v1", "results": snapshot(run) if run else None, "source_sha256": {}}
    target.mkdir(parents=True, exist_ok=False)
    for directory in ("data", "src", "eval", "scripts"):
        (target / directory).mkdir()
    for dest, source in inputs.items():
        shutil.copyfile(source, target / dest)
        card["source_sha256"][dest] = hashlib.sha256((target / dest).read_bytes()).hexdigest()
    (target / "baseline_v1.json").write_text(json.dumps(card, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    (target / "data/README.md").write_text("只存数据来源和切分说明。原始数据保留在本地 runs/。\n",
                                           encoding="utf-8")
    (target / ".gitignore").write_text(
        "data/*\n!data/README.md\nruns/\n.env*\n*.safetensors\n*.pt\n__pycache__/\n.venv/\n",
        encoding="utf-8")
    notes = Path(__file__).resolve().parent
    if not (notes / "项目计划.md").is_file():
        notes = ROOT / "Day28" / "理论与实践讲解"
    shutil.copyfile(notes / "项目计划.md", target / "README.md")
    if init_git:
        subprocess.run(["git", "init", str(target)], check=True)
    print("已创建", target.resolve(), "已核对真实结果" if run else "仅归档代码，尚无实测结果")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("--run", type=Path, help="第三周真实实验目录")
    parser.add_argument("--init-git", action="store_true")
    args = parser.parse_args()
    create(args.target, args.run, args.init_git)
