"""只读分析 RAGLAB 源文件。默认展示阅读路线，传入目录时验证定位。"""
import argparse
import ast
from pathlib import Path

ROUTE = {
    "main-evaluation.py": ("get_config", "get_algorithm", "inference"),
    "raglab/rag/utils.py": ("get_algorithm", "NaiveRag"),
    "raglab/rag/infer_alg/naive_rag/naiverag.py": (
        "inference", "infer", "search", "generate", "record_result", "save_result"),
    "raglab/dataset/metrics.py": ("exact_match", "normalize_text", "f1_score"),
}


def locate(source: str, targets: tuple[str, ...]) -> dict[str, list[int]]:
    hits = {name: [] for name in targets}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        else:
            continue
        if name in hits:
            hits[name].append(node.lineno)
    return {name: sorted(lines) for name, lines in hits.items()}


def inspect_repo(root: Path) -> list[str]:
    missing = []
    for relative, targets in ROUTE.items():
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        hits = locate(path.read_text(encoding="utf-8-sig"), targets)
        print(relative)
        for name, lines in hits.items():
            print(f"  {name:18} {lines}")
            if not lines:
                missing.append(f"{relative}::{name}")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?")
    root = parser.parse_args().repo
    if root is None:
        sample = "def infer(x):\n    return model.generate(x)\n"
        assert locate(sample, ("infer", "generate", "search")) == {
            "infer": [1], "generate": [2], "search": []}
        print("离线模式，以下是阅读线索，尚未读取外部仓库。")
        for path, names in ROUTE.items():
            print(path, "→", ", ".join(names))
        return
    missing = inspect_repo(root)
    if missing:
        raise SystemExit("请核对仓库路径和版本，未找到 " + ", ".join(missing))
    print("定位完成。按行号核对分支、实参和返回值。")


if __name__ == "__main__":
    main()
