# 第一周 · 从 JSONL 到一个可训练的分类器

本周的最小复现只用 CPU 和本地样本。使用 Python 3.11，安装 `python -m pip install torch==2.6.0 "pydantic>=2,<3"`。以下命令在整个学习仓库根目录运行。

```powershell
python Day1/理论与实践讲解/main.py -i Day1/理论与实践讲解/sample.jsonl -o runs/clean.jsonl
python Day2/理论与实践讲解/agent.py
python Day3/理论与实践讲解/memory_agent.py
python Day4/理论与实践讲解/tensor_drills.py
python Day5/理论与实践讲解/autograd_lab.py
python Day6/理论与实践讲解/train.py
python Day7/理论与实践讲解/review.py
```

验收时，核对清洗结果有 2 条、工具回复含 42 和 JSONL 说明、张量题有 15 行，最后运行训练与复盘脚本。Day6 生成 runs/day6/weights.pt。离线回放用于验证程序流程，不能衡量真实模型的工具选择能力。合成任务的结果也不能代表真实语料表现。

## 个人仓库发布练习

先在自己的副本中检查目标仓库和当前分支。仅选择自己确认可以公开的文件。下面以本周 README 和自测为例，完整发布时也要加入依赖的 Day2 文件和自己的练习。

```powershell
git status --short
git remote -v
git branch --show-current
git add -- Day7/理论与实践讲解/README.md Day7/理论与实践讲解/review.py Day2/理论与实践讲解/agent.py
git diff --cached
git commit -m "Document and test the first week of agent and PyTorch practice"
git push -u origin HEAD
```

最后两条命令会写入提交并向已配置的 origin 发布当前分支。执行前核对远端地址、提交范围和可见性。没有配置个人远端时保留本地版本即可。
