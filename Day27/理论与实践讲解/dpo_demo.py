"""默认仅检查偏好对并用标量验证 DPO，明确传入 --train 才加载模型。"""
import argparse
import json
import math
from pathlib import Path


def make_pairs():
    rows = []
    for city in ("南京", "北京", "杭州", "广州", "武汉", "西安", "成都", "青岛"):
        for user_intent, chosen, rejected in (("天气", "weather", "time"),
                                               ("当地时间", "time", "weather")):
            prompt = (f"可选工具 weather 和 time，参数只有 city。查询{city}的{user_intent}。"
                      "仅输出包含 name 和 arguments 的 JSON 对象。")
            def call(name):
                return json.dumps({"name": name, "arguments": {"city": city}}, ensure_ascii=False)
            rows.append({"prompt": prompt, "chosen": call(chosen), "rejected": call(rejected)})
    return rows


def check_pairs(rows):
    assert len(rows) == 16 and len({r["prompt"] for r in rows}) == len(rows)
    for row in rows:
        good, bad = (json.loads(row[key]) for key in ("chosen", "rejected"))
        assert good["arguments"] == bad["arguments"]
        assert good["arguments"]["city"] in row["prompt"]
        assert {good["name"], bad["name"]} == {"weather", "time"}
        assert good["name"] == ("weather" if "天气" in row["prompt"] else "time")


def offline_demo(beta):
    # x 是二选一策略的 log odds，参考策略给两种回答各一半概率。
    x = 0.0
    for step in range(6):
        p = 1 / (1 + math.exp(-x))
        margin = beta * x
        loss = math.log1p(math.exp(-margin))
        kl = p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p))
        print(f"模拟 step={step} loss={loss:.5f} margin={margin:.5f} KL={kl:.5f}")
        if step < 5:
            x += beta / (1 + math.exp(margin))
    assert loss < math.log(2) and margin > 0 and kl >= 0


def train(rows, args):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    if not torch.cuda.is_available():
        raise SystemExit("真实训练需要 CUDA。去掉 --train 可做离线自测。")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("输出目录非空，请用 --output 指定一个新目录。")
    set_seed(27)
    bf16 = torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_list([
        {"prompt": [{"role": "user", "content": r["prompt"]}],
         "chosen": [{"role": "assistant", "content": r["chosen"]}],
         "rejected": [{"role": "assistant", "content": r["rejected"]}]}
        for r in rows
    ])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if bf16 else torch.float16)
    model.config.use_cache = False
    adapter = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                         target_modules=["q_proj", "v_proj"], lora_dropout=0.0)
    config = DPOConfig(
        output_dir=str(args.output), max_steps=args.steps, beta=args.beta,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        max_prompt_length=128, max_length=256, learning_rate=5e-6,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, save_strategy="no", report_to="none", seed=27,
    )
    trainer = DPOTrainer(model=model, ref_model=None, args=config, processing_class=tokenizer,
                         train_dataset=dataset, peft_config=adapter)
    trainer.train()
    trainer.save_model(str(args.output / "adapter"))
    trainer.save_state()
    print("已保存适配器与训练日志", args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[2] / "runs" / "day27-dpo")
    args = parser.parse_args()
    if args.steps < 1 or not 0.001 <= args.beta <= 1:
        parser.error("本练习要求 steps ≥ 1 且 0.001 ≤ beta ≤ 1")
    rows = make_pairs()
    check_pairs(rows)
    print("通过检查的偏好对", len(rows), rows[0])
    if args.train:
        train(rows, args)
    else:
        offline_demo(args.beta)


if __name__ == "__main__":
    main()
