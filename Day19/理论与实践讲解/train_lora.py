"""默认检查数据和组批，传 --real 才会在单张 GPU 上训练。"""
import argparse
import hashlib
import json
from pathlib import Path


def read_split(out, meta, name):
    data = (out / f"{name}.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["sha256"][name]:
        raise ValueError(f"{name} 文件摘要不符")
    rows = [json.loads(line) for line in data.splitlines()]
    if not rows or len(rows) != meta["counts"][name]:
        raise ValueError("分区数量不符")
    for row in rows:
        ids, y, prompt = row["input_ids"], row["labels"], row["prompt_ids"]
        start = len(prompt)
        if (len(ids) != len(y) or ids[:start] != prompt or y[:start] != [-100]*start
                or start >= len(ids) or y[start] != ids[start]
                or any(t != -100 and t != x for x, t in zip(ids, y))):
            raise ValueError(f"掩码错误 {row['id']}")
    return rows


def pad_batch(rows, pad):
    width = max(len(r["input_ids"]) for r in rows)
    result = {"input_ids": [], "labels": [], "attention_mask": []}
    for row in rows:
        n = len(row["input_ids"])
        result["input_ids"].append(row["input_ids"] + [pad] * (width - n))
        result["labels"].append(row["labels"] + [-100] * (width - n))
        result["attention_mask"].append([1] * n + [0] * (width - n))
    return result


def fit(out, model_id, train, dev):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("请使用支持 BF16 的单卡 CUDA 环境")
    set_seed(19)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    peft = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                      lora_dropout=0.05, target_modules=["q_proj", "v_proj"])
    config = SFTConfig(
        output_dir=str(out / "checkpoints"), logging_dir=str(out / "tb"),
        num_train_epochs=1, learning_rate=1e-4, warmup_ratio=0.05,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=8, max_grad_norm=1.0, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, eval_strategy="steps", eval_steps=25, save_strategy="no",
        report_to="tensorboard", seed=19, max_length=1024, packing=False,
        dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False)

    def dataset(rows):
        return Dataset.from_list([{"input_ids": r["input_ids"], "labels": r["labels"]}
                                  for r in rows])

    def collate(rows):
        batch = pad_batch(rows, tokenizer.pad_token_id)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}

    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset(train),
                         eval_dataset=dataset(dev), processing_class=tokenizer,
                         data_collator=collate, peft_config=peft)
    trainer.model.print_trainable_parameters()
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(out / "adapter"))
    return {"steps": result.global_step, "train_loss": result.training_loss,
            "eval_loss": metrics["eval_loss"], "history": trainer.state.log_history,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "params": {"rank": peft.r, "alpha": peft.lora_alpha, "targets": ["q_proj", "v_proj"],
                       "lr": config.learning_rate, "accum": config.gradient_accumulation_steps,
                       "epochs": config.num_train_epochs, "clip": config.max_grad_norm,
                       "warmup": config.warmup_ratio, "seed": config.seed}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("runs/week3" if args.real else "runs/week3-demo")
    meta = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if meta["real"] != args.real:
        raise ValueError("数据模式与命令行不一致")
    if args.real and (out / "adapter").exists():
        raise FileExistsError("此实验已有适配器，请指定新的数据目录")
    train, dev = [read_split(out, meta, name) for name in ("train", "eval")]
    if {r["id"] for r in train} & {r["id"] for r in dev}:
        raise ValueError("训练集和验证集有交集")
    batch = pad_batch([train[0], {"input_ids": [1, 2], "labels": [-100, 2]}], 0)
    assert batch["labels"][1][-1] == -100 and batch["attention_mask"][1][-1] == 0
    log = {"real": args.real, "sha256": meta["sha256"], "model": meta["model"]}
    if args.real:
        log.update(fit(out, meta["model"], train, dev))
    else:
        print("仅验证文件、掩码与补齐，未训练模型。")
    (out / "training.json").write_text(json.dumps(log, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print("已记录", out / "training.json")


if __name__ == "__main__":
    main()
