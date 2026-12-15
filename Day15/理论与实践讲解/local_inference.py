"""默认只验证工具协议。--real 在支持 BF16 的单张 CUDA 卡上运行。"""
import argparse
import json
import re
from time import perf_counter

MODEL = "Qwen/Qwen2.5-3B-Instruct"
TOOLS = [{"type": "function", "function": {
    "name": "add", "description": "Add two integers.",
    "parameters": {"type": "object", "properties": {
        "a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"], "additionalProperties": False}}}]
QUESTION = "请务必使用 add 工具计算 17 加 25，收到返回值后再回答。"


def execute(text):
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
    if len(blocks) != 1:
        raise ValueError(f"需要一次工具调用，实际输出为 {text!r}")
    call = json.loads(blocks[0])
    if not isinstance(call, dict) or call.get("name") != "add":
        raise ValueError("未知工具")
    args = call.get("arguments")
    if not isinstance(args, dict) or set(args) != {"a", "b"}:
        raise ValueError("需要 a 和 b")
    if any(type(value) is not int for value in args.values()):
        raise ValueError("只接受整数")
    return call, args["a"] + args["b"]


def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的 CUDA 环境")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    torch.cuda.synchronize()
    print(f"加载 {perf_counter() - start:.2f} s，"
          f"当前 {torch.cuda.memory_allocated()/2**30:.2f} GiB，"
          f"加载峰值 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    return tokenizer, model


def generate(tokenizer, model, messages):
    import torch

    ids = tokenizer.apply_chat_template(
        messages, tools=TOOLS, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        result = model.generate(ids, do_sample=False, max_new_tokens=128,
                                pad_token_id=tokenizer.eos_token_id)
    print(f"推理峰值 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    return tokenizer.decode(result[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    if not parser.parse_args().real:
        sample = '<tool_call>{"name":"add","arguments":{"a":17,"b":25}}</tool_call>'
        assert execute(sample)[1] == 42
        print("协议自测通过，合成调用返回 42。未加载模型。")
        return
    tokenizer, model = load()
    messages = [{"role": "user", "content": QUESTION}]
    raw = generate(tokenizer, model, messages)
    print("模型原文", raw)
    call, value = execute(raw)
    messages.extend([
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": call}]},
        {"role": "tool", "name": "add", "content": str(value)}])
    print("工具结果", value, "最终回复", generate(tokenizer, model, messages))


if __name__ == "__main__":
    main()
