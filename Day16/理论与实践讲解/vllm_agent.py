"""与 Day2 共用工具和循环。默认使用模拟回复，加 --real 请求本机 vLLM。"""
import argparse
import json
import runpy
from pathlib import Path


def estimate(params=7_000_000_000, trainable=20_000_000, tokens=4096):
    kv = 2 * 32 * tokens * 8 * 128 * 2
    activations = 32 * tokens * 4096 * 2
    return {"推理权重": 2 * params, "单请求 KV": kv,
            "全参持久状态": 16 * params,
            "LoRA 持久状态": 2 * params + 16 * trainable,
            "每层存一份隐藏状态": activations}


def replay(messages, tools):
    assert "add" in {item["function"]["name"] for item in tools}
    if messages[-1]["role"] == "tool":
        assert messages[-1]["tool_call_id"] == "demo-1"
        assert "42" in messages[-1]["content"]
        return {"role": "assistant", "content": "工具返回 42"}
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "demo-1", "type": "function", "function": {
            "name": "add", "arguments": json.dumps({"a": 17, "b": 25})}}]}


def make_ask():
    from openai import OpenAI

    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local",
                    timeout=60, max_retries=0)

    def ask(messages, tools):
        result = client.chat.completions.create(
            model="week3", messages=messages, tools=tools,
            tool_choice="auto", temperature=0, max_tokens=256)
        message = result.choices[0].message
        print("本轮调用", message.tool_calls)
        return message.model_dump(exclude_none=True)

    return ask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    for item, size in estimate().items():
        print(f"{item} {size/1e9:.3f} GB / {size/2**30:.3f} GiB")
    root = Path(__file__).resolve().parents[2]
    run = runpy.run_path(str(root / "Day2" / "理论与实践讲解" / "agent.py"))["run"]
    ask = make_ask() if args.real else replay
    print("vLLM" if args.real else "离线回放", run(ask, "请调用 add 计算 17 加 25。"))


if __name__ == "__main__":
    main()
