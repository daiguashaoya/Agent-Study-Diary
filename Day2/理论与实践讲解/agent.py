"""默认离线。python agent.py --live 才会请求已配置的模型。"""
import argparse
import json
import os


def add(a: int, b: int) -> int:
    if type(a) is not int or type(b) is not int:
        raise TypeError("a 和 b 都要用整数")
    return a + b


def lookup(topic: str) -> str:
    notes = {"JSONL": "每行一个 JSON 值", "ReAct": "交替执行动作、读取观察结果"}
    return notes.get(topic, "未收录这个词条")


def schema(name, description, fields):
    params = {"type": "object", "properties": {k: {"type": v} for k, v in fields.items()},
              "required": list(fields), "additionalProperties": False}
    return {"type": "function", "function": {"name": name, "description": description,
                                              "parameters": params, "strict": True}}


TOOLS = [schema("add", "两个整数相加", {"a": "integer", "b": "integer"}),
         schema("lookup", "查本地笔记，支持 JSONL 和 ReAct", {"topic": "string"})]
FUNCTIONS = {"add": add, "lookup": lookup}


def run(ask, question, max_steps=6) -> str:
    messages = [{"role": "system", "content": "用提供的工具核实答案，再用中文简答。"},
                {"role": "user", "content": question}]
    step = 0
    while step < max_steps:
        step += 1
        reply = ask(messages, TOOLS)
        messages.append(reply)
        if not reply.get("tool_calls"):
            return reply.get("content") or "模型没有给出文本"
        for call in reply["tool_calls"]:
            fn = call["function"]
            args = json.loads(fn["arguments"])
            result = FUNCTIONS[fn["name"]](**args)
            print(f"步骤 {step} · {call['id']} · {fn['name']} → {result}")
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
    raise RuntimeError("模型调用达到上限")


def replay(messages, tools):
    results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    if results:
        return {"role": "assistant", "content": f"和为 {results[0]}。JSONL 的格式是{results[1]}。"}
    calls = []
    for name, args in [("add", {"a": 17, "b": 25}), ("lookup", {"topic": "JSONL"})]:
        calls.append({"id": "call_" + name, "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args)}})
    return {"role": "assistant", "content": None, "tool_calls": calls}


def online(messages, tools):
    from openai import OpenAI
    response = OpenAI().chat.completions.create(
        model=os.environ["OPENAI_MODEL"], messages=messages, tools=tools)
    return response.choices[0].message.model_dump(exclude_none=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    ask = online if parser.parse_args().live else replay
    print(run(ask, "分别调用两个工具，算 17 加 25，查 JSONL 是什么。"))
