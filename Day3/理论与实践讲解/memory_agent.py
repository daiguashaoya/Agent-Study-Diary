"""在 Day 2 的协议之上增加完整轮次窗口、工具错误回传和终答校验。"""
import argparse
import json
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Day2" / "理论与实践讲解"))
from agent import FUNCTIONS, TOOLS, online


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answer: str = Field(min_length=1)
    used: list[str]


def cost(messages, encode=None):
    payload = json.dumps([TOOLS, messages], ensure_ascii=False)
    return len(encode(payload)) if encode else len(payload.encode("utf-8"))


def window(history, active, limit, encode=None):
    system = [{"role": "system", "content":
               '用工具核实，最后只输出 JSON，例如 {"answer":"结果","used":["add"]}。'}]
    body = active.copy()
    if cost(system + body, encode) > limit:
        raise ValueError("当前轮超出预算，请缩短输入或工具输出")
    for turn in reversed(history):
        if cost(system + turn + body, encode) > limit:
            break
        body = turn + body
    return system + body


def execute(call):
    fn = call["function"]
    try:
        name = fn["name"]
        result = FUNCTIONS[name](**json.loads(fn["arguments"]))
        content = {"ok": True, "value": result}
    except (KeyError, ValueError, TypeError) as exc:
        content = {"ok": False, "error": str(exc)[:120]}
    print(f"  {call['id']} · {fn['name']} · {content}")
    return {"role": "tool", "tool_call_id": call["id"],
            "content": json.dumps(content, ensure_ascii=False)}


def chat(ask, history, question, limit=2400, encode=None, attempts=6) -> Answer:
    active = [{"role": "user", "content": question}]
    for step in range(1, attempts + 1):
        prompt = window(history, active, limit, encode)
        print(f"第 {step} 步 · 消息 {len(prompt)} 条 · 预算 {cost(prompt, encode)}/{limit}")
        reply = ask(prompt, TOOLS)
        active.append(reply)
        if reply.get("tool_calls"):
            active.extend(execute(call) for call in reply["tool_calls"])
            continue
        try:
            result = Answer.model_validate_json(reply.get("content") or "")
        except ValidationError as exc:
            problem = exc.errors(include_input=False)[0]
            print("  终答校验失败，要求修复", problem["loc"], problem["type"])
            active.append({"role": "user", "content":
                           f"仅修正 JSON，错误为 {problem['loc']} {problem['type']}，需要 answer 和 used。"})
            continue
        history.append(active)
        return result
    raise RuntimeError("达到重试上限，未写入失败轮次")


def replay(messages, tools):
    first = max(i for i, m in enumerate(messages)
                if m["role"] == "user" and not m["content"].startswith("仅修正"))
    current = messages[first:]
    observations = [json.loads(m["content"]) for m in current if m["role"] == "tool"]
    if not observations or not observations[-1]["ok"]:
        args = {"a": 17 if observations else "十七", "b": 25}
        call = {"id": f"add_{len(observations)}", "type": "function",
                "function": {"name": "add", "arguments": json.dumps(args)}}
        return {"role": "assistant", "tool_calls": [call]}
    data = {"answer": str(observations[-1]["value"])}
    if current[-1]["role"] == "user":
        data["used"] = ["add"]
    return {"role": "assistant", "content": json.dumps(data)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--tokens", action="store_true")
    args = parser.parse_args()
    encode = None
    if args.tokens:
        import tiktoken
        encode = tiktoken.get_encoding("cl100k_base").encode_ordinary
    history = []
    for index in range(1, 4):
        answer = chat(online if args.live else replay, history, f"第 {index} 轮，请计算 17 加 25。", encode=encode)
        print("已保存", len(history), "轮", answer.model_dump())
