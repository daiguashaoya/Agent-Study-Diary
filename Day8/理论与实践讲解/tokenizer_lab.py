"""默认离线演示 BPE。用 --download 或 --local 跑真实的 Qwen 分词器。"""
import argparse
from collections import Counter

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "查询城市气温",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]},
}}]
MESSAGES = [
    {"role": "system", "content": "用中文回答天气问题。"},
    {"role": "user", "content": "杭州多少度？"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "weather", "arguments": {"city": "杭州"}}}
    ]},
    {"role": "tool", "content": '{"temperature": 18, "unit": "℃"}'},
    {"role": "assistant", "content": "杭州 18℃。"},
    {"role": "user", "content": "用一句话给出穿衣建议。"},
]


def bpe_demo():
    words = [list(word) for word in ("low", "low", "lower", "lowest")]
    for _ in range(2):
        counts = Counter(pair for word in words for pair in zip(word, word[1:]))
        pair, freq = counts.most_common(1)[0]
        for i, word in enumerate(words):
            merged = []
            j = 0
            while j < len(word):
                if tuple(word[j:j+2]) == pair:
                    merged.append("".join(pair))
                    j += 2
                else:
                    merged.append(word[j])
                    j += 1
            words[i] = merged
        print("合并", pair, "频次", freq, "结果", words)
    assert words[2] == ["low", "e", "r"]


def inspect_chat(source, allow_download):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=not allow_download)
    options = dict(tools=TOOLS, add_generation_prompt=True)
    text = tokenizer.apply_chat_template(MESSAGES, tokenize=False, **options)
    ids = tokenizer.apply_chat_template(MESSAGES, tokenize=True, return_dict=False, **options)
    assert tokenizer.encode(text, add_special_tokens=False) == ids
    assert "<tool_call>" in text and "<tool_response>" in text and "18" in text
    print(text)
    print("特殊标记", tokenizer.all_special_tokens)
    print("input_ids", ids)
    print("位置  编号  词表项  单个解码  特殊标记")
    special = set(tokenizer.all_special_ids)
    for i, token_id in enumerate(ids):
        token = tokenizer.convert_ids_to_tokens(token_id)
        print(i, token_id, repr(token), repr(tokenizer.decode([token_id])), token_id in special)
    decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    assert decoded == text
    print("完整解码", decoded, "总长度", len(ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--download", action="store_true", help="允许下载官方分词器")
    group.add_argument("--local", metavar="DIR", help="已有 Qwen2.5 Instruct 分词器的目录")
    group.add_argument("--cached", action="store_true", help="仅查找本机模型缓存")
    args = parser.parse_args()
    bpe_demo()
    if args.download or args.local or args.cached:
        inspect_chat(args.local or MODEL, args.download)
    else:
        print("真实模板实验请加 --download、--cached 或 --local DIR。")


if __name__ == "__main__":
    main()
