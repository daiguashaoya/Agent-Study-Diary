"""在本目录运行 python -m unittest -v test_reward。"""
import json
import unittest

from reward import evaluate, score


class RewardTest(unittest.TestCase):
    def setUp(self):
        self.tools = [{"function": {"name": n}} for n in ("weather", "time")]
        self.gold = {"name": "weather", "arguments": {"city": "南京", "days": 1}}

    def test_order_and_unicode(self):
        raw = r'{"arguments":{"days":1,"city":"\u5357\u4eac"},"name":"weather"}'
        self.assertEqual(score(raw, self.gold, self.tools), (1.0, "correct"))

    def test_invalid_formats(self):
        for raw in ("", "[]", "null", "{}", '{"name":"x","arguments":[]}',
                    '{"name":"x","name":"weather","arguments":{}}',
                    '{"name":"x","arguments":{"n":NaN}}',
                    '{"name":"weather","arguments":{},"more":true}'):
            with self.subTest(raw=raw):
                self.assertEqual(score(raw, self.gold, self.tools), (0.0, "format"))

    def test_tool_choice(self):
        for name, expected in (("ghost", (0.1, "hallucination")), ("time", (0.2, "tool"))):
            raw = json.dumps({"name": name, "arguments": self.gold["arguments"]})
            self.assertEqual(score(raw, self.gold, self.tools), expected)

    def test_argument_type(self):
        for days in (True, "1", 2):
            raw = json.dumps({"name": "weather", "arguments": {"city": "南京", "days": days}})
            self.assertEqual(score(raw, self.gold, self.tools), (0.5, "arguments"))

    def test_invalid_gold(self):
        with self.assertRaises(ValueError):
            score("{}", self.gold, [])

    def test_empty_subset(self):
        self.assertEqual(evaluate([{"model": "base"}], "sft"), ({}, None))


if __name__ == "__main__":
    unittest.main()
