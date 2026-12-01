import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval_lm


class TemplateTokenizer:
    chat_template = "template"

    def __init__(self, accept_thinking=True, fail=False):
        self.accept_thinking = accept_thinking
        self.fail = fail
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.fail:
            raise RuntimeError("template exploded")
        if kwargs.get("enable_thinking") is not None and not self.accept_thinking:
            raise TypeError("enable_thinking is not supported")
        return "PROMPT"


class ApplyTemplateTests(unittest.TestCase):
    def test_uses_the_chat_template_with_the_system_prompt(self):
        tokenizer = TemplateTokenizer()
        result = eval_lm.apply_template(tokenizer, "question", "system")
        self.assertEqual(result, "PROMPT")
        messages = tokenizer.calls[0][0]
        self.assertEqual(messages[0], {"role": "system", "content": "system"})
        self.assertEqual(messages[1], {"role": "user", "content": "question"})

    def test_retries_without_enable_thinking_on_type_error(self):
        tokenizer = TemplateTokenizer(accept_thinking=False)
        self.assertEqual(eval_lm.apply_template(tokenizer, "question"), "PROMPT")
        self.assertEqual(len(tokenizer.calls), 2)
        self.assertNotIn("enable_thinking", tokenizer.calls[1][1])

    def test_falls_back_to_the_raw_prompt_without_a_template(self):
        self.assertEqual(eval_lm.apply_template(object(), "raw prompt"), "raw prompt")

    def test_falls_back_to_the_raw_prompt_when_the_template_fails(self):
        self.assertEqual(eval_lm.apply_template(TemplateTokenizer(fail=True), "raw prompt"), "raw prompt")


class LogitsProcessorTests(unittest.TestCase):
    def fake_modules(self):
        transformers = types.ModuleType("transformers")
        transformers.RepetitionPenaltyLogitsProcessor = lambda penalty: ("repetition", penalty)
        transformers.LogitsProcessorList = list
        torch = types.ModuleType("torch")
        torch.tensor = lambda values, device=None: values
        return {"torch": torch, "transformers": transformers}

    def test_builds_repetition_and_penalty_processors(self):
        args = types.SimpleNamespace(repetition_penalty=1.2, presence_penalty=0.0, frequency_penalty=0.0)
        with mock.patch.dict(sys.modules, self.fake_modules()):
            processors = eval_lm.build_logits_processors(args, eos_id=0)
        self.assertEqual(len(processors), 2)
        self.assertEqual(processors[0], ("repetition", 1.2))

    def test_skips_repetition_when_penalty_is_one(self):
        args = types.SimpleNamespace(repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0)
        with mock.patch.dict(sys.modules, self.fake_modules()):
            self.assertEqual(len(eval_lm.build_logits_processors(args, eos_id=0)), 1)

    def test_returns_none_without_torch(self):
        args = types.SimpleNamespace(repetition_penalty=1.2, presence_penalty=0.0, frequency_penalty=0.0)
        with mock.patch.dict(sys.modules, {"torch": None}):
            self.assertIsNone(eval_lm.build_logits_processors(args, eos_id=0))


if __name__ == "__main__":
    unittest.main()
