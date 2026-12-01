import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reward


class ExtractKeywordsTests(unittest.TestCase):
    def test_prefers_numbers_code_spans_and_capitalised_terms(self):
        keywords = reward.extract_keywords("Use `npm install` with Node 20 on Alpha systems", max_terms=6)
        self.assertIn("npm install", keywords)
        self.assertIn("20", keywords)
        self.assertIn("alpha", keywords)
        self.assertLessEqual(len(keywords), 6)

    def test_returns_empty_for_an_empty_reference(self):
        self.assertEqual(reward.extract_keywords(""), [])


class ScoreTests(unittest.TestCase):
    def test_empty_completion_scores_zero(self):
        self.assertEqual(reward.score("prompt", "", "Alpha 20"), 0.0)
        self.assertEqual(reward.score("prompt", "   ", "Alpha 20"), 0.0)

    def test_full_recall_scores_one(self):
        self.assertEqual(reward.score("prompt", "Alpha 20", "Alpha 20"), 1.0)

    def test_rambling_completion_is_penalised(self):
        self.assertLess(reward.score("prompt", "Alpha " * 100, "Alpha 20"), 1.0)

    def test_no_reference_uses_brevity(self):
        self.assertGreater(reward.score("prompt", "short answer", None), 0.0)
        self.assertGreater(
            reward.score("prompt", "short answer", None),
            reward.score("prompt", "long answer " * 100, None),
        )
        self.assertEqual(reward.score("prompt", "answer", "the a an"), 1.0)


class RewardBatchTests(unittest.TestCase):
    def test_batches_reference_lists(self):
        scores = reward.reward(["a", "b"], ["Alpha 20", "nope"], references=["Alpha 20", "Alpha 20"])
        self.assertEqual(len(scores), 2)
        self.assertEqual(scores[0], 1.0)
        self.assertLess(scores[1], 1.0)

    def test_accepts_a_scalar_reference(self):
        self.assertEqual(reward.reward(["a"], ["Alpha"], reference="Alpha"), [1.0])

    def test_empty_batch(self):
        self.assertEqual(reward.reward([], []), [])


if __name__ == "__main__":
    unittest.main()
