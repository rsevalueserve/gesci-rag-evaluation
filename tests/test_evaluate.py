import tempfile
import unittest
from pathlib import Path

from rag import evaluate


def fake_answer(question):
    return {
        "answer": "One week notice. (Section 10.1)",
        "chunks": [{"id": "chunk-1", "score": 0.9, "page_start": 40, "page_end": 41}],
    }


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.df = evaluate.load_eval_set()

    def test_load_eval_set_has_57_questions_and_empty_responses(self):
        self.assertEqual(len(self.df), 57)
        self.assertTrue(self.df[evaluate.RESPONSE_COL].isna().all())

    def test_generate_fills_response_evidence_and_respects_limit(self):
        df = evaluate.generate_responses(self.df, fake_answer, limit=2)
        done = df[df["RAG Status"] == "ok"]
        self.assertEqual(len(done), 2)
        first = done.iloc[0]
        self.assertEqual(first[evaluate.RESPONSE_COL], "One week notice. (Section 10.1)")
        self.assertEqual(first["Retrieved Pages"], "40-41")
        self.assertEqual(first["Word Count"], 5)

    def test_parallel_workers_fill_every_row(self):
        df = evaluate.generate_responses(self.df, fake_answer, workers=4)
        self.assertTrue((df["RAG Status"] == "ok").all())
        self.assertEqual(df[evaluate.RESPONSE_COL].nunique(), 1)

    def test_errors_are_recorded_not_raised(self):
        def failing(question):
            raise RuntimeError("quota exceeded")

        df = evaluate.generate_responses(self.df, failing, limit=1)
        self.assertEqual(df.iloc[0]["RAG Status"], "error: quota exceeded")
        self.assertTrue(df[evaluate.RESPONSE_COL].isna().all())

    def test_resume_skips_finished_rows(self):
        df = evaluate.generate_responses(self.df, fake_answer, limit=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.xlsx"
            df.to_excel(path, index=False)
            resumed = evaluate.load_previous(path, evaluate.load_eval_set())

        calls = []
        evaluate.generate_responses(resumed, lambda q: calls.append(q) or fake_answer(q), limit=1)
        self.assertEqual(calls, [self.df.iloc[3]["Question"]])


if __name__ == "__main__":
    unittest.main()
