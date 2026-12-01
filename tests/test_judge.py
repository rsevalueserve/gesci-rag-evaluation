import json
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from rag import evaluate, judge

VALID = {"accuracy": 45, "sections": 30, "conciseness": 10, "grounding": 10,
         "justification": "Correct notice periods and section 10.1."}


class ParseVerdictTests(unittest.TestCase):
    def test_total_is_sum_of_criteria(self):
        verdict = judge.parse_verdict(json.dumps(VALID))
        self.assertEqual(verdict["score"], 95)
        self.assertEqual(verdict["criteria"]["sections"], 30)

    def test_out_of_range_or_missing_values_are_rejected(self):
        for bad in ({**VALID, "accuracy": 60}, {**VALID, "sections": -1},
                    {k: v for k, v in VALID.items() if k != "grounding"},
                    {**VALID, "justification": ""}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                judge.parse_verdict(json.dumps(bad))

    def test_judge_response_sends_both_answers_with_json_config(self):
        client = Mock()
        client.models.generate_content.return_value = SimpleNamespace(text=json.dumps(VALID))
        verdict = judge.judge_response(client, "Q?", "Expected text", "RAG text", model="m")
        call = client.models.generate_content.call_args.kwargs
        self.assertIn("Expected text", call["contents"])
        self.assertIn("RAG text", call["contents"])
        self.assertEqual(call["config"].temperature, 0)
        self.assertEqual(call["config"].response_mime_type, "application/json")
        self.assertEqual(verdict["score"], 95)


class JudgeColumnsTests(unittest.TestCase):
    def setUp(self):
        answer = {"answer": "One week. (Section 10.1)", "chunks": []}
        self.df = evaluate.generate_responses(evaluate.load_eval_set(), lambda q: answer, limit=2)

    def test_justification_is_column_f(self):
        self.assertEqual(list(self.df.columns[:6]), [
            "S.No", "Question", "Expected Answer", "RAG Response",
            "LLM Judge score", "LLM Judge justification",
        ])

    def test_scores_written_only_for_answered_rows(self):
        verdict = judge.parse_verdict(json.dumps(VALID))
        df = evaluate.judge_responses(self.df, lambda q, e, r: verdict)
        self.assertEqual(list(df["LLM Judge score"].dropna()), [95, 95])
        self.assertEqual(df.iloc[0]["LLM Judge justification"], VALID["justification"])
        self.assertEqual(df.iloc[0]["accuracy"], 45)

    def test_judge_error_is_not_a_zero_score(self):
        def failing(q, e, r):
            raise ValueError("bad json")

        df = evaluate.judge_responses(self.df, failing)
        self.assertTrue(df["LLM Judge score"].isna().all())
        self.assertEqual(df.iloc[0]["Judge Status"], "error: bad json")


class SummaryTests(unittest.TestCase):
    def test_average_uses_only_judged_rows_and_reports_coverage(self):
        answer = {"answer": "One week. (Section 10.1)", "chunks": []}
        df = evaluate.generate_responses(evaluate.load_eval_set(), lambda q: answer, limit=3)
        scores = iter([judge.parse_verdict(json.dumps(VALID)),
                       judge.parse_verdict(json.dumps({**VALID, "accuracy": 25}))])

        def judge_fn(q, e, r):
            verdict = next(scores, None)
            if verdict is None:
                raise ValueError("bad json")
            return verdict

        df = evaluate.judge_responses(df, judge_fn)
        summary = evaluate.summarize(df, "test", {"top_k": 5})

        self.assertEqual(summary["avg_score"], 85.0)  # (95 + 75) / 2, error row excluded
        self.assertEqual((summary["n_answered"], summary["n_judged"], summary["n_errors"]), (3, 2, 1))
        self.assertEqual(summary["top_k"], 5)


class TokensAndSummaryFileTests(unittest.TestCase):
    def test_tokens_are_saved_per_row_and_summed(self):
        answer = {"answer": "One week. (Section 10.1)", "chunks": [],
                  "usage": {"input_tokens": 1000, "output_tokens": 20}}
        df = evaluate.generate_responses(evaluate.load_eval_set(), lambda q: answer, limit=2)
        verdict = {**judge.parse_verdict(json.dumps(VALID)), "tokens": 500}
        df = evaluate.judge_responses(df, lambda q, e, r: verdict)
        summary = evaluate.summarize(df, "t", {}, {"total_time_s": 12.0})
        self.assertEqual(df.iloc[0]["Input Tokens"], 1000)
        self.assertEqual(summary["avg_input_tokens"], 1000.0)
        self.assertEqual(summary["total_rag_tokens"], 2040)
        self.assertEqual(summary["total_judge_tokens"], 1000)
        self.assertEqual(summary["total_time_s"], 12.0)

    def test_append_summary_keeps_old_rows_when_columns_are_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.csv"
            evaluate.append_summary({"run_name": "old", "avg_score": 90.0}, path)
            evaluate.append_summary({"run_name": "new", "avg_score": 93.0, "total_time_s": 60.0}, path)
            rows = evaluate.pd.read_csv(path)
        self.assertEqual(list(rows["run_name"]), ["old", "new"])
        self.assertTrue(rows["total_time_s"].isna().iloc[0])
        self.assertEqual(rows["total_time_s"].iloc[1], 60.0)


if __name__ == "__main__":
    unittest.main()
