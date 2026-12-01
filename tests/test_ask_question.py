import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag import ask_question


class AskQuestionTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.index = Mock()
        self.vector = [0.1] * ask_question.EMBED_DIM
        self.client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=self.vector)]
        )

    def test_answer_uses_query_embedding_and_passages_with_page_numbers(self):
        self.index.query.return_value = SimpleNamespace(
            matches=[
                SimpleNamespace(metadata={"text": "Leave policy", "page_start": 3.0, "page_end": 4.0})
            ]
        )
        self.client.models.generate_content.return_value = SimpleNamespace(text="See pages 3-4.")

        answer = ask_question.answer_question(self.client, self.index, "What is the policy?")

        self.assertEqual(answer, "See pages 3-4.")
        embed_call = self.client.models.embed_content.call_args.kwargs
        self.assertEqual(embed_call["config"].task_type, "RETRIEVAL_QUERY")
        self.assertEqual(embed_call["config"].output_dimensionality, ask_question.EMBED_DIM)
        self.index.query.assert_called_once_with(
            vector=self.vector,
            top_k=ask_question.TOP_K,
            include_metadata=True,
            namespace=ask_question.NAMESPACE,
        )
        generate_call = self.client.models.generate_content.call_args.kwargs
        self.assertIn("Pages 3-4:\nLeave policy", generate_call["contents"])
        self.assertIn("What is the policy?", generate_call["contents"])
        self.assertEqual(generate_call["config"].system_instruction, ask_question.SYSTEM_PROMPT)

    def test_answer_with_evidence_returns_chunks_and_uses_overrides(self):
        self.index.query.return_value = SimpleNamespace(
            matches=[
                SimpleNamespace(id="chunk-7", score=0.83,
                                metadata={"text": "Notice period", "page_start": 40.0, "page_end": 41.0})
            ]
        )
        self.client.models.generate_content.return_value = SimpleNamespace(
            text="One week. (Section 10.1)",
            usage_metadata=SimpleNamespace(prompt_token_count=1200, candidates_token_count=15),
        )

        result = ask_question.answer_with_evidence(
            self.client, self.index, "Notice?", top_k=3, namespace="hr-test"
        )

        self.assertEqual(result["answer"], "One week. (Section 10.1)")
        self.assertEqual(result["chunks"], [
            {"id": "chunk-7", "score": 0.83, "page_start": 40, "page_end": 41, "section": None}
        ])
        self.assertEqual(result["usage"], {"input_tokens": 1200, "output_tokens": 15})
        query_call = self.index.query.call_args.kwargs
        self.assertEqual(query_call["top_k"], 3)
        self.assertEqual(query_call["namespace"], "hr-test")

    def test_answer_with_evidence_no_matches_returns_empty_chunks(self):
        self.index.query.return_value = SimpleNamespace(matches=[])
        result = ask_question.answer_with_evidence(self.client, self.index, "Leave?")
        self.assertEqual(result["chunks"], [])
        self.client.models.generate_content.assert_not_called()

    def test_no_matches_does_not_generate_answer(self):
        self.index.query.return_value = SimpleNamespace(matches=[])
        self.assertIn("could not find", ask_question.answer_question(self.client, self.index, "Leave?"))
        self.client.models.generate_content.assert_not_called()

    def test_missing_or_invalid_embedding_fails_before_query(self):
        for embeddings in (None, [SimpleNamespace(values=None)], [SimpleNamespace(values=[0.1])]):
            with self.subTest(embeddings=embeddings):
                self.client.models.embed_content.return_value = SimpleNamespace(embeddings=embeddings)
                with self.assertRaises(RuntimeError):
                    ask_question.retrieve(self.client, self.index, "Leave?")
        self.index.query.assert_not_called()

    def test_missing_metadata_and_empty_answer_raise(self):
        self.index.query.return_value = SimpleNamespace(
            matches=[SimpleNamespace(metadata={"text": "Leave policy"})]
        )
        with self.assertRaises(RuntimeError):
            ask_question.answer_question(self.client, self.index, "Leave?")
        self.client.models.generate_content.assert_not_called()

        self.index.query.return_value.matches[0].metadata.update(page_start=1, page_end=1)
        self.client.models.generate_content.return_value = SimpleNamespace(text=None)
        with self.assertRaises(RuntimeError):
            ask_question.answer_question(self.client, self.index, "Leave?")

    def test_interactive_mode_answers_multiple_questions(self):
        with (
            patch("sys.argv", ["ask_question.py"]),
            patch.dict("os.environ", {"GOOGLE_API_KEY": "test", "PINECONE_API_KEY": "test"}),
            patch("rag.ask_question.load_dotenv"),
            patch("rag.ask_question.genai.Client"),
            patch("rag.ask_question.Pinecone"),
            patch("rag.ask_question.answer_question", return_value="Answer") as answer,
            patch("builtins.input", side_effect=["First?", "Second?", "exit"]),
            patch("builtins.print"),
        ):
            ask_question.main()
        self.assertEqual([call.args[2] for call in answer.call_args_list], ["First?", "Second?"])


if __name__ == "__main__":
    unittest.main()
