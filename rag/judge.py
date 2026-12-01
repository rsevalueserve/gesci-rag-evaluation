"""LLM-as-judge: score a RAG response against the expected answer (0-100)."""

import json

from google.genai import types

from rag.ask_question import token_usage
from rag.config import JUDGE_MODEL

# criterion -> max points
RUBRIC = {
    "accuracy": 50,     # key facts of the expected answer present, no contradictions
    "sections": 30,     # cites the same manual sections; penalize missing or extra ones
    "conciseness": 10,  # <= 50 words, conversational, no padding
    "grounding": 10,    # no invented facts beyond the expected answer / manual
}

JUDGE_PROMPT = """You are a strict evaluator of an HR chatbot that answers questions about the
GESCI Human Resource Policies and Procedures Manual. Compare the RAG RESPONSE with the
EXPECTED ANSWER written by HR and score it with this rubric:

- accuracy (0-50): the key facts of the expected answer are present and correct; deduct for
  missing conditions/exceptions and heavily for contradictions. A different wording with the
  same meaning gets full marks. If the expected answer says the manual does not cover something,
  the response must also say so.
- sections (0-30): the response cites the same section numbers as the expected answer.
  Deduct proportionally for each missing section and for each wrong/extra section.
  If the expected answer cites no section, give full marks unless a wrong section is cited.
- conciseness (0-10): at most 50 words (the response has {word_count} words), direct and
  conversational. Deduct for padding or exceeding the limit.
- grounding (0-10): no invented facts, numbers or policies that are not in the expected answer.

QUESTION:
{question}

EXPECTED ANSWER:
{expected}

RAG RESPONSE:
{response}

Return JSON with the integer score of each criterion and a short justification (max 60 words)
that names what was missing, wrong or extra."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        **{name: {"type": "integer"} for name in RUBRIC},
        "justification": {"type": "string"},
    },
    "required": [*RUBRIC, "justification"],
}


def parse_verdict(text: str) -> dict:
    """Validate the judge JSON; the total score is computed here, not trusted from the model."""
    data = json.loads(text)
    criteria = {}
    for name, max_points in RUBRIC.items():
        value = data.get(name)
        if not isinstance(value, int) or not 0 <= value <= max_points:
            raise ValueError(f"Invalid '{name}' score from judge: {value!r}")
        criteria[name] = value
    justification = data.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        raise ValueError("Judge returned no justification")
    return {
        "score": sum(criteria.values()),
        "criteria": criteria,
        "justification": justification.strip(),
    }


def judge_response(client, question: str, expected: str, response: str, model: str = JUDGE_MODEL) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=question,
        expected=expected,
        response=response,
        word_count=len(response.split()),
    )
    result = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
        ),
    )
    if not result.text:
        raise RuntimeError("The judge returned no output.")
    verdict = parse_verdict(result.text)
    usage = token_usage(result)
    verdict["tokens"] = sum(v for v in usage.values() if v) or None
    return verdict
