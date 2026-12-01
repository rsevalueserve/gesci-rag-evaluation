"""Evaluation pipeline: run every question of the evaluation set through the RAG.

    python -m rag.evaluate --run-name baseline
    python -m rag.evaluate --run-name k8 --top-k 8 --limit 5
    python -m rag.evaluate --run-name baseline --skip-judge

The original Excel is never modified; results go to results/<run-name>.xlsx.
Re-running the same run name resumes: rows that already have a response are skipped.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
from google import genai
from pinecone import Pinecone

from rag import config
from rag.ask_question import answer_with_evidence
from rag.judge import RUBRIC, judge_response

EVAL_PATH = config.DATA_DIR / "Gesci_RAG_Evaluation.xlsx"
RESULTS_DIR = config.ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "summary.csv"

RESPONSE_COL = "RAG Response"
SCORE_COL = "LLM Judge score"
JUSTIFICATION_COL = "LLM Judge justification"
EXTRA_COLS = ["Retrieved Pages", "Latency (s)", "Word Count", "Input Tokens", "Output Tokens", "RAG Status"]
JUDGE_COLS = [*RUBRIC, "Judge Tokens", "Judge Status"]
RESULT_COLS = [RESPONSE_COL, SCORE_COL, JUSTIFICATION_COL, *EXTRA_COLS, *JUDGE_COLS]


def load_eval_set(path=EVAL_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    required = ["S.No", "Question", "Expected Answer", RESPONSE_COL, SCORE_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Evaluation file is missing columns: {missing}")
    if df["S.No"].duplicated().any():
        raise ValueError("Evaluation file has duplicated S.No values")
    df[RESPONSE_COL] = df[RESPONSE_COL].astype("object")
    df[SCORE_COL] = df[SCORE_COL].astype("object")
    # column F: justification right after the score (column E)
    df.insert(df.columns.get_loc(SCORE_COL) + 1, JUSTIFICATION_COL, pd.Series([None] * len(df), dtype="object"))
    for col in [*EXTRA_COLS, *JUDGE_COLS]:
        df[col] = pd.Series([None] * len(df), dtype="object")
    return df


def _run_parallel(tasks: dict, fn, workers: int):
    """Run fn(*args) for each {row_index: args}; yield (row_index, result, error, seconds)."""

    def timed(args):
        start = time.perf_counter()
        try:
            return fn(*args), None, time.perf_counter() - start
        except Exception as exc:  # recorded per row, the run continues
            return None, exc, time.perf_counter() - start

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(timed, args): i for i, args in tasks.items()}
        for future in as_completed(futures):
            yield futures[future], *future.result()


def generate_responses(df: pd.DataFrame, answer_fn, limit: int | None = None, workers: int = 1) -> pd.DataFrame:
    """Fill RAG Response (column D) plus evidence and latency for each question.

    answer_fn(question) -> {"answer": str, "chunks": [{"page_start", "page_end", ...}]}
    """
    tasks = {}
    for i, row in df.iterrows():
        if limit is not None and len(tasks) >= limit:
            break
        if row["RAG Status"] == "ok":
            continue
        question = row["Question"]
        if not isinstance(question, str) or not question.strip():
            df.at[i, "RAG Status"] = "error: empty question"
            continue
        tasks[i] = (question,)

    for i, result, error, seconds in _run_parallel(tasks, answer_fn, workers):
        sno = df.at[i, "S.No"]
        df.at[i, "Latency (s)"] = round(seconds, 2)
        if error is not None:
            df.at[i, "RAG Status"] = f"error: {error}"
            print(f"[{sno}] ERROR {error}")
            continue
        answer = result["answer"].strip()
        df.at[i, RESPONSE_COL] = answer
        df.at[i, "Retrieved Pages"] = ", ".join(
            f"{c['page_start']}-{c['page_end']}" for c in result["chunks"]
        )
        df.at[i, "Word Count"] = len(answer.split())
        usage = result.get("usage") or {}
        df.at[i, "Input Tokens"] = usage.get("input_tokens")
        df.at[i, "Output Tokens"] = usage.get("output_tokens")
        df.at[i, "RAG Status"] = "ok"
        print(f"[{sno}] ok ({len(answer.split())} words, {seconds:.1f}s)")
    return df


def judge_responses(df: pd.DataFrame, judge_fn, limit: int | None = None, workers: int = 1) -> pd.DataFrame:
    """Fill LLM Judge score (E) and justification (F) for rows with a RAG response.

    judge_fn(question, expected, response) -> {"score", "criteria", "justification"}
    A judge failure is recorded as an error, never as a score of 0.
    """
    tasks = {}
    for i, row in df.iterrows():
        if limit is not None and len(tasks) >= limit:
            break
        if row["RAG Status"] != "ok" or row["Judge Status"] == "ok":
            continue
        tasks[i] = (row["Question"], row["Expected Answer"], row[RESPONSE_COL])

    for i, verdict, error, _ in _run_parallel(tasks, judge_fn, workers):
        sno = df.at[i, "S.No"]
        if error is not None:
            df.at[i, "Judge Status"] = f"error: {error}"
            print(f"[{sno}] JUDGE ERROR {error}")
            continue
        df.at[i, SCORE_COL] = verdict["score"]
        df.at[i, JUSTIFICATION_COL] = verdict["justification"]
        for name, value in verdict["criteria"].items():
            df.at[i, name] = value
        df.at[i, "Judge Tokens"] = verdict.get("tokens")
        df.at[i, "Judge Status"] = "ok"
        print(f"[{sno}] score {verdict['score']}")
    return df


def summarize(df: pd.DataFrame, run_name: str, settings: dict, timings: dict | None = None) -> dict:
    """One summary row per run. The average only uses rows the judge scored successfully,
    and the counts make partial coverage visible."""
    judged = df[df["Judge Status"] == "ok"]
    answered = df[df["RAG Status"] == "ok"]
    mean = lambda series: round(pd.to_numeric(series).mean(), 2) if series.notna().any() else None
    total = lambda series: int(pd.to_numeric(series).sum()) if series.notna().any() else None
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        **settings,
        "n_questions": len(df),
        "n_answered": len(answered),
        "n_judged": len(judged),
        "n_errors": int(df["RAG Status"].astype(str).str.startswith("error").sum()
                        + df["Judge Status"].astype(str).str.startswith("error").sum()),
        "avg_score": mean(judged[SCORE_COL]),
        **{f"avg_{name}": mean(judged[name]) for name in RUBRIC},
        "avg_latency_s": mean(answered["Latency (s)"]),
        "avg_words": mean(answered["Word Count"]),
        "avg_input_tokens": mean(answered["Input Tokens"]),
        "avg_output_tokens": mean(answered["Output Tokens"]),
        "total_rag_tokens": total(answered["Input Tokens"].fillna(0) + answered["Output Tokens"].fillna(0))
        if answered["Input Tokens"].notna().any() else None,
        "total_judge_tokens": total(judged["Judge Tokens"]),
        **(timings or {}),
    }


def append_summary(row: dict, path=SUMMARY_PATH) -> None:
    """Add a run to the summary; older runs keep empty cells for columns added later."""
    new = pd.DataFrame([row])
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def load_previous(output_path, df: pd.DataFrame) -> pd.DataFrame:
    """Resume a run: copy finished rows (response and, if present, verdict) from a results file."""
    if not output_path.exists():
        return df
    previous = pd.read_excel(output_path).set_index("S.No")
    for i, row in df.iterrows():
        sno = row["S.No"]
        if sno not in previous.index or previous.at[sno, "RAG Status"] != "ok":
            continue
        for col in [RESPONSE_COL, *EXTRA_COLS]:
            if col in previous.columns:
                df.at[i, col] = previous.at[sno, col]
        if "Judge Status" in previous.columns and previous.at[sno, "Judge Status"] == "ok":
            for col in [SCORE_COL, JUSTIFICATION_COL, *JUDGE_COLS]:
                if col in previous.columns:
                    df.at[i, col] = previous.at[sno, col]
    return df


def main():
    parser = argparse.ArgumentParser(description="Run the evaluation set through the RAG.")
    parser.add_argument("--run-name", required=True, help="Name of this run, e.g. baseline")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--namespace", default=config.NAMESPACE)
    parser.add_argument("--limit", type=int, help="Only process this many pending questions")
    parser.add_argument("--judge-model", default=config.JUDGE_MODEL)
    parser.add_argument("--workers", type=int, default=4, help="Parallel API calls")
    parser.add_argument("--skip-judge", action="store_true", help="Only generate RAG responses")
    args = parser.parse_args()

    google_key = os.getenv("GOOGLE_API_KEY")
    pinecone_key = os.getenv("PINECONE_API_KEY")
    if not google_key or not pinecone_key:
        sys.exit("Missing GOOGLE_API_KEY or PINECONE_API_KEY in the environment or .env")

    client = genai.Client(api_key=google_key)
    index = Pinecone(api_key=pinecone_key).Index(config.INDEX_NAME)

    RESULTS_DIR.mkdir(exist_ok=True)
    output_path = RESULTS_DIR / f"{args.run_name}.xlsx"
    df = load_previous(output_path, load_eval_set())

    print(f"Run '{args.run_name}': top_k={args.top_k}, namespace={args.namespace}")
    run_start = time.perf_counter()
    df = generate_responses(
        df,
        lambda q: answer_with_evidence(client, index, q, top_k=args.top_k, namespace=args.namespace),
        limit=args.limit,
        workers=args.workers,
    )
    df.to_excel(output_path, index=False)  # save responses before judging
    generation_s = time.perf_counter() - run_start
    judge_s = 0.0

    if not args.skip_judge:
        print(f"Judging with {args.judge_model}")
        df = judge_responses(
            df,
            lambda q, expected, response: judge_response(client, q, expected, response, model=args.judge_model),
            limit=args.limit,
            workers=args.workers,
        )
        df.to_excel(output_path, index=False)
        judge_s = time.perf_counter() - run_start - generation_s
    total_s = time.perf_counter() - run_start
    print(f"Time: generation {generation_s / 60:.1f} min, judge {judge_s / 60:.1f} min, "
          f"total {total_s / 60:.1f} min (workers={args.workers})")

    ok = (df["RAG Status"] == "ok").sum()
    errors = df["RAG Status"].astype(str).str.startswith("error").sum()
    judged = (df["Judge Status"] == "ok").sum()
    print(f"Saved {output_path} -> {ok} answered, {errors} errors, {judged} judged")

    if args.limit is not None:
        print("Partial run (--limit): not added to summary.csv")
    elif not args.skip_judge:
        settings = {**config.as_dict(), "top_k": args.top_k, "namespace": args.namespace,
                    "judge_model": args.judge_model}
        timings = {"workers": args.workers, "generation_time_s": round(generation_s, 1),
                   "judge_time_s": round(judge_s, 1), "total_time_s": round(total_s, 1)}
        summary = summarize(df, args.run_name, settings, timings)
        append_summary(summary)
        print(f"Average score: {summary['avg_score']} over {summary['n_judged']}/{summary['n_questions']} "
              f"questions -> appended to {SUMMARY_PATH.name}")


if __name__ == "__main__":
    main()
