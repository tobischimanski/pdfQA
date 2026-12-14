"""Offline tests for judge.py (no key, no network): python experiments/test_judge.py

The full prepare -> submit -> fetch -> report cycle runs against a fake OpenAI client."""
import ast
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import judge  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def response(text="4", logprob=math.log(0.8)):
    return {"model": "gpt-6-luna", "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            "choices": [{"message": {"content": text},
                         "logprobs": {"content": [{"token": text, "logprob": logprob,
                                                   "top_logprobs": [{"token": text, "logprob": logprob}]}]}}]}


class FakeClient:
    def __init__(self):
        self.uploads = {}
        self.files = SimpleNamespace(create=self._upload, content=self._content)
        self.batches = SimpleNamespace(create=self._create, retrieve=self._retrieve)

    def _upload(self, file, purpose):
        fid = f"file{len(self.uploads)}"
        self.uploads[fid] = [json.loads(x) for x in file.read().decode("utf-8").splitlines()]
        return SimpleNamespace(id=fid)

    def _create(self, input_file_id, endpoint, completion_window):
        return SimpleNamespace(id="batch_" + input_file_id)

    def _retrieve(self, batch_id):
        return SimpleNamespace(status="completed", output_file_id=batch_id.removeprefix("batch_"))

    def _content(self, fid):
        lines = [{"custom_id": r["custom_id"], "response": {"status_code": 200, "body": response()}}
                 for r in self.uploads[fid]]
        return SimpleNamespace(text="\n".join(json.dumps(x) for x in lines))


class PromptTests(unittest.TestCase):
    def test_prompt_is_identical_to_the_repo(self):
        tree = ast.parse((ROOT / "syn-pdfQA" / "04_Difficulty_Filter.py").read_text(encoding="utf-8"))
        repo = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "g_eval_prompt")
        self.assertEqual(judge.G_EVAL_PROMPT, repo)

    def test_braces_in_answers_are_safe(self):
        body = judge.request_body("q {x}", "gold {0}", "pred {Question}")
        self.assertIn("pred {Question}", body["messages"][0]["content"])
        self.assertEqual((body["temperature"], body["reasoning_effort"]), (0, "none"))


class ParseTests(unittest.TestCase):
    def test_weighted_score(self):
        r = judge.parse_response(response("4"))
        self.assertEqual(r["score"], 4)
        self.assertAlmostEqual(r["geval_weighted"], 3.2)

    def test_non_bare_output_is_invalid(self):
        for text in ("", "6", "45", "Correctness: 4 or 5", "The score is 4"):
            self.assertIsNone(judge.parse_response(response(text))["score"], text)

    def test_echoed_form_line_uses_the_digit_token_probability(self):
        body = response("- Correctness: 4")
        body["choices"][0]["logprobs"]["content"] = [
            {"token": t, "logprob": math.log(p), "top_logprobs": []}
            for t, p in (("-", 0.1), (" Correct", 1.0), ("ness", 1.0), (":", 1.0), (" ", 1.0), ("4", 0.5))]
        r = judge.parse_response(body)
        self.assertEqual(r["score"], 4)
        self.assertAlmostEqual(r["geval_weighted"], 2.0)


class CycleTests(unittest.TestCase):
    def test_prepare_submit_fetch_report(self):
        with tempfile.TemporaryDirectory() as d:
            in_dir, out_dir = Path(d) / "in", Path(d) / "out"
            out_dir.mkdir()
            base = {"dataset": "ds.csv", "answer_type": "word-answer", "file_name": "f", "question": "q", "gold": "g"}
            for m in ("a", "b"):
                judge.append_jsonl(in_dir / f"{m}__ds__whole.jsonl", [
                    {**base, "model": m, "row_id": 0, "prediction": "p", "error": None},
                    {**base, "model": m, "row_id": 1, "prediction": "" if m == "a" else "p", "error": None},
                    {**base, "model": m, "row_id": 2, "prediction": "", "error": "prompt_too_long"}])
            args = Namespace(in_dir=in_dir, out_dir=out_dir, key_file=Path(d) / "none.env",
                             batch_size=5000, max_batches=None, pattern="*__whole.jsonl")
            client = FakeClient()
            original, judge.make_client = judge.make_client, lambda _: client
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    judge.cmd_prepare(args)
                    judge.cmd_submit(args)
                    judge.cmd_prepare(args)   # while in flight: nothing may be sent twice
                    judge.cmd_submit(args)
                    judge.cmd_fetch(args)
                    judge.cmd_prepare(args)   # all scored: nothing left
                    judge.cmd_submit(args)
                    judge.cmd_report(args)
            finally:
                judge.make_client = original
            sent = [r["custom_id"] for reqs in client.uploads.values() for r in reqs]
            self.assertEqual(sorted(sent), ["a|ds.csv|0", "b|ds.csv|0", "b|ds.csv|1"])
            scores = judge.load_scores(out_dir)
            self.assertEqual(len(scores), 4)
            self.assertEqual(scores["a|ds.csv|1"]["score"], 1)  # empty prediction
            self.assertTrue((out_dir / "summary_shared_rows.csv").exists())


class RealReportTests(unittest.TestCase):
    def test_paper_table_on_shared_rows_with_no_answer_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            in_dir, out_dir = Path(d) / "in", Path(d) / "out"
            out_dir.mkdir()
            base = {"dataset": "real-pdfQA", "answer_type": "", "file_name": "f", "question": "q", "gold": "g"}
            for m in ("gpt-oss-20b", "gemma3-27b"):
                judge.append_jsonl(in_dir / f"{m}__real-pdfQA.jsonl", [
                    {**base, "model": m, "row_id": i, "subset": s, "prediction": "p",
                     "error": "no_answer" if (m, i) == ("gemma3-27b", 2) else None}
                    for i, s in enumerate(["Tat-QA", "FinQA", "FinQA"])])
            judge.append_jsonl(out_dir / "scores.jsonl", [
                {"key": f"{m}|real-pdfQA|{i}", "score": sc, "geval_weighted": float(sc)}
                for m, scores in (("gpt-oss-20b", [5, 3, 1]), ("gemma3-27b", [4, 2])) for i, sc in enumerate(scores)])
            args = Namespace(in_dir=in_dir, out_dir=out_dir, pattern="*__real-pdfQA.jsonl")
            with contextlib.redirect_stdout(io.StringIO()):
                judge.cmd_report(args)
            import pandas as pd
            t = pd.read_csv(out_dir / "paper_table_shared_rows.csv")
            self.assertEqual(list(t["row"]), ["overall", "FinQA", "Tat-QA"])  # paper order
            self.assertEqual(list(t.columns[2:]), ["gpt-oss-20b", "gemma3-27b"])
            self.assertEqual(list(t["n_questions"]), [2, 1, 1])  # row 2 is not shared
            self.assertEqual(list(t["gpt-oss-20b"]), [4.0, 3.0, 5.0])
            self.assertEqual(list(t["gemma3-27b"]), [3.0, 2.0, 4.0])


class LiveRunTests(unittest.TestCase):
    def test_parallel_run_saves_retries_and_never_resends(self):
        with tempfile.TemporaryDirectory() as d:
            in_dir, out_dir = Path(d) / "in", Path(d) / "out"
            out_dir.mkdir()
            judge.append_jsonl(in_dir / "a__ds__whole.jsonl", [
                {"model": "a", "dataset": "ds.csv", "row_id": i, "question": f"qid{i}.", "gold": "g",
                 "prediction": "" if i == 0 else "p", "error": None} for i in range(120)])
            sent, fail_once = [], ["qid7."]

            def create(**body):
                text = body["messages"][0]["content"]
                if fail_once and fail_once[0] in text:
                    fail_once.pop()
                    raise RuntimeError("boom")
                sent.append(text)
                return SimpleNamespace(model_dump=lambda: response())

            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            args = Namespace(in_dir=in_dir, out_dir=out_dir, key_file=Path(d) / "none.env",
                             concurrency=50, limit=None, pattern="*__whole.jsonl")
            original, judge.make_client = judge.make_client, lambda _: client
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    judge.cmd_run(args)
                    self.assertEqual(len(judge.load_scores(out_dir)), 119)  # 1 empty + 118 sent, 1 failed
                    judge.cmd_run(args)  # retries only the failed row
                    judge.cmd_run(args)  # nothing left
            finally:
                judge.make_client = original
            self.assertEqual(len(judge.load_scores(out_dir)), 120)
            self.assertEqual((len(sent), len(set(sent))), (119, 119))


if __name__ == "__main__":
    unittest.main()
