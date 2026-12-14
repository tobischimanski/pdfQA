"""Offline tests for prepare_real_judge.py (no network):  python experiments/test_prepare_real_judge.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import common  # noqa: E402
import prepare_real_judge as prj  # noqa: E402

GUIDE = "There is no fixed guideline."
DOCS = {("FinQA", "A_2019"): "report A\n---------------------\n\nQUESTION: inner dashes stay in the document",
        ("FinQA", "B_2019"): "report B\r\nwindows line ends",  # read_text() turns \r\n into \n
        ("Tat-QA", "c_2019"): "report C"}


def message(doc, question):
    return common.PROMPT_TEMPLATE.format(context_str=doc.replace("\r\n", "\n"), query_str=question, guideline=GUIDE)


class Fixture:
    """Old-format answer file + prompts file + gold parquet + parsed gold documents."""

    def __init__(self, d: Path):
        self.dir = d
        # FinQA: "dup?" is asked twice about A with different gold answers; "generic?" about A and B
        self.asked = {"FinQA": [("A_2019", "dup?"), ("A_2019", "dup?"), ("B_2019", "generic?"), ("A_2019", "generic?")],
                      "UDA_tat": [("c_2019", "only?")]}
        self.old = d / "answers.json"
        self.old.write_text(json.dumps({
            ds: [[[{"role": "user", "content": message(DOCS[(prj.SUBSET[ds], f)], q)}] for f, q in items],
                 [f"ans {ds} {i}" if i else "" for i in range(len(items))]]
            for ds, items in self.asked.items()}), encoding="utf-8")
        self.prompts_path = d / "prompts.jsonl.gz"
        subprocess.run([sys.executable, str(Path(prj.__file__).with_name("extract_real_prompts.py")), str(self.old),
                        "--out", str(self.prompts_path)], check=True, capture_output=True)
        self.prompts, self.contexts = common.load_prompts(self.prompts_path)
        self.gold = pd.DataFrame(
            [("FinQA", "B_2019", "generic?", "gB"), ("FinQA", "A_2019", "dup?", "first"), ("FinQA", "A_2019", "x?", "-"),
             ("FinQA", "A_2019", "generic?", "gA"), ("FinQA", "A_2019", "dup?", "second"),
             ("Tat-QA", "c_2019", "only?", "gC"), ("Tat-QA", "c_2019", "unused?", "-")],
            columns=["dataset", "file_name", "question", "answer"])
        self.docs = d / "docs"
        for (subset, name), text in DOCS.items():
            p = prj.doc_path(self.docs, subset, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(text.encode("utf-8"))


class AlignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.f = Fixture(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def aligned(self):
        return prj.align_gold(self.f.prompts, self.f.contexts, self.f.gold, self.f.docs)

    def test_gold_follows_the_document_and_duplicates_pair_in_file_order(self):
        a = self.aligned()
        got = {(r.source_dataset, r.source_index): (r.file_name, r.gold) for r in a.itertuples()}
        self.assertEqual(got, {("FinQA", 0): ("A_2019", "first"), ("FinQA", 1): ("A_2019", "second"),
                               ("FinQA", 2): ("B_2019", "gB"), ("FinQA", 3): ("A_2019", "gA"),
                               ("UDA_tat", 0): ("c_2019", "gC")})
        self.assertEqual(set(a["subset"]), {"FinQA", "Tat-QA"})

    def test_document_without_identical_gold_file_stops(self):
        prj.doc_path(self.f.docs, "FinQA", "B_2019").write_text("report B, other parse", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.aligned()

    def test_question_missing_from_the_gold_file_stops(self):
        gold = self.f.gold[self.f.gold["answer"] != "gA"]
        with self.assertRaises(SystemExit):
            prj.align_gold(self.f.prompts, self.f.contexts, gold, self.f.docs)

    def test_old_run_and_records(self):
        answers = prj.load_old_run(self.f.old, "gemma3-27b", self.f.prompts, self.f.contexts)
        a = self.aligned()
        recs, counts = prj.build_records("gemma3-27b", answers, a, empty_is_not_answered=True)
        self.assertEqual(counts, {"empty": 2, "no_answer": 2})
        self.assertEqual([r["error"] for r in recs], ["no_answer", None, None, None, "no_answer"])
        recs, counts = prj.build_records("qwen3-next", answers, a, empty_is_not_answered=False)
        self.assertEqual(counts, {"empty": 2})
        self.assertEqual(recs[1]["prediction"], "ans FinQA 1")
        self.assertEqual({r["dataset"] for r in recs}, {"real-pdfQA"})

    def test_old_run_with_a_changed_prompt_or_cut_file_stops(self):
        data = json.loads(self.f.old.read_text(encoding="utf-8"))
        data["FinQA"][0][2][0]["content"] += " "
        changed = self.f.dir / "changed.json"
        changed.write_text(json.dumps(data), encoding="utf-8")
        cut = self.f.dir / "cut.json"
        cut.write_text(self.f.old.read_text(encoding="utf-8")[:-50], encoding="utf-8")
        for path in (changed, cut):
            with self.assertRaises(SystemExit):
                prj.load_old_run(path, "m", self.f.prompts, self.f.contexts)

    def test_new_run_must_cover_every_row(self):
        path = self.f.dir / "new.jsonl"
        recs = [{"model": "gpt-oss-20b", "row_id": r.row_id, "question": r.question, "prediction": "p", "error": None}
                for r in self.f.prompts.itertuples()]
        path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        self.assertEqual(len(prj.load_new_run(path, "gpt-oss-20b", self.f.prompts)), 5)
        path.write_text("".join(json.dumps(r) + "\n" for r in recs[:-1]), encoding="utf-8")
        with self.assertRaises(SystemExit):
            prj.load_new_run(path, "gpt-oss-20b", self.f.prompts)


if __name__ == "__main__":
    unittest.main()
