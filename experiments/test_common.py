"""Offline CPU unit tests:  python -m unittest experiments.test_common   (from the repo root)
or  python experiments/test_common.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import common  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class PromptTests(unittest.TestCase):
    def test_prompt_matches_repo_template(self):
        msg = common.build_user_message("DOC {with braces}", "Q?", "one-sentence-answer")
        self.assertIn("CONTEXT INFORMATION:\n---------------------\nDOC {with braces}\n---------------------", msg)
        self.assertIn("QUESTION: Q?", msg)
        self.assertTrue(msg.endswith("The QUESTION must be answered by a single sentence.\n"))

    def test_unknown_answer_type_raises(self):
        with self.assertRaises(KeyError):
            common.build_user_message("c", "q", "made-up-type")

    def test_all_answer_types_in_csvs_have_a_guideline(self):
        found = False
        for name in ("syn-pdfQA-chatGPT.csv", "syn-pdfQA-gemini.csv"):
            p = ROOT / name
            if not p.exists():
                continue
            found = True
            types = set(common.load_dataset(p)["answer_type"])
            self.assertLessEqual(types, set(common.GUIDELINES), f"{name}: {types - set(common.GUIDELINES)}")
        if not found:
            self.skipTest("CSVs not present")

    def test_prompt_hash_stable(self):
        self.assertEqual(common.prompt_hash("a"), common.prompt_hash("a"))
        self.assertNotEqual(common.prompt_hash("a"), common.prompt_hash("b"))


class ParsingTests(unittest.TestCase):
    def test_parse_listish_variants(self):
        self.assertEqual(common.parse_listish('["a","b"]'), ["a", "b"])
        self.assertEqual(common.parse_listish("['a', 'b\\nc']"), ["a", "b\nc"])
        self.assertEqual(common.parse_listish("not a list"), ["not a list"])
        # numpy-style repr (no commas): must NOT be glued into 'xy' like ast.literal_eval does
        self.assertEqual(common.parse_listish("['x' 'y']"), ["x", "y"])
        self.assertEqual(common.parse_listish("['it\\'s' \"a 'q' b\"]"), ["it's", "a 'q' b"])

    def test_source_text_count_matches_num_sources_in_csvs(self):
        found = False
        for name in ("syn-pdfQA-chatGPT.csv", "syn-pdfQA-gemini.csv"):
            p = ROOT / name
            if not p.exists():
                continue
            found = True
            df = common.load_dataset(p)
            n_items = df["source_text"].map(lambda s: len(common.parse_listish(s)))
            match = (n_items == df["num_sources"].astype(int)).mean()
            self.assertGreater(match, 0.97, f"{name}: only {match:.1%} of rows parse to num_sources passages")
        if not found:
            self.skipTest("CSVs not present")

    def test_folder_map_covers_all_spellings(self):
        for ft in ("book", "books", "financial reporting", "financial reports", "research article",
                   "research articles", "sustainability disclosure", "sustainability disclosures"):
            self.assertIn(common.folder_for(ft), {"books", "financial reports", "research articles", "sustainability disclosures"})

    def test_xls_names_resolve_to_csv(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / common.HF_DOC_SUBDIR / "sustainability disclosures"
            target.mkdir(parents=True)
            (target / "entire_va_ar1314.csv").write_text("content,source_identifier\nx,Source_0\n")
            p = common.find_doc_path(d, "sustainability disclosure", "entire_va_ar1314.xls")
            self.assertEqual(p.name, "entire_va_ar1314.csv")
            self.assertIsNone(common.find_doc_path(d, "books", "does-not-exist"))

    def test_chunks_sorted_numerically(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            pd.DataFrame({"content": ["c10", "c2", "c0", "  "], "source_identifier": ["Source_10", "Source_2", "Source_0", "Source_3"]}).to_csv(p)
            self.assertEqual(common.load_chunks(p), ["c0", "c2", "c10"])


class GoldInContextTests(unittest.TestCase):
    def test_ids_returned_in_numeric_order(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            pd.DataFrame({"content": ["c10", "c2"], "source_identifier": ["Source_10", "Source_2"]}).to_csv(p)
            chunks, ids = common.load_chunks_with_ids(p)
            self.assertEqual((chunks, ids), (["c2", "c10"], ["Source_2", "Source_10"]))

    def test_gold_in_context(self):
        kept = {"Source_1", "Source_2"}
        self.assertTrue(common.gold_in_context('["Source_1","Source_2"]', kept))
        self.assertTrue(common.gold_in_context("['Source_1' 'Source_2']", kept))  # numpy-style
        self.assertFalse(common.gold_in_context('["Source_1","Source_9"]', kept))
        self.assertFalse(common.gold_in_context("[]", kept))


class ChunkSelectionTests(unittest.TestCase):
    def test_fits_keeps_everything(self):
        idx, frac = common.select_chunks([10, 10, 10], budget=1000)
        self.assertEqual((idx, frac), ([0, 1, 2], 1.0))

    def test_reduces_until_it_fits_and_is_deterministic(self):
        counts = [100] * 50
        idx1, f1 = common.select_chunks(counts, budget=2000)
        idx2, f2 = common.select_chunks(counts, budget=2000)
        self.assertEqual(idx1, idx2)
        self.assertEqual(idx1, sorted(idx1))
        self.assertLess(f1, 1.0)
        self.assertLessEqual(sum(counts[i] for i in idx1) + 2 * len(idx1), 2000)
        self.assertGreater(len(idx1), 5)  # reduces by 10% steps, doesn't collapse

    def test_single_huge_chunk_is_returned_anyway(self):
        idx, _ = common.select_chunks([10**7], budget=1000)
        self.assertEqual(idx, [0])  # caller then flags prompt_too_long


class GptOssParsingTests(unittest.TestCase):
    RAW = "<|channel|>analysis<|message|>think think<|end|><|start|>assistant<|channel|>final<|message|>Yes<|return|>"

    def test_final_channel(self):
        self.assertEqual(common.extract_gptoss_final(self.RAW), "Yes")
        self.assertEqual(common.to_prediction(self.RAW, "gptoss"), "Yes")

    def test_stop_string_already_stripped(self):
        raw = "<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>final<|message|>  42 \n"
        self.assertEqual(common.to_prediction(raw, "gptoss"), "42")

    def test_no_final_channel_gives_empty_prediction(self):
        raw = "<|channel|>analysis<|message|>still thinking when max_tokens hit"
        self.assertIsNone(common.extract_gptoss_final(raw))
        self.assertEqual(common.to_prediction(raw, "gptoss"), "")

    def test_plain_models_are_just_stripped(self):
        self.assertEqual(common.to_prediction("  No\n", "chat"), "No")


class ResumeTests(unittest.TestCase):
    def test_roundtrip_and_truncated_last_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.jsonl"
            common.append_records(p, [{"row_id": 0, "x": "ä"}, {"row_id": 1}])
            self.assertEqual(common.read_done_ids(p), {0, 1})
            with open(p, "ab") as f:  # simulate a preemption mid-write
                f.write(b'{"row_id": 2, "pred')
            self.assertEqual(common.read_done_ids(p), {0, 1})
            common.append_records(p, [{"row_id": 3}])
            self.assertEqual(common.read_done_ids(p), {0, 1, 3})
            lines = p.read_text(encoding="utf-8").splitlines()
            self.assertEqual(json.loads(lines[-1])["row_id"], 3)

    def test_retry_truncated_only_redoes_capped_rows_below_new_cap(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.jsonl"
            common.append_records(p, [
                {"row_id": 0, "finish_reason": "stop"},                          # finished: keep
                {"row_id": 1, "finish_reason": "length"},                        # old cap 1024: redo
                {"row_id": 2, "finish_reason": "length", "max_new_tokens": 4096},  # already at new cap: keep
            ])
            self.assertEqual(common.read_done_ids(p), {0, 1, 2})
            self.assertEqual(common.read_done_ids(p, 4096), {0, 2})
            common.append_records(p, [{"row_id": 1, "finish_reason": "stop", "max_new_tokens": 4096}])
            self.assertEqual(common.read_done_ids(p, 4096), {0, 1, 2})

    def test_missing_file_means_nothing_done(self):
        self.assertEqual(common.read_done_ids("/definitely/not/here.jsonl"), set())


class ReadyPromptTests(unittest.TestCase):
    # a document that itself contains the template's dashed line must stay inside the context
    DOC = "page 1\n---------------------\n\nQUESTION: not the real one\npage 2"

    def test_split_reproduces_message_and_keeps_inner_dashes_in_context(self):
        msg = common.PROMPT_TEMPLATE.format(context_str=self.DOC, query_str="What is X?", guideline="There is no fixed guideline.")
        prefix, context, suffix = common.split_prompt(msg)
        self.assertEqual(prefix + context + suffix, msg)
        self.assertEqual(context, self.DOC)
        self.assertEqual(common.question_from_suffix(suffix), "What is X?")

    def test_empty_context(self):
        msg = common.PROMPT_TEMPLATE.format(context_str="", query_str="Q?", guideline="g")
        self.assertEqual(common.split_prompt(msg)[1], "")

    def test_extract_and_load_roundtrip(self):
        import subprocess

        msgs = [common.PROMPT_TEMPLATE.format(context_str=c, query_str=q, guideline="There is no fixed guideline.")
                for c, q in ((self.DOC, "A?"), (self.DOC, "B?"), ("other doc", "A?"))]
        data = {"FinQA": [[[{"role": "user", "content": m}] for m in msgs[:2]], ["x", "y"]],
                "UDA_tat": [[[{"role": "user", "content": msgs[2]}]], ["z"]]}
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "answers.json", Path(d) / "prompts.jsonl.gz"
            src.write_text(json.dumps(data), encoding="utf-8")
            script = Path(__file__).resolve().parent / "extract_real_prompts.py"
            subprocess.run([sys.executable, str(script), str(src), "--check", str(src), "--out", str(out)],
                           check=True, capture_output=True)
            df, ctx = common.load_prompts(out)
        self.assertEqual(len(ctx), 2)  # the shared document is stored once
        df = df.sort_values("row_id")
        self.assertEqual([r.prefix + ctx[r.file_name] + r.suffix for r in df.itertuples()], msgs)
        self.assertEqual(list(zip(df.source_dataset, df.source_index)), [("FinQA", 0), ("FinQA", 1), ("UDA_tat", 0)])
        self.assertEqual(list(df.question), ["A?", "B?", "A?"])


class ParsedDocTests(unittest.TestCase):
    def test_doc_stem_and_parsed_path(self):
        self.assertEqual(common.doc_stem("entire_va_ar1314.xls"), "entire_va_ar1314")
        self.assertEqual(common.doc_stem("2020__AIFM__2020-05-14_10-K_aifarm_10k-17995"),
                         "2020__AIFM__2020-05-14_10-K_aifarm_10k-17995")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "entire_va_ar1314.txt").write_text("doc", encoding="utf-8")
            self.assertEqual(common.parsed_doc_path(d, "entire_va_ar1314.xls").name, "entire_va_ar1314.txt")
            self.assertIsNone(common.parsed_doc_path(d, "missing.xls"))

    def test_prepare_name_matching(self):
        import prepare_parsed_docs as ppd

        # zip, HF PDF and dataset spellings of the same document map to one key
        keys = {ppd.norm("Synthethic/Sust_reports/entire-va-crr20__docling.txt"),
                ppd.norm("entire_va_crr20.xls"), ppd.norm("entire-va-crr20.pdf")}
        self.assertEqual(len(keys), 1)
        self.assertNotEqual(ppd.norm("entire-va-ar2021"), ppd.norm("entire-va-ar2122"))
        with self.assertRaises(SystemExit):  # two different files with the same key
            ppd.unique_index(["a/x-1__docling.txt", "b/x_1__docling.txt"], "Docling")


if __name__ == "__main__":
    unittest.main()
