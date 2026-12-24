"""CPU-only orchestration tests; real worker tests run when torch is installed."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io

from fish.bench import build_cases, main, read_json, summarize, write_json, launch


def fake_result(speed, loss=2.5):
    return dict(status="ok", tokens_per_second=speed, val_loss=loss,
                peak_allocated_gib=0.75, peak_reserved_gib=1.0,
                first_step_seconds=0.3, warmup_seconds=0.8,
                process_seconds=5.0)


class BenchTests(unittest.TestCase):
    def test_cases_keep_total_batch_and_controls(self):
        cases = build_cases(16, 4)
        self.assertEqual(len(cases), 11)
        self.assertTrue(all(c.effective_batch == 64 for c in cases))
        parents = {c.name: c.parent for c in cases}
        self.assertEqual(parents["async_steps"], "async_loss")
        self.assertEqual(parents["microbatch_64"], "async_steps")
        self.assertTrue(all(c.parent is None or c.parent in parents for c in cases))
        self.assertEqual(len({c.name for c in cases}), len(cases))

    def test_case_builder_arbitrary_config(self):
        for b, a in [(1, 1), (3, 5), (8, 3), (2, 1)]:
            cases = build_cases(b, a)
            self.assertTrue(all(c.effective_batch == b * a for c in cases))
        with self.assertRaises(ValueError):
            build_cases(0, 2)

    def test_report_paired_repeats_and_failures(self):
        manifest = {"cases": [{"name": "baseline", "parent": None},
                              {"name": "fast", "parent": "baseline"},
                              {"name": "oom", "parent": "baseline"}],
                    "repeats": 2}
        results = [
            dict(fake_result(100), name="baseline", repeat=0),
            dict(fake_result(200), name="baseline", repeat=1),
            dict(fake_result(150, 2.54), name="fast", repeat=0),
            dict(name="fast", repeat=1, status="timeout"),
            dict(name="oom", repeat=0, status="oom")]
        rows = {r["name"]: r for r in summarize(manifest, results)}
        self.assertAlmostEqual(rows["fast"]["speedup"], 1.5)
        self.assertEqual(rows["fast"]["paired_baseline_repeats"], 1)
        self.assertAlmostEqual(rows["fast"]["max_abs_val_delta"], 0.04)
        self.assertEqual(rows["oom"]["completed"], 0)
        self.assertIsNone(rows["oom"]["tokens_per_second"])

    def test_orchestrator_continues_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            data = d / "data"
            data.mkdir()
            for n in ("train.bin", "val.bin"):
                (data / n).write_bytes(b"ABCD")
            write_json(data / "meta.json", {"vocab_size": 256})
            cfg = d / "config.json"
            write_json(cfg, {"data": str(data), "batch_size": 16, "grad_accum": 4})
            out = d / "run"
            def fake_launch(req_path, log, timeout, compile_cache):
                req = read_json(req_path)
                log.write_text("mock subprocess")
                if req["case"]["name"] == "async_loss":
                    return "timeout", None, 5.
                write_json(req["result"], fake_result(100))
                return "exited", 0, 5.
            with patch("fish.bench.launch", side_effect=fake_launch), \
                 patch("fish.bench.capture", return_value=None), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = main(["--config", str(cfg), "--out", str(out), "--cases", "async_steps",
                           "--repeats", "1", "--steps", "2", "--warmup", "1"])
            self.assertEqual(rc, 0)
            report = read_json(out / "report.json")
            self.assertEqual(len(report["runs"]), 3)  # control chain included
            self.assertEqual({r["status"] for r in report["runs"]}, {"ok", "timeout"})
            self.assertTrue((out / "report.md").exists())
            self.assertEqual(len(report["manifest"]["dataset_hashes"]), 3)

    def test_dry_run_without_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cfg = d / "config.json"
            write_json(cfg, {"data": "nonexistent", "batch_size": 16, "grad_accum": 4})
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                rc = main(["--config", str(cfg), "--no-compile", "--dry-run"])
            self.assertEqual(rc, 0)
            plan = json.loads(output.getvalue())
            self.assertEqual(len(plan["cases"]), 9)
            self.assertEqual(len(plan["order"]), 18)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_real_worker_cpu(self):
        import numpy as np
        import torch
        from dataclasses import asdict
        from fish.bench_worker import run
        from fish.train import TokenStream
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for n in ("train.bin", "val.bin"):
                np.tile(np.arange(64, dtype=np.uint16), 32).tofile(d / n)
            write_json(d / "meta.json", {"vocab_size": 64})
            cfg = {"data": str(d), "dim": 32, "n_heads": 4, "n_prefix": 0,
                   "n_core": 1, "n_suffix": 0, "batch_size": 2, "grad_accum": 2,
                   "block_size": 16, "eval_batches": 2, "dropout": 0.0}
            results = []
            for case in build_cases(2, 2)[:3]:
                result = run(dict(case=asdict(case), config=cfg, device="cpu",
                                  warmup=1, steps=2, window=1, gpu_data_max_mib=1))
                self.assertEqual(result["timed_tokens"], 128)
                self.assertEqual(result["total_training_tokens"], 192)
                self.assertGreater(result["tokens_per_second"], 0)
                self.assertEqual(len(result["windows"]), 2)
                results.append(result)
            for result in results[1:]:
                self.assertAlmostEqual(result["val_loss"], results[0]["val_loss"], places=5)
            # CPU offset sampling must be invariant to microbatch grouping.
            stream = TokenStream(d, 16)
            g = torch.Generator().manual_seed(7)
            x0, y0 = stream.sample("train", 4, "cpu", g)
            g.manual_seed(7)
            a, b = stream.sample("train", 2, "cpu", g)
            c, e = stream.sample("train", 2, "cpu", g)
            torch.testing.assert_close(x0, torch.cat([a, c]))
            torch.testing.assert_close(y0, torch.cat([b, e]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_resident_data_matches_cpu(self):
        import numpy as np
        import torch
        from fish.bench_worker import ResidentSampler
        from fish.train import TokenStream
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for n in ("train.bin", "val.bin"):
                np.arange(256, dtype=np.uint16).tofile(d / n)
            write_json(d / "meta.json", {"vocab_size": 256})
            stream = TokenStream(d, 16)
            resident = ResidentSampler(stream, "cuda", 1)
            a, b = stream.sample("train", 4, "cpu", torch.Generator().manual_seed(77))
            x, y = resident.sample(4, torch.Generator().manual_seed(77))
            torch.testing.assert_close(a, x.cpu())
            torch.testing.assert_close(b, y.cpu())


if __name__ == "__main__":
    unittest.main()
