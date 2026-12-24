"""Exercise the fixed-case benchmark offline. No AX SDK or checkpoint required."""

from collections import Counter
from pathlib import Path
import subprocess
import sys
import unittest

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
sys.path.insert(0, str(RUNTIME))

from audit import route, verify_log
from measure import NAMES, guard, measurement, plan, stats
from telemetry import parse_npu, samples_for


def text_measurement():
    return dict(
        tokens=list(range(64)),
        answer="ok",
        stop="limit",
        chunks=[{"rows": 1024}],
        kv_max=1023,
        past=1087,
        batches=1,
        step_ms=list(range(1, 64)),
        decode=64,
        ttft=410,
        audio=0,
        image=0,
        bitmap=1,
        tokenize=2,
        prefill=400,
        startup=15,
        monotonic_s=30,
    )


class TestReplay(unittest.TestCase):
    def test_group_time_preserves_the_saved_float(self):
        log = (
            "axera prefill: cell=0 rows=1024 width=1024 calls=8 heads=1\n"
            "axera prefill timing: role=prefill_small pack_ms=3.532625 total_ms=410.853500 "
            "groups_ms=53.196125,49.777375,50.820167,51.328250,51.827333,51.188459,49.577542,47.829333\n"
        )
        routes = [(0, 1024, 1024, 8, 1)]
        self.assertEqual(verify_log(log, routes, "exact")[0]["sync_ms"], 405.544584)
        with self.assertRaises(ValueError):
            verify_log(log.replace("heads=1", "heads=256"), routes, "exact")

    def test_one_window_preserves_the_mean(self):
        samples = [dict(at=i, cpu_pct=0.1) for i in range(11)]
        self.assertEqual(samples_for(samples, 0, 10)["cpu_pct"]["avg"], 0.1)

    def test_summary_preserves_the_mean(self):
        data = text_measurement()
        row = measurement("01_0_text", data, data)
        row["system"] = {"cpu_pct": dict(avg=0.1, peak=0.1, seconds=1.0, n=1)}
        summary = stats([row] * 10)["text"]
        self.assertEqual(summary["cpu_pct_avg"], 0.1)
        self.assertEqual(summary["cpu_pct_n"], 10)
        self.assertIsNone(summary["npu_pct_avg"])

    def test_reject_drift_and_invalid_clocks(self):
        data = text_measurement()
        row = measurement("01_0_text", data, data)
        self.assertEqual(row["last_token_ms"], 473)
        self.assertEqual(row["decode_tps"], 984.375)
        for name, value in (
            ("stop", "eog"),
            ("ttft", 0),
            ("tokens", [0] * 64),
            ("past", 23),
            ("kv_max", 4),
            ("batches", 2),
            ("decode", float("nan")),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                measurement("01_0_text", {**data, name: value}, data)

    def test_warmup_and_balanced_positions(self):
        cases = {k: k for k in NAMES}
        suite = plan(cases, "all", 8)
        self.assertEqual(len(suite), 36)
        for i in range(4):
            counts = Counter(v for k, v in suite.items() if not k.startswith("00") and int(k[3]) == i)
            self.assertEqual(counts, {k: 2 for k in NAMES})
        for k in NAMES:
            self.assertEqual(list(plan(cases, k, 1).values()), [k, k])
        with self.assertRaises(ValueError):
            plan(cases, "all", 0)

    def test_prefill_boundaries_and_multirow_logits(self):
        for tokens, width in ((256, 256), (257, 1024), (1025, 1536), (1537, 4096)):
            self.assertEqual(route("exact", 0, tokens, [tokens - 1]), (0, tokens, width, 8, 1))
        self.assertEqual(route("exact", 0, 257, [1, 256]), (0, 257, 4096, 8, 256))
        p3_widths = (256, 512, 1024, 1280, 1536, 2048, 4096)
        for tokens, width in ((256, 256), (374, 512), (400, 512), (766, 1024), (1200, 1280), (1400, 1536), (1790, 2048), (2049, 4096)):
            self.assertEqual(route("exact", 0, tokens, [tokens - 1], widths=p3_widths), (0, tokens, width, 8, 1))

    def test_stop_when_the_driver_does_not_confirm_success(self):
        start = "header\n01 12 a COMPLETED\n"
        after = start + "02 14 b COMPLETED\n"
        guard("", start, after)
        for log, state in (
            ("NPU_TASK_STATUS_TIMEOUT", after),
            ("", start),
            ("", after.replace("b COMPLETED", "b TIMEOUT")),
        ):
            with self.assertRaises(ValueError):
                guard(log, start, state)

    def test_occupancy_uses_complete_ticks(self):
        table = "header\n" + "".join(f"npu {i // 2} {i % 2} 1 1000000 {10 * i}%\n" for i in range(8))
        tick = parse_npu(table)
        self.assertEqual(tick["npu_pct"], 35)
        self.assertEqual(tick["core3_pct"], 65)
        with self.assertRaises(ValueError):
            parse_npu(table.replace("3 1 ", "3 0 "))
        samples = [dict(at=0.9), dict(at=1.1, **tick), dict(at=2.1, **tick)]
        self.assertEqual(samples_for(samples, 0, 2.2)["npu_pct"]["n"], 1)

    def test_cli_rejects_an_unsupported_context_before_launch(self):
        result = subprocess.run(["sh", RUNTIME / "run.sh", "hi"], env={"CTX": "2048"}, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"4096", result.stderr)


if __name__ == "__main__":
    unittest.main()
