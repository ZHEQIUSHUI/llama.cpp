"""Verify shell entrypoints using temporary program stubs and tiny local inputs."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]


class Launchers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="omni text ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "model files"
        shutil.copytree(TOOLS / "runtime", self.root)
        (self.root / "bin").mkdir()
        (self.root / "kernels").mkdir()
        for tool in ("llama-completion", "llama-mtmd-cli", "llama-server"):
            (self.root / "bin" / tool).write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$@"\n')
        for name in (
            "Qwen3-Omni-30B-A3B-NVFP4.gguf",
            "mmproj-Qwen3-Omni-30B-A3B-BF16.gguf",
            "kernels/manifest.json",
            "test picture.jpg",
            "speech.wav",
            "raw input.txt",
        ):
            (self.root / name).write_text("fixture")

    def invoke(self, script, *args, ok=True, extra_env=None):
        env = {"PATH": os.environ["PATH"], "LANG": "C.UTF-8"}
        if extra_env:
            env.update(extra_env)
        result = subprocess.run(
            ["sh", self.root / script, *args],
            cwd=self.root.parent,
            env=env,
            capture_output=True,
            text=True,
        )
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result.stdout.splitlines()

    def test_file_prompt_and_media_order(self):
        raw = self.root / "raw input.txt"
        args = self.invoke("run.sh", "-f", raw, "64")
        self.assertEqual(Path(args[0]).name, "llama-completion")
        self.assertEqual(args[args.index("-f") + 1], str(raw))
        wav = self.root / "speech.wav"
        image = self.root / "test picture.jpg"
        for order in (("-a", wav, "-i", image), ("-i", image, "-a", wav)):
            args = self.invoke("run.sh", *order, "Question with spaces", "64")
            self.assertEqual(Path(args[0]).name, "llama-mtmd-cli")
            self.assertEqual(args[args.index("-p") + 1], "Question with spaces")
            self.assertLess(args.index(str(order[1])), args.index(str(order[3])))
            self.assertEqual(args[args.index("--image-max-tokens") + 1], "384")

    def test_server_defaults_to_loopback_and_one_slot(self):
        args = self.invoke("run.sh", "-s")
        self.assertEqual(Path(args[0]).name, "llama-server")
        for option, value in (("--host", "127.0.0.1"), ("-np", "1"), ("-c", "4096")):
            self.assertEqual(args[args.index(option) + 1], value)
        self.assertNotIn("--kv-unified", args)

    def test_server_concurrency_configures_unified_kv_and_context(self):
        args = self.invoke("run.sh", "-s", "8081", extra_env={"NP": "4"})
        self.assertEqual(Path(args[0]).name, "llama-server")
        for option, value in (("--port", "8081"), ("-np", "4"), ("-c", "16384"), ("--kv-unified-per-slot", "4096")):
            self.assertEqual(args[args.index(option) + 1], value)
        self.assertIn("--kv-unified", args)
        args8 = self.invoke("run.sh", "-s", extra_env={"NP": "8"})
        self.assertEqual(args8[args8.index("-np") + 1], "8")
        self.assertEqual(args8[args8.index("-c") + 1], "32768")
        self.assertEqual(args8[args8.index("--kv-unified-per-slot") + 1], "3840")
        args16 = self.invoke("run.sh", "-s", extra_env={"NP": "16"})
        self.assertEqual(args16[args16.index("-np") + 1], "16")
        self.assertEqual(args16[args16.index("-c") + 1], "32768")
        self.assertEqual(args16[args16.index("--kv-unified-per-slot") + 1], "1792")
        self.assertEqual(self.invoke("run.sh", "-s", ok=False, extra_env={"NP": "17"}), [])

    def test_duplicate_or_missing_media_does_not_launch(self):
        wav = self.root / "speech.wav"
        self.assertEqual(self.invoke("run.sh", "-a", wav, "-a", wav, "q", ok=False), [])
        self.assertEqual(self.invoke("run.sh", "-i", "missing", "q", ok=False), [])
        self.assertEqual(self.invoke("run.sh", "-s", "65536", ok=False), [])

    def test_download_check_verifies_files_and_rejects_tampering(self):
        sample = self.root / "speech.wav"
        digest = hashlib.sha256(sample.read_bytes()).hexdigest()
        (self.root / "SHA256SUMS").write_text(digest + "  speech.wav\n")
        self.invoke("check.sh", "--files-only")
        sample.write_bytes(b"damaged")
        self.invoke("check.sh", "--files-only", ok=False)

    def test_dry_run_does_not_start_a_device_process(self):
        cases = {key: {"prompt": key, "media": []} for key in ("text", "audio", "av", "image")}
        (self.root / "cases.json").write_text(json.dumps(cases))
        plan = json.loads("\n".join(self.invoke("bench_warm.sh", "av", "--passes", "2", "--dry-run")))
        self.assertEqual(list(plan.values()), [cases["av"]] * 3)
        self.assertFalse((self.root / "runs").exists())

    def test_conversion_rejects_incomplete_inputs(self):
        # An invalid source must fail without creating a large partial export.
        missing = self.root / "missing"
        out = self.root / "weights"
        result = subprocess.run(["bash", TOOLS / "convert.sh", missing, out], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
