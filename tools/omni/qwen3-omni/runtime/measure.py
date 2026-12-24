"""Fixed inputs, native Thinker only. Validate each completion before admitting another."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import statistics
import subprocess
import tempfile
import threading
import time

from audit import calls, check, route, verify_log
from idle import check as idle
from telemetry import collect, samples_for

ROOT = Path(__file__).resolve().parent
NAMES = ("text", "av", "image", "audio")
ROWS = {"text": 1024, "av": 766, "image": 374, "audio": 400}
METRICS = (
    "cpu_pct",
    "npu_pct",
    "core0_pct",
    "core1_pct",
    "core2_pct",
    "core3_pct",
    "linux_used_GiB",
    "cmm_used_GiB",
    "hottest_C",
)


def read(path):
    return json.loads(path.read_text())


def prefill_widths(manifest_path):
    if not manifest_path.is_file():
        return [256, 1024, 1536, 4096]
    kernels = read(manifest_path).get("kernels", {})
    widths = []
    for role, item in kernels.items():
        if not role.startswith("prefill"):
            continue
        ins = {x["name"]: x["shape"] for x in item.get("in", [])}
        if ins.get("head_x", [0])[0] == 1 and "x" in ins:
            widths.append(int(ins["x"][0]))
    return sorted(set(widths)) or [256, 1024, 1536, 4096]


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def plan(cases, selection, passes):
    check(1 <= passes <= 30 and selection in ("all", *NAMES), "bad suite")
    # Each of four orders contains every input once. Position and predecessor balance repeat every four passes.
    orders = ("0132", "1203", "2310", "3021")
    result = {}
    for i in range(passes + 1):
        order = "0123" if i == 0 else orders[(i - 1) % 4]
        for j, slot in enumerate(order):
            k = NAMES[int(slot)]
            if selection in ("all", k):
                result[f"{i:02}_{j}_{k}"] = cases[k]
    return result


def measurement(key, data, ref):
    num, _, name = key.split("_")
    n = len(data["tokens"])
    check(n == 64 and data["stop"] == "limit" and data["answer"].strip(), "incomplete output " + key)
    check(data["tokens"] == ref["tokens"], "generated tokens differ from reference " + key)
    check(
        data["chunks"] == ref["chunks"] and data["kv_max"] == ref["kv_max"] and data["batches"] == 1,
        "layout or KV " + key,
    )
    total = sum(x["rows"] for x in data["chunks"])
    check(total == ROWS[name] and data["past"] == data["kv_max"] + n, "physical or logical length " + key)
    steps = data["step_ms"]
    check(
        len(steps) == n - 1 and all(a < b for a, b in zip([0] + steps, steps + [data["decode"]])),
        "decode steps " + key,
    )
    check(
        all(
            math.isfinite(data[k]) and data[k] >= 0
            for k in (
                "ttft",
                "decode",
                "audio",
                "image",
                "bitmap",
                "tokenize",
                "prefill",
                "startup",
                "monotonic_s",
            )
        ),
        "clock " + key,
    )
    check(
        data["ttft"] > 0
        and data["prefill"] > 0
        and (data["audio"] > 0) == (name in ("audio", "av"))
        and (data["image"] > 0) == (name in ("image", "av")),
        "encoder path " + key,
    )
    other = data["ttft"] - data["audio"] - data["image"] - data["prefill"]
    check(other >= 0, "negative host time")
    return dict(
        run=key,
        case=name,
        warmup=int(num) == 0,
        pass_id=int(num),
        input_rows=total,
        kv_max=data["kv_max"],
        output_tokens=n,
        stop=data["stop"],
        startup_ms=data["startup"],
        bitmap_ms=data["bitmap"],
        tokenize_ms=data["tokenize"],
        audio_ms=data["audio"],
        image_ms=data["image"],
        prefill_ms=data["prefill"],
        other_ms=other,
        ttft_ms=data["ttft"],
        decode_ms=data["decode"],
        decode_tps=(n - 1) * 1000 / data["decode"],
        tpot_ms=data["decode"] / (n - 1),
        last_token_ms=data["ttft"] + steps[-1],
        start_s=data["monotonic_s"],
    )


def stats(rows):
    result = {}
    for case in NAMES:
        group = [r for r in rows if r["case"] == case and not r["warmup"]]
        if not group:
            continue
        s = dict(case=case, n=len(group))
        for k in (
            "input_rows",
            "output_tokens",
            "bitmap_ms",
            "tokenize_ms",
            "audio_ms",
            "image_ms",
            "prefill_ms",
            "other_ms",
            "ttft_ms",
            "decode_ms",
            "decode_tps",
            "tpot_ms",
            "last_token_ms",
        ):
            s[k] = statistics.median(r[k] for r in group)
        s["ttft_min_ms"] = min(r["ttft_ms"] for r in group)
        s["ttft_max_ms"] = max(r["ttft_ms"] for r in group)
        for k in METRICS:
            windows = [r["system"][k] for r in group if k in r["system"]]
            # Stable across Python versions when replaying saved board measurements.
            sec = math.fsum(w["seconds"] for w in windows)
            s[k + "_avg"] = math.fsum(w["avg"] * w["seconds"] for w in windows) / sec if sec else None
            s[k + "_peak"] = max((w["peak"] for w in windows), default=None)
            s[k + "_n"] = sum(w["n"] for w in windows)
        result[case] = s
    return result


def report(folder):
    spec = read(folder / "config.json")
    widths = tuple(spec.get("prefill_widths", (256, 1024, 1536, 4096)))
    suite = read(folder / "suite.json")
    check(suite == plan(read(ROOT / "cases.json"), spec["selection"], spec["passes"]), "different suite")
    ref = read(ROOT / "reference.json")
    samples = read(folder / "samples.json")
    rows = []
    log = (folder / "native.log").read_text(errors="replace")
    routes = []
    previous = 0
    for key in sorted(suite):
        data = read(folder / (key + ".json"))
        row = measurement(key, data, ref[key.split("_")[-1]])
        check(row["start_s"] >= previous, "request overlap")
        previous = row["start_s"] + row["last_token_ms"] / 1000
        row["system"] = samples_for(samples, row["start_s"], previous)
        total = row["input_rows"]
        routes.append(route("exact", 0, total, [total - 1], widths=widths))
        rows.append(row)
    check((folder / "status").read_text().strip() == "0", "native status")
    calls(
        log,
        len(rows),
        sum(r["output_tokens"] - 1 for r in rows),
        sum(r["image_ms"] > 0 for r in rows),
        4 * sum(r["audio_ms"] > 0 for r in rows),
    )
    for row, timing in zip(rows, verify_log(log, routes, "exact")):
        check(timing["total_ms"] <= row["prefill_ms"] + 0.01, "timing mismatch")
        row.update(timing)
    result = stats(rows)
    check(all(r["n"] == spec["passes"] for r in result.values()), "missing pass")
    return rows, result


def guard(log, before, detail):
    check(
        not any(
            x in log.lower()
            for x in (
                "npu_task_status",
                "native failure",
                "segmentation fault",
                "timed out",
                "sdk status",
                "run failed",
                "run_sync failed",
            )
        ),
        "device failure",
    )
    old = {t.split()[1] for t in before.splitlines()[1:] if t.strip()}
    new = [t for t in detail.splitlines()[1:] if t.strip() and t.split()[1] not in old]
    check(new and all("COMPLETED" in t for t in new), "incomplete or failed device task")


def run(selection, passes):
    check(platform.machine() == "aarch64", "reserve an AArch64 AX8860 board")
    subprocess.run(["sha256sum", "--quiet", "-c", "program.sha256"], check=True)
    suite = plan(read(ROOT / "cases.json"), selection, passes)
    reference = read(ROOT / "reference.json")
    idle()
    (ROOT / "runs").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="bench-", dir=str(ROOT / "runs")))
    print("Results", folder, flush=True)
    save(folder / "suite.json", suite)
    save(
        folder / "config.json",
        dict(selection=selection, passes=passes, prefill_widths=prefill_widths(ROOT / "kernels/manifest.json")),
    )
    (detail,) = Path("/proc/ax_proc").glob("*/top_detail")
    (folder / "sdk.txt").write_bytes(detail.with_name("version").read_bytes())
    before = detail.read_text()
    (folder / "tasks.before").write_text(before)
    env = dict(
        PATH="/usr/sbin:/usr/bin:/sbin:/bin:/opt/bin",
        HOME=str(folder),
        TMPDIR=str(folder),
        LD_LIBRARY_PATH=str(ROOT / "bin") + ":/opt/lib",
        GGML_AXERA_KERNEL_DIR=str(ROOT / "kernels"),
        GGML_AXERA_SYNC="1",
        GGML_AXERA_PROF="1",
        GGML_AXERA_PREFILL_TRACE="1",
        GGML_AXERA_PREFILL_TIMING="1",
        MTMD_OMNI_AUDIO_FAST="1",
        MTMD_OMNI_IMAGE_FAST="exact",
        LLAMA_MTMD_EMBED_CACHE_MIB="0",
        LLAMA_MTMD_IMAGE_CACHE="0",
        OMP_NUM_THREADS="8",
        OMP_WAIT_POLICY="PASSIVE",
    )
    runner = ROOT / "bin" / "omni-text"
    if not os.access(runner, os.X_OK):
        runner.chmod(runner.stat().st_mode | 0o100)
    cmd = [
        runner,
        ROOT / "Qwen3-Omni-30B-A3B-NVFP4.gguf",
        ROOT / "mmproj-Qwen3-Omni-30B-A3B-BF16.gguf",
        folder / "suite.json",
        folder,
        "perf",
    ]
    stop = threading.Event()
    samples = []
    worker = threading.Thread(target=collect, args=(stop, samples))
    worker.start()
    seen = 0
    try:
        with (folder / "native.log").open("wb") as log, (folder / "events.log").open("wb") as events:
            with subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=log, env=env
            ) as proc:
                for line in proc.stdout:
                    events.write(line)
                    events.flush()
                    if not line.startswith(b"DONE "):
                        continue
                    key = line.decode().split()[1]
                    check(key == sorted(suite)[seen], "unexpected request")
                    name = key.split("_")[-1]
                    data = read(folder / (key + ".json"))
                    row = measurement(key, data, reference[name])
                    now = detail.read_text()
                    (folder / "tasks.after").write_text(now)
                    guard((folder / "native.log").read_text(errors="replace"), before, now)
                    before = now
                    (folder / (key + ".txt")).write_text(data["answer"])
                    print(
                        f"{key}  TTFT {row['ttft_ms']:.2f} ms  Decode {row['decode_tps']:.2f} tok/s  64 tokens matched",
                        flush=True,
                    )
                    seen += 1
                    proc.stdin.write(b"next\n")
                    proc.stdin.flush()
                status = proc.wait()
                (folder / "status").write_text(str(status) + "\n")
                check(status == 0 and seen == len(suite), "execution stopped, see native.log")
    finally:
        stop.set()
        worker.join()
        save(folder / "samples.json", samples)
    rows, summary = report(folder)
    save(folder / "rows.json", rows)
    save(folder / "summary.json", summary)
    flat = []
    for r in rows:
        x = {k: v for k, v in r.items() if k != "system"}
        for k in METRICS:
            for col in ("avg", "peak", "n"):
                x[k + "_" + col] = r["system"].get(k, {}).get(col, 0 if col == "n" else None)
        flat.append(x)
    csv_file(folder / "requests.csv", flat)
    csv_file(folder / "summary.csv", list(summary.values()))
    manifest = "".join(
        hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n"
        for p in sorted(folder.iterdir())
        if p.is_file()
    )
    (folder / "SHA256SUMS").write_text(manifest)
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=folder, check=True)
    time.sleep(2)
    idle()
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["all", *NAMES], default="all", nargs="?")
    p.add_argument("--passes", type=int, default=8)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--report", type=Path)
    args = p.parse_args()
    path = args.report.resolve() if args.report else None
    os.chdir(ROOT)
    if args.verify:
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], check=True)
        print("PASS release SHA-256")
        return
    if args.dry_run:
        print(
            json.dumps(plan(read(ROOT / "cases.json"), args.case, args.passes), ensure_ascii=False, indent=1)
        )
        return
    if path:
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=path, check=True)
        rows, summary = report(path)
        check(
            rows == read(path / "rows.json") and summary == read(path / "summary.json"),
            "measurement replay mismatch",
        )
    else:
        summary = run(args.case, args.passes)
    print("Warm medians | 64 generated tokens | milliseconds | system-wide telemetry | power N/A")
    print("case      n     audio   image  Prefill     TTFT    tok/s    T64   CPU avg/peak  NPU avg/peak")
    for k, s in summary.items():

        def usage(key):
            return f"{s[key + '_avg']:.1f}/{s[key + '_peak']:.1f}" if s[key + "_n"] else "N/A"

        print(
            f"{k:7} {s['n']:3}  {s['audio_ms']:7.2f} {s['image_ms']:7.2f} {s['prefill_ms']:7.2f} {s['ttft_ms']:8.2f} "
            f"{s['decode_tps']:8.2f} {s['last_token_ms']:6.0f} {usage('cpu_pct'):>14} {usage('npu_pct'):>13}"
        )


if __name__ == "__main__":
    main()
