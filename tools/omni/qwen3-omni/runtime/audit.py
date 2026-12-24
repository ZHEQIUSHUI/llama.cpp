"""Check synchronous kernel counts, Prefill dispatch and the eight timed groups."""

import math
import re


def check(ok, message):
    if not ok:
        raise ValueError(message)


WIDTH_ROLES = {
    256: "prefill_tiny",
    512: "prefill_512",
    1024: "prefill_small",
    1280: "prefill_1280",
    1536: "prefill_medium",
    2048: "prefill_2048",
    4096: "prefill_last",
}


def route(variant, start, end, positions, widths=(256, 1024, 1536, 4096)):
    cell = start // 256 * 256
    rows = end - cell
    width, heads = 4096, 256
    if positions == [end - 1]:
        allowed = widths
        if variant == "base":
            allowed = tuple(w for w in widths if w <= 1024)
        elif variant == "head":
            allowed = tuple(w for w in widths if w != 1536)
        candidates = [w for w in sorted(allowed) if w >= rows]
        if candidates:
            width, heads = candidates[0], 1
        elif variant != "base":
            width, heads = 4096, 1
    return cell, rows, width, 8, heads


def calls(log, batches, steps, images, audio):
    check("RunAsync" not in log and "48 layers, 8 groups, 8 prefill calls" in log, "unexpected backend")
    counts = {
        "kernel: RunSync": 8 * batches + steps + images + audio,
        "graph_compute": batches + steps + images + audio,
        "vit (one call)": images,
        "audio encoder (npu)": audio,
    }
    for name, want in counts.items():
        found = re.findall("axera prof: " + re.escape(name) + r" +[0-9.]+ ms +([0-9]+) calls", log)
        check(found == ([str(want)] if want else []), f"{name}: expected {want}, found {found}")


def timing(log, routes):
    data = re.findall(
        r"axera prefill timing: role=(\w+) pack_ms=([\d.]+) total_ms=([\d.]+) groups_ms=([\d.,]+)", log
    )
    check(len(data) == len(routes), "timing coverage")
    records = []
    for (name, pack, total, groups), (_, _, width, n, heads) in zip(data, routes):
        role = WIDTH_ROLES[width]
        check(name == (role if heads == 1 else "prefill"), "timing role " + name)
        pack, total = float(pack), float(total)
        elapsed = [float(t) for t in groups.split(",")]
        sync_ms = math.fsum(elapsed)
        check(
            len(elapsed) == n
            and all(math.isfinite(t) and t > 0 for t in [pack, total, *elapsed])
            and pack + sync_ms <= total + 0.00001,
            "invalid group time",
        )
        records.append(
            dict(
                role=name,
                pack_ms=pack,
                total_ms=total,
                sync_ms=sync_ms,
                **{f"group{i}_ms": v for i, v in enumerate(elapsed, 1)},
            )
        )
    return records


def verify_log(log, routes, variant):
    check(
        not re.search("NPU_TASK_STATUS|native failure|kernel .*failed|Segmentation fault", log),
        "runtime error",
    )
    rows = re.findall(r"axera prefill: cell=(\d+) rows=(\d+) width=(\d+) calls=(\d+) heads=(\d+)", log)
    check([tuple(map(int, row)) for row in rows] == routes, "unexpected graph selection")
    return timing(log, routes) if variant != "base" else [{} for _ in routes]
