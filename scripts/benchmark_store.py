"""Compare Store implementations with the same acknowledged runtime requests.

Run with the examples Python. Use --code with an archived revision to measure
its implementation. Each invocation creates fresh Stores under data/mock.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import signal
import shutil
import sqlite3
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from itertools import islice
from pathlib import Path


MOCK = Path(__file__).resolve().parents[1] / "data/mock"
TIMEOUT = 7200
STAGING_PREFIX = ".automl-store-staging-"


def _distribution(seconds):
    milliseconds = sorted(value * 1000 for value in seconds)
    return {
        "calls": len(milliseconds), "median_ms": statistics.median(milliseconds),
        "p95_ms": milliseconds[math.ceil(.95 * len(milliseconds)) - 1],
    }


def _measure(function, calls):
    times = []
    for index in range(calls):
        started = time.perf_counter()
        function(index)
        times.append(time.perf_counter() - started)
    return _distribution(times)


def _record_sizes(store, work):
    sources = {
        "database": [store / "store.sqlite", store / "store.duckdb"],
        "blobs": [store / "blobs"],
        "work": [work],
        "staging": list(store.parent.glob(f"{STAGING_PREFIX}*"))
                   + list(store.glob(f"{STAGING_PREFIX}*")),
    }
    assigned = {path for roots in sources.values() for path in roots}
    sources["sidecars"] = [path for path in store.glob("*") if path not in assigned]

    def files(roots):
        for root in roots:
            if root.is_dir() and not root.is_symlink():
                for path, _, names in os.walk(root):
                    yield from (Path(path) / name for name in names)
            else:
                yield root

    result = {}
    for name, roots in sources.items():
        length, allocated = 0, 0
        for path in files(roots):
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                length += info.st_size
                allocated += info.st_blocks * 512
        result[name] = {"bytes": length, "allocated_bytes": allocated}
    return result


def _processes(pid, store):
    # The run supervisor and the Store manager can outlive their caller.
    processes = subprocess.check_output(
        ["ps", "-u", str(os.getuid()), "-o", "pid=,ppid=,args="], text=True,
    )
    included = {pid} if pid is not None else set()
    children = {}
    for process in processes.splitlines():
        number, parent, *command = process.split(maxsplit=2)
        number = int(number)
        if command and "automl.experiment." in command[0] and str(store) in command[0]:
            included.add(number)
        children.setdefault(int(parent), set()).add(number)
    frontier = included.copy()
    while frontier:
        discovered = set().union(*(children.get(parent, set()) for parent in frontier)) - included
        included.update(discovered)
        frontier = discovered
    return included


def _memory(pid, store):
    result = {"rss": 0, "pss": 0}
    for number in _processes(pid, store):
        try:
            fields = Path(f"/proc/{number}/smaps_rollup").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            continue
        for field in fields:
            key, _, value = field.partition(":")
            if key in ("Rss", "Pss"):
                result[key.lower()] += int(value.split()[0]) * 1024
    return result


def _verify(reader, run_id, rows, prefill, checkpoints):
    digest = hashlib.sha256()
    after, seen = 0, 0
    while after is not None:
        page = reader.read(record="usages", run_id=run_id, after=after, limit=2048).payload
        assert page["page"]["through"] == rows, page["page"]
        for use in page["usages"]:
            digest.update(json.dumps(use, sort_keys=True).encode() + b"\n")
            assert use["process"] == seen % 4 and use["position"] == seen // 4 + 1
            seen += 1
        after = page["page"]["next_after"]
    assert seen == rows
    saved = []
    for index, (checkpoint_id, _) in enumerate(checkpoints, start=1):
        checkpoint = reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
        extent = prefill + index * (rows - prefill) // len(checkpoints)
        assert checkpoint.payload["progress"] == {"uses": extent}
        assert checkpoint.payload["checkpoint_extents"] == [
            {"checkpoint_id": checkpoint_id, "process": process, "end_position": extent // 4}
            for process in range(4)
        ]
        state = checkpoint.blobs[checkpoint.payload["state_digest"]]
        assert len(state) == 1024**2
        saved.append({"id": checkpoint_id, "digest": hashlib.sha256(state).hexdigest(), "uses": extent})
    return {"usage_sha256": digest.hexdigest(), "checkpoints": saved}


def _fill_history(database, run_id, rows, prefill):
    """Populate setup data in batches under the production schema and constraints."""
    from automl.experiment.values import json_text
    from benchmark_store_components import usage_records

    records = islice(usage_records(rows), prefill)
    inserted = 0
    while batch := list(islice(records, 8192)):
        arguments = [
            (order, run_id, process, position, version, sample, json_text(conditions))
            for order, ((process, position, version, sample, conditions), _) in enumerate(batch, inserted + 1)
        ]
        inserted += len(arguments)
        with database.transaction(write=True) as db:
            db.executemany(
                "INSERT INTO usages (commit_order, run_id, process, position, version_id, sample_id, conditions) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)", arguments,
            )
            if database.path.suffix == ".duckdb":
                db.execute("UPDATE store_ids SET last_value=? WHERE table_name='usages'", (inserted,))
                db.executemany(
                    "INSERT INTO usage_heads (run_id, process, position) VALUES (?, ?, ?) "
                    "ON CONFLICT (run_id, process) DO UPDATE SET position=excluded.position",
                    ((run_id, process, inserted // 4) for process in range(4)),
                )
    assert inserted == prefill


def _await_marker(marker, reader, run_id, *, started):
    next_status = time.monotonic()
    while not marker.is_file():
        now = time.monotonic()
        if now > started + TIMEOUT:
            raise RuntimeError("Timed out waiting for the benchmark run")
        if now >= next_status:
            current = reader.status(run_id=run_id).payload
            if current["state"] not in ("accepted", "running"):
                logs = reader.read(record="logs", run_id=run_id).payload["logs"]
                details = reader.read(record="log", log_id=next(
                    record["log_id"] for record in logs if record["name"] == "stderr"
                ))
                raise RuntimeError(f"Benchmark run stopped early {current}: {details.blobs!r}")
            next_status = now + 5
        time.sleep(.125)


def _execute(store_path, case, rows, prefill):
    from automl.experiment import Store
    from automl.experiment.database import Database

    project = case / "project"
    control = case / "control"
    control.mkdir()
    (project / "src").mkdir(parents=True)
    (project / "data").mkdir()
    shutil.copyfile(Path(__file__).with_name("benchmark_store_components.py"),
                    project / "src/benchmark_store_components.py")
    (project / "data/benchmark").symlink_to(control)
    components = [
        {"name": role, "role": role, "class_name": f"benchmark_store_components.{class_name}",
         "settings": settings}
        for role, class_name, settings in (
            ("trainer", "Trainer", {"rows": rows, "prefill": prefill}),
            ("model", "Component", {}), ("data", "Component", {}),
        )
    ]
    store = Store(store_path)
    reader = Store(store_path, read_only=True)
    started = time.monotonic()
    run_id = store.start(
        project_root=project, plan="train", request_id="start", components=components,
        external_corpora=[{"corpus_id": "benchmark", "path": "data/benchmark"}],
    ).payload["run_id"]
    start_seconds = time.monotonic() - started
    marker = control / "trainer.json"
    prefill_seconds = 0.0
    try:
        if prefill:
            _await_marker(control / "registered", reader, run_id, started=started)
            filling = time.monotonic()
            _fill_history(Database(store_path), run_id, rows, prefill)
            prefill_seconds = time.monotonic() - filling
            (control / "prefilled").touch()
        _await_marker(marker, reader, run_id, started=started)
        trainer = json.loads(marker.read_text())
        assert reader.status(run_id=run_id).payload["state"] == "running"
        metrics = {
            "start_seconds": start_seconds,
            "status_read": _measure(lambda _: reader.status(run_id=run_id), 101),
            "status_receipt": _measure(lambda i: store.status(run_id=run_id, request_id=f"status-{i}"), 101),
        }
        metrics["usage_point"] = _measure(lambda _: reader.read(
            record="usage", run_id=run_id, process=1, position=rows // 8,
        ), 101)
        metrics["usage_process_range_50"] = _measure(lambda _: reader.read(
            record="usages", run_id=run_id, process=1, after=rows // 8, through=rows // 8 + 50, limit=50,
        ), 101)
        metrics["usage_page_50"] = _measure(lambda _: reader.read(
            record="usages", run_id=run_id, after=rows // 2, limit=50,
        ), 101)

        def aggregate(_):
            with Database(store_path, read_only=True).transaction() as db:
                return [tuple(row) for row in db.execute("""
                    SELECT process, count(*), sum(position), count(DISTINCT sample_id)
                    FROM usages WHERE run_id=? GROUP BY process ORDER BY process
                """, (run_id,))]

        summary = aggregate(None)
        assert sum(row[1] for row in summary) == rows
        metrics["usage_aggregate"] = _measure(aggregate, 21)
    finally:
        metrics_stop = _measure(lambda _: store.stop(run_id=run_id, request_id="stop"), 1)
        terminal = store.wait(run_id=run_id, timeout=60, request_id="wait").payload
    assert terminal["state"] == "interrupted", terminal
    metrics["stop_update"] = metrics_stop
    metrics["checkpoint"] = _distribution([duration for _, duration in trainer["checkpoints"]])
    (case / "measured").touch()
    return {
        "run_id": run_id, "rows": rows, "prefill": prefill, "prefill_seconds": prefill_seconds,
        "metrics": metrics, "aggregated": summary, "trainer": trainer,
        "verified": _verify(reader, run_id, rows, prefill, trainer["checkpoints"]),
    }


def _run(code, root, store, rows, prefill):
    from automl.paths import store_work_directory

    work = store_work_directory(store)
    root.mkdir()
    temporary = root / "tmp"
    temporary.mkdir()
    env = {**os.environ, "PYTHONPATH": str(code / "src"), "PYTHONDONTWRITEBYTECODE": "1",
           "TMPDIR": str(temporary), "SQLITE_TMPDIR": str(temporary),
           "XDG_CACHE_HOME": str(root / "cache")}
    runner = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--execute", str(store), str(root), str(rows), str(prefill)],
        env=env, cwd=root,
    )
    disk_peaks, memory_peaks = {}, {"rss": 0, "pss": 0}
    started = time.monotonic()
    try:
        while runner.poll() is None:
            if time.monotonic() > started + TIMEOUT + 120:
                raise TimeoutError(f"Benchmark process for {store} timed out")
            if not (root / "measured").exists():
                for key, value in _record_sizes(store, work).items():
                    disk_peaks[key] = max(disk_peaks.get(key, 0), value["bytes"])
                for key, value in _memory(runner.pid, store).items():
                    memory_peaks[key] = max(memory_peaks[key], value)
            time.sleep(.5)
    finally:
        if runner.poll() is None:
            runner.send_signal(signal.SIGINT)
            runner.wait(timeout=90)
    if runner.returncode:
        raise RuntimeError(f"Benchmark run failed for {store}, see {root}")

    # Let the detached manager close and flush as it does during normal idle shutdown.
    active = _record_sizes(store, work)
    deadline = time.monotonic() + 45
    while _processes(None, store) and time.monotonic() < deadline:
        time.sleep(.5)
    settled = not _processes(None, store)
    result_file = root / "result.json"
    result = json.loads(result_file.read_text())
    result.update({
        "store": str(store), "code": str(code),
        "peak_rss_bytes": memory_peaks["rss"], "peak_pss_bytes": memory_peaks["pss"],
        "peak_sampled_bytes": disk_peaks, "capacity_after_measurement": active,
        "capacity_after_idle": _record_sizes(store, work), "idle_exit_observed": settled,
        "platform": platform.platform(), "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version, "duckdb": importlib.metadata.version("duckdb"),
    })
    result_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result_file, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--rows", type=int, default=8192, help="acknowledged runtime uses per case")
    parser.add_argument("--prefill", nargs="+", type=int, default=[0, 1048576],
                        help="number of already recorded uses at the start of each timed case")
    parser.add_argument("--execute", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute:
        store, root, rows, prefill = args.execute
        root = Path(root)
        result = _execute(Path(store), root, int(rows), int(prefill))
        (root / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return
    if args.rows < 512 or args.rows % 32:
        parser.error("the live row count must be a multiple of 32 and at least 512")
    if any(prefill < 0 or prefill % 4 for prefill in args.prefill):
        parser.error("prefill row counts must be nonnegative multiples of 4")
    code = args.code.resolve()
    if not (code / "src/automl/experiment/public.py").is_file():
        parser.error("--code must name an automl checkout or source archive")
    work = MOCK / "work"
    work.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=work, prefix="benchmark-store-"))
    stores = MOCK / "store" / root.name
    stores.mkdir(parents=True)
    print(f"Benchmark output in {root}", flush=True)
    for index, prefill in enumerate(args.prefill, start=1):
        name = f"{index}-{prefill}-plus-{args.rows}"
        _run(code, root / name, stores / name, prefill + args.rows, prefill)


if __name__ == "__main__":
    main()
