"""Deterministic training component for the Store benchmark."""

import json
import random
import time
from itertools import islice

from automl import runtime


VERSION = "synthetic-segments/v1"
PROCESSES = 4
CHECKPOINTS = 8
STATE_BYTES = 1024**2


def sample_id(index):
    return f"speaker-{index % 211:04d}/chapter-{index % 149:04d}/segment-{index:06d}"


def sample_count(rows):
    return min(8192, max(512, rows // 16))


def usage_records(rows):
    generator = random.Random(8317)
    state_word = 0
    for index in range(rows):
        process = index % PROCESSES
        position = index // PROCESSES + 1
        sample = generator.randrange(sample_count(rows))
        start = generator.randrange(100) * 160
        conditions = {
            "stage": "train", "epoch": index // 16384 + 1, "batch": index // 64 + 1,
            "step": index // 64 + 1, "micro_batch": index // 16 % 4 + 1,
            "start": start, "stop": start + 64000,
            "transform": {"component_name": "mix", "conditions": {
                "seed": generator.getrandbits(31), "snr_db": generator.randrange(-5, 24),
            }},
        }
        state_word = (state_word * 257 + sample + 1) % 2**31
        yield (process, position, VERSION, sample_id(sample), conditions), state_word


class Component:
    def __init__(self, settings):
        self.settings = settings


class Trainer(Component):
    def run(self, components):
        prefill, rows = self.settings["prefill"], self.settings["rows"]
        samples = sample_count(rows)
        started = time.monotonic()
        runtime.register_version("data", {
            "version_id": VERSION,
            "kind": "recipe",
            "recipe": {"seed": 8317, "samples": samples, "rule": "synthetic-segments/v1"},
            "criteria": {"sample_id": "speaker/chapter/segment"},
            "version_inputs": [],
            "samples": [{"sample_id": sample_id(index), "split": "train", "sample_inputs": []}
                        for index in range(samples)],
        })
        register_seconds = time.monotonic() - started
        records = usage_records(rows)
        control = runtime.external_corpus("benchmark")
        if prefill:
            (control / "registered").touch()
            deadline = time.monotonic() + 7200
            while not (control / "prefilled").is_file():
                if runtime.stop_requested():
                    raise runtime.Interrupted()
                if time.monotonic() > deadline:
                    raise TimeoutError("Benchmark did not load the initial history")
                time.sleep(.02)
            for _ in islice(records, prefill):
                pass

        usage_seconds, checkpoints = [], []
        chunk = (rows - prefill) // CHECKPOINTS
        for ordinal in range(1, CHECKPOINTS + 1):
            started = time.monotonic()
            for arguments, state_word in islice(records, chunk):
                runtime.record_usage(*arguments)
            usage_seconds.append(time.monotonic() - started)
            consumed = prefill + ordinal * chunk
            state = random.Random(state_word).randbytes(STATE_BYTES)
            extents = [{"process": process, "end_position": consumed // PROCESSES}
                       for process in range(PROCESSES)]
            started = time.monotonic()
            checkpoint_id = runtime.record_checkpoint(ordinal, {"uses": consumed}, state, extents)
            checkpoints.append((checkpoint_id, time.monotonic() - started))

        temporary = control / "trainer.writing"
        temporary.write_text(json.dumps({
            "usage_seconds": usage_seconds, "register_seconds": register_seconds,
            "checkpoints": checkpoints, "samples": samples,
        }), encoding="utf-8")
        temporary.replace(control / "trainer.json")
        deadline = time.monotonic() + 600
        while not runtime.stop_requested():
            if time.monotonic() > deadline:
                raise TimeoutError("Benchmark did not stop the run after measuring it")
            time.sleep(.02)
        raise runtime.Interrupted()
