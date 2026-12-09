"""JSON command-line interface for the local experiment store."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from automl.experiment import Error, Store, load_start_config
from automl.experiment.records import PAGE_KEYS, RECORD_KEYS
from automl.experiment.values import json_text, parse_json


_START_OPTIONS = {
    "plan": str,
    "components": parse_json,
    "origin_run_id": int,
    "link_kind": str,
    "link_checkpoint_id": int,
    "initialization_inputs": parse_json,
    "external_corpora": parse_json,
    "evaluation_input": parse_json,
    "prediction": parse_json,
}
_READ_ONLY_OPERATIONS = {"status", "wait", "read"}


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, argument_default=argparse.SUPPRESS, allow_abbrev=False, **kwargs)

    def error(self, message: str) -> None:
        raise Error("invalid_request", message)


def _shared_options(parser: _Parser) -> None:
    parser.add_argument("--store", metavar="DIR", help="store directory (default: data/store)")
    parser.add_argument("--request-id", help="unique request identifier")
    parser.add_argument("--blob-dir", metavar="DIR", type=Path, help="write retained blobs to this directory")
    parser.add_argument("--read-only", action="store_true", help="read status, wait or read without recording requests")


def _timeout(value: str) -> int | float | None:
    seconds = parse_json(value)
    if seconds is not None and (type(seconds) not in (int, float) or seconds < 0):
        raise Error("invalid_request", "The wait timeout must be a nonnegative number of seconds or null.")
    return seconds


def _parser() -> _Parser:
    parser = _Parser(prog="automl", description=__doc__)
    _shared_options(parser)
    subparsers = parser.add_subparsers(dest="operation", required=True)

    def command(name, description):
        sub = subparsers.add_parser(name, help=description, description=description)
        _shared_options(sub)
        return sub

    migrate = subparsers.add_parser("migrate-sqlite", help="Convert a stopped SQLite Store to a new directory.")
    migrate.add_argument("--source", type=Path, required=True)
    migrate.add_argument("--destination", type=Path, required=True)
    quiesce = subparsers.add_parser("quiesce", help="Flush and close a stopped Store for a cold backup.")
    quiesce.add_argument("--store", metavar="DIR")

    start = command("start", "Start training or evaluation.")
    start.add_argument("--config", metavar="YAML", type=Path, help="read start fields from a YAML file")
    for field, convert in _START_OPTIONS.items():
        start.add_argument("--" + field.replace("_", "-"), type=convert)

    status = command("status", "Get the current state of a run.")
    wait = command("wait", "Wait for a run to reach a terminal state.")
    stop = command("stop", "Request that a run stop.")
    for sub in (status, wait, stop):
        sub.add_argument("--run-id", type=int, required=True)
    wait.add_argument("--timeout", metavar="SECONDS", type=_timeout)

    read = command("read", "Read a record or list records.")
    read.add_argument("--record", choices=sorted(RECORD_KEYS), required=True)
    for field in sorted({key for keys in RECORD_KEYS.values() for key in keys}):
        textual = field in {"name", "version_id", "sample_id"}
        read.add_argument("--" + field.replace("_", "-"), type=str if textual else int)
    for field in PAGE_KEYS:
        read.add_argument("--" + field, type=int)

    judge = command("judge", "Append a judgment with optional evidence.")
    judge.add_argument("--body", required=True)
    judge.add_argument("--corrects-id", type=int)
    judge.add_argument("--evidence", type=parse_json)

    delete = command("delete-checkpoint-state", "Delete the retained state of a checkpoint.")
    delete.add_argument("--checkpoint-id", type=int, required=True)

    recover = command("recover-run", "Recover an unconfirmed launch and choose which protections to retain.")
    protect = command("protect-checkpoints", "Keep retained checkpoints protected under the specified run.")
    release = command("release-protection", "Release the specified run's administrative protections.")
    for sub in (recover, protect, release):
        sub.add_argument("--target", type=parse_json, required=True)
        sub.add_argument("--actor", required=True)
        sub.add_argument("--reason", required=True)
        sub.add_argument("--evidence", type=parse_json)
        sub.add_argument("--isolated-legacy-launches", type=parse_json)
    recover.add_argument("--decision", required=True)
    recover.add_argument("--retain-input-protections", type=parse_json)
    recover.add_argument("--retain-continuation", type=parse_json)
    recover.add_argument("--capture-output", type=parse_json)
    protect.add_argument("--checkpoint-ids", type=parse_json, required=True)
    release.add_argument("--checkpoint-ids", type=parse_json)
    release.add_argument("--release-continuation", type=parse_json)
    return parser


def _load_config(path: Path) -> dict:
    fields = load_start_config(path)
    if unknown := fields.keys() - _START_OPTIONS.keys():
        names = ", ".join(sorted(unknown))
        raise Error("invalid_request", f"The start configuration contains unsupported fields {names}.")
    return fields


def _load_prediction(prediction: object) -> dict:
    required = {"component_name", "version_id", "sample_id", "split", "path"}
    if not isinstance(prediction, dict) or prediction.keys() != required:
        raise Error("invalid_request", "A CLI prediction requires component_name, version_id, sample_id, split and path.")
    options = prediction.copy()
    path = options.pop("path")
    if not isinstance(path, str) or not path or "\x00" in path:
        raise Error("invalid_request", "The prediction path must be a nonempty file path.")
    try:
        options["content"] = Path(path).read_bytes()
    except OSError as error:
        raise Error("invalid_request", f"Cannot read the prediction file {path} ({error}).") from error
    return options


def _export_blobs(directory: Path, blobs: Mapping[str, bytes | None]) -> None:
    retained = {digest: content for digest, content in blobs.items() if content is not None}
    if not retained:
        return
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix=".automl-") as staging:
        for digest, content in retained.items():
            path = Path(staging) / digest
            path.write_bytes(content)
            path.replace(directory / digest)


def _run(arguments: argparse.Namespace) -> None:
    fields = vars(arguments).copy()
    operation = fields.pop("operation").replace("-", "_")
    if operation in {"migrate_sqlite", "quiesce"}:
        allowed = {"source", "destination"} if operation == "migrate_sqlite" else {"store"}
        if fields.keys() - allowed:
            raise Error("invalid_request", "Unexpected options for Store maintenance.")
        if operation == "migrate_sqlite":
            from .experiment.migration import migrate_sqlite_store
            report = migrate_sqlite_store(fields["source"], fields["destination"])
        else:
            from .experiment.database import Database
            database = Database(fields.get("store", "data/store"))
            database.quiesce()
            report = {"store": str(database.root), "quiesced": True}
        try:
            _print_json(report, sys.stdout)
        except OSError as error:
            raise Error("output_error", f"Cannot write maintenance result ({error}).", result=report) from error
        return
    store_dir = fields.pop("store", "data/store")
    read_only = fields.pop("read_only", False)
    blob_dir = fields.pop("blob_dir", None)
    request = {"request_id": fields.pop("request_id")} if "request_id" in fields else {}

    if read_only and operation not in _READ_ONLY_OPERATIONS:
        raise Error("invalid_request", f"The {operation} operation requires a writable store.")
    if not read_only and not request and operation != "read":
        raise Error("invalid_request", "A writable store operation requires --request-id.")
    if operation == "start":
        if "config" in fields:
            path = fields.pop("config")
            if fields:
                raise Error("invalid_request", "Use --config or individual start fields.")
            fields = _load_config(path)
        if {"plan", "components"} - fields.keys():
            raise Error("invalid_request", "The start operation requires plan and components.")
        if fields.get("prediction") is not None:
            fields["prediction"] = _load_prediction(fields["prediction"])
        fields["project_root"] = Path.cwd()

    store = Store(store_dir, read_only=read_only)
    result = getattr(store, operation)(**request, **fields)
    try:
        if blob_dir is not None:
            destination = f"blobs to {str(blob_dir)!r}"
            _export_blobs(blob_dir, result.blobs)
        destination = "JSON to standard output"
        _print_json(result.payload, sys.stdout)
    except OSError as error:
        recorded_request = request.get("request_id") if not read_only else None
        raise Error(
            "output_error", f"Cannot write {destination} ({error}).",
            acceptance="accepted" if recorded_request is not None else "unrecorded",
            operation=operation, request_id=recorded_request, result=result.payload,
        ) from error


def _print_json(value, stream):
    text = json_text(value) + "\n"
    if stream is sys.__stdout__:
        # Finish the write here. A failed flush of Python's global buffer
        # would otherwise be retried on exit, replacing the CLI exit code.
        stream.flush()
        with open(stream.fileno(), "wb", closefd=False) as output:
            output.write(text.encode("utf-8"))
    elif hasattr(stream, "buffer"):
        stream.buffer.write(text.encode("utf-8"))
        stream.buffer.flush()
    else:
        stream.write(text)
        stream.flush()


def main(argv: Sequence[str] | None = None) -> int:
    try:
        _run(_parser().parse_args(argv))
    except Error as error:
        _print_json(error.as_dict(), sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
