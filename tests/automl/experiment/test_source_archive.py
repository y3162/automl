"""Deterministic source, private extraction, and frozen component resolution."""

import hashlib
import io
import os
import struct
import zipfile
from zlib import crc32

import pytest

from automl.experiment.source import (
    _zip,
    capture_source,
    extract_source,
    install_external_corpora,
    resolve_external_corpora,
    verify_components,
)
from automl.experiment.values import Error
from automl.paths import store_work_directory


def _file(project, name, content):
    path = project / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_source_has_deterministic_zip_headers_and_order(tmp_path):
    project = tmp_path / "project"
    other = tmp_path / "other"
    store = tmp_path / "store"
    files = {
        "src/z.py": b"worktree edit",
        "src/a/b.py": b"nested",
        "src/a-.py": b"",
        "src/部品.py": b"local source",
        "recipes/generated.jsonl": b'{"seed": 7}\n',
    }
    for name, content in files.items():
        _file(project, name, content)
    for name, content in reversed(files.items()):
        path = _file(other, name, content)
        path.chmod(0o755)
        os.utime(path, (0, 0))
    archive = capture_source(project, store)
    assert archive == capture_source(other, store)

    local_header = struct.Struct("<4s5H3I2H")
    central_header = struct.Struct("<4s6H3I5H2I")
    end_record = struct.Struct("<4s4H2IH")
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        assert bundle.namelist() == sorted(files)
        offset = bundle.start_dir
        for member in bundle.infolist():
            filename = member.filename.encode("utf-8")
            content = files[member.filename]
            metadata = (1 << 11, zipfile.ZIP_STORED, 0, 33, crc32(content),
                        len(content), len(content), len(filename), 0)

            local = local_header.unpack_from(archive, member.header_offset)
            assert local[0] == b"PK\x03\x04"
            assert local[2:] == metadata
            start = member.header_offset + local_header.size
            assert archive[start:start + len(filename)] == filename
            assert bundle.read(member) == content

            central = central_header.unpack_from(archive, offset)
            assert central[0] == b"PK\x01\x02"
            assert central[3:12] == metadata
            assert central[12:] == (0, 0, 0, 0, member.header_offset)
            start = offset + central_header.size
            offset = start + len(filename)
            assert archive[start:offset] == filename
        assert end_record.unpack_from(archive, offset) == (
            b"PK\x05\x06", 0, 0, len(files), len(files),
            offset - bundle.start_dir, bundle.start_dir, 0,
        )
        assert offset + end_record.size == len(archive)

    _file(project, "src/z.py", b"another edit")
    digest = hashlib.sha256(archive).digest()
    assert hashlib.sha256(capture_source(project, store)).digest() != digest


def test_source_excludes_links_environment_history_store_and_non_files(tmp_path):
    project = tmp_path / "project"
    source = _file(project, "src/component.py", b"answer = 42")
    excluded = (
        ".env", "src/.env", "data/store/store.sqlite",
        "src/__pycache__/component.pyc", "src/.git/HEAD",
        "src/environment/pyvenv.cfg", "src/environment/executable",
        ".venvs/active/file.py", ".git/history", "recipes/.env",
        "data/external_corpus/sample",
    )
    for name in excluded:
        _file(project, name, b"outside the source snapshot")
    store = project / "src" / "store"
    _file(store, "store.sqlite", b"store")
    _file(store_work_directory(store), "private/project/writer-state", b"work")
    (project / "src" / "link.py").symlink_to(source)
    (project / "src" / "linked_dir").symlink_to(project / "data", target_is_directory=True)
    os.mkfifo(project / "src" / "pipe")

    archive = capture_source(project, store)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        assert bundle.namelist() == ["src/component.py"]
    first = tmp_path / "first"
    second = tmp_path / "second"
    extract_source(archive, first)
    extract_source(archive, second)
    _file(first, "src/component.py", b"runtime edit")
    assert (second / "src" / "component.py").read_bytes() == source.read_bytes() == b"answer = 42"
    assert capture_source(project, store) == archive


@pytest.mark.parametrize("archive", [b"bad zip", _zip([("../escape", b"bad")])])
def test_invalid_source_archive_cannot_escape_private_extraction(tmp_path, archive):
    with pytest.raises(Error) as error:
        extract_source(archive, tmp_path / "private")
    assert error.value.code == "invalid_store"
    assert not (tmp_path / "escape").exists()


def test_external_relative_symlink_targets_are_pinned_at_resolution(tmp_path):
    project = tmp_path / "project"
    outside = _file(tmp_path, "original/sample", b"first")
    alternative = _file(tmp_path, "other/sample", b"second")
    _file(project, "src/component.py", b"data")
    data = project / "data"
    data.mkdir()
    corpus = data / "input"
    corpus.symlink_to("../../original", target_is_directory=True)
    file_link = data / "single"
    file_link.symlink_to(corpus / "sample")
    assert resolve_external_corpora(project, []) == {}
    links = resolve_external_corpora(project, [
        {"corpus_id": "corpus", "path": "data/input"},
        {"corpus_id": "file", "path": "data/single"},
    ])
    assert links == {"data/input": str(outside.parent), "data/single": str(outside)}
    corpus.unlink()
    corpus.symlink_to(alternative.parent)

    tree = tmp_path / "private"
    extract_source(capture_source(project, tmp_path / "store"), tree)
    assert not (tree / "data").exists()
    install_external_corpora(tree, links)
    assert (tree / "data" / "input").is_symlink()
    assert (tree / "data" / "input" / "sample").read_bytes() == b"first"
    assert (tree / "data" / "single").read_bytes() == b"first"
    assert (corpus / "sample").read_bytes() == b"second"


@pytest.mark.parametrize("paths", [
    ["src/corpus"], ["/data/corpus"], ["data"], ["data/../corpus"],
    ["data//corpus"], ["data/corpus/"], ["data/a", "data/a-other", "data/a/sample"],
])
def test_invalid_external_paths_are_rejected_before_resolution(tmp_path, paths):
    with pytest.raises(Error) as error:
        resolve_external_corpora(tmp_path, [{"path": path} for path in paths])
    assert error.value.code == "invalid_request"


@pytest.mark.parametrize("kind", ["missing", "broken", "regular", "loop", "pipe"])
def test_external_path_must_be_a_resolved_file_or_directory_link(tmp_path, kind):
    data = tmp_path / "data"
    data.mkdir()
    link = data / "corpus"
    if kind == "regular":
        link.touch()
    elif kind == "broken":
        link.symlink_to("missing")
    elif kind == "loop":
        link.symlink_to(link.name)
    elif kind == "pipe":
        os.mkfifo(data / "pipe")
        link.symlink_to("pipe")
    with pytest.raises(Error) as error:
        resolve_external_corpora(tmp_path, [{"corpus_id": "fake", "path": "data/corpus"}])
    assert error.value.code == "invalid_config"


def _verify(project, tmp_path, reference, *, links=None):
    archive = capture_source(project, tmp_path / "store")
    verify_components(archive, [
        {"name": "probe", "role": "trainer", "class_name": reference, "settings": {"seed": 9, "label": "部品"}},
    ], links or {}, work_dir=tmp_path / "work")


def test_probe_pins_frozen_src_cwd_and_writer_automl_without_construction(tmp_path, monkeypatch):
    project = tmp_path / "project"
    outside = _file(tmp_path, "corpus", b"fixture")
    _file(tmp_path, "shadow/component_ns/nested/probe.py", b"raise RuntimeError('live import')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "shadow"))
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    _file(project, "src/automl/__init__.py", b"raise RuntimeError('archived automl loaded')")
    _file(project, "src/component_ns/nested/helper.py", b"FLAG = True")
    _file(project, "recipes/marker", b"recipe")
    _file(project, "src/component_ns/nested/probe.py", b"""
from pathlib import Path
from automl.experiment.values import Error
from .helper import FLAG

assert FLAG
assert Path("recipes/marker").read_bytes() == b"recipe"
assert Path("data/corpus").read_bytes() == b"fixture"
assert Path(__file__).is_relative_to(Path.cwd() / "src")

class Worker:
    def __init__(self, settings):
        raise RuntimeError("construction belongs to the execution child")
""")
    _verify(project, tmp_path, "component_ns.nested.probe.Worker", links={"data/corpus": str(outside)})
    assert list((tmp_path / "work").iterdir()) == []


@pytest.mark.parametrize(("source", "reference"), [
    (b"", "probe.Worker"),
    (b"", "pathlib.Path"),
    (b"Worker = 1", "probe.Worker"),
    (b"from pathlib import Path as Worker", "probe.Worker"),
    (b"class Worker:\n    def __init__(self): pass\n", "probe.Worker"),
    (b"raise SystemExit(0)", "probe.Worker"),
])
def test_probe_rejects_unresolved_frozen_components(tmp_path, source, reference):
    project = tmp_path / "project"
    _file(project, "src/probe.py", source)
    with pytest.raises(Error) as error:
        _verify(project, tmp_path, reference)
    assert error.value.code == "invalid_config"
    assert list((tmp_path / "work").iterdir()) == []
