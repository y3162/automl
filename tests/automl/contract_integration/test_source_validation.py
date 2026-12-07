import io
import zipfile

import pytest

from automl.experiment import Error, lifecycle

from .support import training


def test_archive_excludes_declared_corpus_targets_inside_source_and_recipes(workspace):
    project = workspace.project
    corpus = project / "src" / "corpus"
    corpus.mkdir()
    (corpus / "sample").write_bytes(b"external directory data")
    recipes = project / "recipes"
    recipes.mkdir()
    (recipes / "source.jsonl").write_bytes(b'{"seed": 1}\n')
    single = recipes / "external.bin"
    single.write_bytes(b"external file data")
    (project / "data" / "corpus").symlink_to("../src/corpus", target_is_directory=True)
    (project / "data" / "sample").symlink_to("../recipes/external.bin")
    (project / "src" / "corpus_helpers.py").write_text("""
from pathlib import Path

class Trainer:
    def __init__(self, settings):
        pass

    def run(self, components):
        assert Path("data/corpus/sample").read_bytes() == b"external directory data"
        assert Path("data/sample").read_bytes() == b"external file data"
""", encoding="utf-8")

    components = training()
    components[0]["class_name"] = "corpus_helpers.Trainer"
    run_id = workspace.start(components=components, external_corpora=[
        {"corpus_id": "directory", "path": "data/corpus"},
        {"corpus_id": "file", "path": "data/sample"},
    ])
    workspace.wait(run_id)
    record = workspace.reader.read(record="run", run_id=run_id)
    archive = record.blobs[record.payload["source_digest"]]
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        assert bundle.namelist() == [
            "recipes/source.jsonl", "src/corpus_helpers.py", "src/fixture_components.py",
        ]


@pytest.mark.parametrize("damage", ["missing", "wrong_digest"])
def test_writer_validates_the_source_blob_before_extraction(workspace, monkeypatch, damage):
    launch_writer = lifecycle.launch_writer
    workspace.store.judge(request_id="initialize", body="Create the test store.")
    launched = []

    def damage_before_commit(database, run_id, request_id, links, launch_id):
        # Start holds the write lock while the detached writer waits for its run.
        launch_writer(database, run_id, request_id, links, launch_id)
        launched.append(lifecycle.launch_workspace(database.root, run_id, launch_id))
        blob, = database.blobs.iterdir()
        if damage == "missing":
            blob.unlink()
        else:
            blob.write_bytes(b"different source")

    monkeypatch.setattr(lifecycle, "launch_writer", damage_before_commit)
    run_id = workspace.start()
    outcome = workspace.wait(run_id, state="failed")
    assert outcome["stages"] == [{"kind": "train", "state": "skipped"}]
    assert workspace.log(run_id, "stdout") == workspace.log(run_id, "stderr") == b""
    directory, = launched
    assert not (directory / "project").exists()
    with pytest.raises(Error) as error:
        workspace.reader.read(record="run", run_id=run_id)
    assert error.value.code == "invalid_store"
