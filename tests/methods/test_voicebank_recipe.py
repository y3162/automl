import hashlib
import json
import shutil
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from io import BytesIO
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from speech_numeric_assertions import assert_finite_close

from automl.experiment import Experiment, Store, load_start_config
from automl.experiment.values import json_text
from corpora.index import setup_audio
from methods.asr_guided_se.v1 import data as voicebank_data
from methods.asr_guided_se.v1.catalog import audit_catalog
from methods.asr_guided_se.v1.data import SNR_RECIPE, VoiceBankPairs, prepare_manifest, prepare_snr_manifest
from methods.asr_guided_se.v1.voicebank_recipe import open_source_path, render_pair


def test_local_recipe_reproduces_the_recorded_version_and_changes_only_the_shift(tmp_path):
    recipe = tmp_path / SNR_RECIPE
    recipe.parent.mkdir()
    source = Path(__file__).resolve().parents[2]
    shutil.copyfile(source / SNR_RECIPE, recipe)
    work = tmp_path / "data/mock/work"
    work.mkdir(parents=True)
    (tmp_path / "data/work").symlink_to(work, target_is_directory=True)

    minus15 = prepare_snr_manifest(tmp_path, -15.0)
    assert minus15.name == "voicebank_m15db.jsonl"
    expected_manifest_sha = "b0d4e0bc29a3cbe3a951d07bb29a96c9b872a69ed9c647abf273d5c0c1b6f98c"
    assert hashlib.sha256(minus15.read_bytes()).hexdigest() == expected_manifest_sha
    parameters = {"recipe": str(SNR_RECIPE), "snr_shift_db": -15, "sha256": expected_manifest_sha}
    expected_rows, provenance = VoiceBankPairs(parameters, root=tmp_path)._read_run_manifest()
    assert len(expected_rows) == 12_396 and provenance["kind"] == "snr_recipe"
    assert provenance["manifest_sha256"] == expected_manifest_sha
    minus10 = prepare_snr_manifest(tmp_path, -10)
    assert minus10.name == "voicebank_m10db.jsonl"
    splits = Counter()
    with minus15.open() as a, minus10.open() as b:
        for original, shifted in zip(map(json.loads, a), map(json.loads, b), strict=True):
            assert original.pop("snr_shift_db") == -15
            assert shifted.pop("snr_shift_db") == -10
            assert original == shifted
            splits[original["split"]] += 1
    assert splits == {"train": 11572, "test": 824}

    directory = Path("configs/asr_guided_se/v1/ablation")
    shutil.copytree(source / directory, tmp_path / directory)
    ablations = [(False, False, False), (True, False, False), (False, True, False), (False, False, True),
                 (True, True, False), (True, False, True), (False, True, True), (True, True, True)]
    for path, enabled in zip(sorted((tmp_path / directory).glob("A*.yaml")), ablations, strict=True):
        config = load_start_config(path)
        assert config["plan"] == "train"
        assert {item["corpus_id"] for item in config["external_corpora"]} == {
            "vctk_0_80", "demand_48khz", "babble", "ssn",
        }
        parts = {item["name"]: item for item in config["components"]}
        assert parts["dataset"]["settings"]["sha256"] == expected_manifest_sha
        assert parts["dataset"]["settings"]["recipe"] == str(SNR_RECIPE)
        assert parts["dataset"]["settings"]["snr_shift_db"] == -15
        guidance = parts["model"]["settings"]["guidance"]
        assert (guidance["asr_features_enabled"], guidance["tdt_loss_enabled"], guidance["error_weight_enabled"]) == enabled
        assert parts["validation"]["settings"] == {"split": "test", "limit": None, "test_material": True,
                                                  "device": "cuda"}
        assert parts["trainer"]["settings"]["train_split"] == "train"
        assert parts["trainer"]["settings"]["micro_batch_size"] == (4 if path.stem in {"A1", "A3", "A5"} else 8)
    with recipe.open("r+") as stream:
        duplicated = stream.readline()
        stream.seek(0, 2)
        stream.write(duplicated)
    with pytest.raises(ValueError, match="Duplicate VoiceBank sample ID"):
        prepare_snr_manifest(tmp_path, -15)
    assert hashlib.sha256(minus15.read_bytes()).hexdigest() == expected_manifest_sha
    staged = tmp_path / "recipes/mismatched.jsonl"
    shutil.copyfile(minus10, staged)
    dataset = VoiceBankPairs({"manifest": "recipes/mismatched.jsonl", "sha256": expected_manifest_sha}, root=tmp_path)
    with pytest.raises(ValueError, match="manifest checksum mismatch"):
        dataset.open_for_run("dataset")


def test_source_paths_follow_corpus_links_and_explicit_recordings_root(tmp_path):
    corpora = tmp_path / "data/corpora"
    corpora.mkdir(parents=True)
    for name, corpus_id in (("VCTK", "vctk_0_80"), ("DEMAND48", "demand_48khz"),
                            ("Babble", "babble"), ("SSN", "ssn")):
        original = tmp_path / "recordings" / name
        original.mkdir(parents=True)
        (corpora / corpus_id).symlink_to(original, target_is_directory=True)
        source = {"asset": f"corpora/{name}/clip.wav"}
        for root in (corpora, original.parent):
            with open_source_path(root, source) as path:
                assert path == original / "clip.wav"


def _row(uid="utterance", split="train", **fields):
    row = dict(id=uid, split=split, clean="clean.wav", noisy="noisy.wav",
               clean_sha256="0" * 64, noisy_sha256="1" * 64, transcript=uid)
    return row | fields


def _write(path, *rows):
    content = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def test_prepare_manifest_checks_candidate_before_replacing_a_valid_manifest(tmp_path, monkeypatch):
    import soundfile as sf

    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/store"))
    corpus = tmp_path / "voicebank"
    protected = Event()
    open_corpus, digest = voicebank_data.open_corpus, voicebank_data._digest

    @contextmanager
    def track_read_context(*args, **kwargs):
        with open_corpus(*args, **kwargs) as bound:
            protected.set()
            try:
                yield bound
            finally:
                protected.clear()

    def check_source_is_bound(path):
        if path.is_relative_to(corpus):
            assert protected.is_set()
        return digest(path)

    monkeypatch.setattr(voicebank_data, "open_corpus", track_read_context)
    monkeypatch.setattr(voicebank_data, "_digest", check_source_is_bound)

    def add_pair(subset, uid):
        for kind in ("clean", "noisy"):
            directory = corpus / f"{kind}_{subset}_wav"
            directory.mkdir(parents=True, exist_ok=True)
            sf.write(directory / f"{uid}.wav", [0.5, -0.5], 16000, subtype="PCM_16")
        (corpus / f"log_{subset}.txt").write_text(f"{uid} bus 10\n")
        transcript = corpus / f"{subset}_txt"
        transcript.mkdir(exist_ok=True)
        (transcript / f"{uid}.txt").write_text(f"{subset} recording\n")

    add_pair("trainset_28spk", "p001_001")
    setup_audio(tmp_path, {"voicebank_demand": corpus}, jobs=1)
    published = prepare_manifest(tmp_path)
    assert published == tmp_path / "recipes/voicebank28.jsonl"
    original = published.read_bytes()
    dataset = VoiceBankPairs.build({}, root=tmp_path)
    version = dataset.create_version("prepared")
    assert version == hashlib.sha256(original).hexdigest()

    def register(component_name, definition):
        assert component_name == "dataset"
        canonical = {key: value for key, value in definition.items() if key != "version_id"}
        assert definition["version_id"] == hashlib.sha256(json_text(canonical).encode("utf-8")).hexdigest()
        assert definition["version_id"] != version  # The legacy catalog uses the file digest.
        assert definition["recipe"]["paired_corpus_id"] == "voicebank_demand"
        corpus_input, = definition["version_inputs"]
        assert corpus_input["corpus_id"] == "voicebank_demand"
        sample, = definition["samples"]
        assert sample["sample_id"] == "p001_001" and sample["split"] == "train"
        assert len(sample["sample_inputs"]) == 2
        return definition["version_id"]

    monkeypatch.setattr(voicebank_data.runtime, "register_version", register)
    monkeypatch.setattr(voicebank_data.runtime, "record_log", lambda name, data: None)
    assert dataset.open_for_run("dataset")[1].sample_ids("train") == ["p001_001"]

    add_pair("testset", "p001_001")
    setup_audio(tmp_path, {"voicebank_demand": corpus}, jobs=1)
    with pytest.raises(ValueError, match="Duplicate VoiceBank sample ID 'p001_001'"):
        prepare_manifest(tmp_path)
    assert published.read_bytes() == original
    assert list(published.parent.iterdir()) == [published]
    assert dataset.open_version(version).sample_ids("train") == ["p001_001"]


def test_prepared_default_and_moved_manifest_have_the_same_public_version(tmp_path, monkeypatch, store_directory):
    import soundfile as sf

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    project = tmp_path / "project"
    source = Path(__file__).resolve().parents[2] / "src"
    for package in ("methods", "corpora"):
        shutil.copytree(source / package, project / "src" / package, ignore=shutil.ignore_patterns("__pycache__"))
    (project / "src/read_pairs.py").write_text('''\
from automl import runtime


class UnusedModel:
    def __init__(self, settings):
        pass


class ReadPairs:
    def __init__(self, settings):
        self.definition = settings.get("definition")

    def run(self, components):
        if self.definition is not None:
            runtime.register_version("dataset", self.definition)
            return
        version_id, pairs = components["dataset"].open_for_run("dataset")
        for position, sample in enumerate(pairs.iter_samples(split="train"), 1):
            runtime.record_usage(0, position, version_id, sample.sample_id, {
                "waves": [track.tolist() for track in sample.data],
                "transcript": sample.metadata["transcript"],
            })
''', encoding="utf-8")
    corpus = tmp_path / "voicebank"
    for name, value in [("clean", .25), ("noisy", .5)]:
        directory = corpus / f"{name}_trainset_28spk_wav"
        directory.mkdir(parents=True)
        sf.write(directory / "p001_001.wav", [value, -value], 16000, subtype="PCM_16")
    (corpus / "log_trainset_28spk.txt").write_text("p001_001 bus 10\n", encoding="utf-8")
    (corpus / "trainset_28spk_txt").mkdir()
    (corpus / "trainset_28spk_txt/p001_001.txt").write_text("original transcript\n", encoding="utf-8")
    setup_audio(project, {"voicebank_demand": corpus}, jobs=1)
    manifest = prepare_manifest(project)
    original = manifest.read_bytes()
    sha = hashlib.sha256(original).hexdigest()
    (manifest.parent / ".automl-preparing-partial").write_bytes(b"a concurrent preparation candidate")
    store = Store(store_directory)

    def submit(writer, request_id, settings, corpus_path, *, definition=None):
        return writer.start(
            request_id=request_id, project_root=project, plan="train",
            external_corpora=[{"corpus_id": "voicebank_demand", "path": corpus_path}],
            components=[
                {"name": "trainer", "role": "trainer", "class_name": "read_pairs.ReadPairs",
                 "settings": {"definition": definition} if definition is not None else {}},
                {"name": "model", "role": "model", "class_name": "read_pairs.UnusedModel"},
                {"name": "dataset", "role": "data", "class_name": "methods.asr_guided_se.v1.data.VoiceBankPairs",
                 "settings": settings},
            ],
        ).payload["run_id"]

    def run(request_id, settings, input_path=None, input_bytes=None, *, corpus_path="data/corpora/voicebank_demand"):
        run_id = submit(store, request_id, settings, corpus_path)
        state = store.wait(request_id=request_id + "-wait", run_id=run_id, timeout=90).payload
        reader = Store(store_directory, read_only=True)
        logs = reader.read(record="logs", run_id=run_id).payload["logs"]
        if state["state"] != "succeeded":
            stderr = next(item for item in logs if item["name"] == "stderr")
            diagnostic = reader.read(record="log", log_id=stderr["log_id"]).blobs[stderr["digest"]]
            pytest.fail(f"{state!r}\n{diagnostic.decode('utf-8', errors='replace')}")
        record = reader.read(record="run", run_id=run_id)
        with ZipFile(BytesIO(record.blobs[record.payload["source_digest"]])) as frozen:
            assert "recipes/.automl-preparing-partial" not in frozen.namelist()
            if input_path is not None:
                assert frozen.read(input_path) == input_bytes
            else:
                assert not any(name.startswith("recipes/") for name in frozen.namelist())
        usage, = reader.read(record="usages", run_id=run_id).payload["usages"]
        inputs = [log["log_id"] for log in logs if log["name"] == "dataset-input-dataset"]
        if input_path is not None:
            log_id, = inputs
            log = reader.read(record="log", log_id=log_id)
            assert json.loads(log.blobs[log.payload["digest"]]) == {
                "kind": "manifest", "path": input_path, "version_id": usage["version_id"],
                "manifest_sha256": hashlib.sha256(input_bytes).hexdigest(),
            }
        else:
            assert inputs == []
        assert usage["sample_id"] == "p001_001"
        assert usage["conditions"]["waves"] == [[.5, -.5], [1., -1.]]
        return usage

    default = run("default-manifest", {"sha256": sha}, "recipes/voicebank28.jsonl", original)
    alias = "recipes/relocated/pairs.jsonl"
    (project / alias).parent.mkdir()
    manifest.rename(project / alias)
    moved = run("renamed-manifest", {"manifest": alias, "sha256": sha}, alias, original)
    assert moved["version_id"] == default["version_id"]
    version = Store(store_directory, read_only=True).read(record="version", version_id=default["version_id"]).payload
    assert version["recipe"]["pairs"] == [json.loads(original)]
    assert version["run_id"] == default["run_id"]

    changed = (json.dumps(json.loads(original) | {"transcript": "updated transcript"}) + "\n").encode("utf-8")
    (project / alias).write_bytes(changed)
    updated = run("changed-manifest", {"manifest": alias}, alias, changed)
    assert updated["version_id"] != default["version_id"]
    assert updated["conditions"]["transcript"] == "updated transcript"

    (project / alias).unlink()
    (project / "data/corpora/voicebank_demand").unlink()
    (project / "data/recordings").symlink_to(corpus, target_is_directory=True)
    reused = run("retained-version", {"version_id": default["version_id"]}, corpus_path="data/recordings")
    assert reused["version_id"] == default["version_id"]
    assert reused["conditions"] == default["conditions"]

    # The recipe and its ID agree. A separate importer gave the sample a different split.
    inconsistent = {k: v for k, v in version.items() if k not in ("commit_order", "run_id", "component_name")}
    sample, = inconsistent["samples"]
    inconsistent["samples"] = [sample | {"split": "test"}]
    imported = Store(tmp_path / "imported-store")
    imported_id = submit(imported, "import-version", {}, "data/recordings", definition=inconsistent)
    assert imported.wait(request_id="import-wait", run_id=imported_id, timeout=90).payload["state"] == "succeeded"
    requested = submit(imported, "open-inconsistent-version", {"version_id": version["version_id"]}, "data/recordings")
    status = imported.wait(request_id="open-wait", run_id=requested, timeout=90).payload
    assert status["state"] == "failed"
    reason = status["stages"][0]["reason"]
    assert f"VoiceBank version {version['version_id']} has an inconsistent registered definition" in reason
    reader = Store(tmp_path / "imported-store", read_only=True)
    assert reader.read(record="usages", run_id=requested).payload["usages"] == []
    saved = reader.read(record="version", version_id=version["version_id"]).payload
    assert saved["samples"][0]["split"] == "test"
    assert saved["recipe"]["pairs"][0]["split"] == "train"


@pytest.mark.parametrize("setting", ["manifest", "corpus"])
def test_voicebank_admission_rejects_absolute_and_outside_paths(tmp_path, setting):
    manifest = tmp_path / "pairs.jsonl"
    _write(manifest, _row())
    for outside in (str(tmp_path / "present"), "../other", ""):
        settings = {"manifest": manifest.name, "corpus": "recordings"} | {setting: outside}
        with pytest.raises(ValueError, match=rf"VoiceBank {setting} requires a project-relative path"):
            VoiceBankPairs.resolve_settings(settings, tmp_path)
        with pytest.raises(ValueError, match=rf"VoiceBank {setting} requires a project-relative path"):
            VoiceBankPairs.build(settings, root=tmp_path)


def _snr_pair(root):
    import soundfile as sf

    links = root / "data/corpora"
    links.mkdir(parents=True)
    sources, paths = {}, {}
    for kind, name, corpus_id, value in (("speech", "VCTK", "vctk_0_80", 0.25),
                                          ("noise", "Babble", "babble", 0.125)):
        directory = root / "recordings" / name
        directory.mkdir(parents=True)
        path = directory / "clip.wav"
        sf.write(path, [value] * 480, 48000, subtype="PCM_16")
        (links / corpus_id).symlink_to(directory, target_is_directory=True)
        sources[kind] = dict(asset=f"corpora/{name}/clip.wav", start=0, end=480, channel=0,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        paths[kind] = path
    manifest = root / "snr.jsonl"
    row = dict(id="utterance", split="test", transcript="original", sources=sources,
               clean_gain=1, noise_gain=1, clean_scale=1, snr_shift_db=0)
    settings = {"manifest": manifest.name, "corpus": "data/corpora"}
    return settings, manifest, row, paths


@pytest.mark.parametrize("replace_file", [False, True], ids=["rewrite", "replace"])
def test_recipe_uses_verified_snapshot_and_checks_later_reads(tmp_path, monkeypatch, replace_file):
    import soundfile as sf

    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/store"))
    settings, manifest, row, paths = _snr_pair(tmp_path)
    version = _write(manifest, row)
    dataset = VoiceBankPairs.build(settings, root=tmp_path)
    assert dataset.create_version("recipe") == version
    assert not (tmp_path / "data/work/corpus_index.duckdb").exists()
    dataset.verify_version(settings, tmp_path, version)
    view = dataset.open_version(version)
    clean, noisy = view.get_sample("utterance").data
    assert clean.shape == noisy.shape == (160,)
    assert clean[80].item() > 0.5
    assert_finite_close(clean, noisy * (2 / 3))

    speech = paths["speech"]
    original = speech.read_bytes()
    replacement = speech.with_name("replacement.wav")
    sf.write(replacement, [-0.25] * 480, 48000, subtype="PCM_16")
    decode = sf.SoundFile

    def replace_before_decode(stream, *args, **kwargs):
        if replacement.exists():
            if replace_file:
                replacement.replace(speech)
            else:
                speech.write_bytes(replacement.read_bytes())
                replacement.unlink()
        return decode(stream, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sf, "SoundFile", replace_before_decode)
        checked = view.get_sample("utterance").data
    assert not replacement.exists()
    assert_finite_close(checked, (clean, noisy), rtol=0, atol=0)
    with pytest.raises(ValueError, match="Audio checksum mismatch"):
        view.get_sample("utterance")
    speech.write_bytes(original)
    assert_finite_close(view.get_sample("utterance").data[0], clean, rtol=0, atol=0)


@pytest.mark.parametrize(("source_value", "gain", "message"), [
    (float("nan"), 1, "Non-finite values in decoded audio"),
    (float("inf"), 1, "Non-finite values in decoded audio"),
    (0.25, 1e40, "Non-finite values while mixing or converting VoiceBank utterance utterance"),
])
def test_recipe_rejects_nonfinite_source_or_mixed_audio(tmp_path, source_value, gain, message):
    import soundfile as sf

    settings, _, row, paths = _snr_pair(tmp_path)
    speech = paths["speech"]
    sf.write(speech, [source_value] * 480, 48000, subtype="FLOAT")
    row["sources"]["speech"]["sha256"] = hashlib.sha256(speech.read_bytes()).hexdigest()
    row["clean_gain"] = gain
    with pytest.raises(FloatingPointError, match=message):
        render_pair(tmp_path / settings["corpus"], row)


@pytest.mark.parametrize(("invalid", "message"), [
    ("span", "Invalid source span"),
    ("channel", "Invalid source channel 1"),
    ("rate", "Expected 48000 Hz"),
    ("format", "Unreadable audio"),
])
def test_logical_recipe_audit_and_external_readability_are_separate(tmp_path, monkeypatch, invalid, message):
    import soundfile as sf

    store = tmp_path / "data/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    settings, manifest, row, paths = _snr_pair(tmp_path)
    speech = paths["speech"]
    if invalid == "span":
        for source in row["sources"].values():
            source["end"] += 1
    elif invalid == "channel":
        row["sources"]["speech"]["channel"] = 1
    elif invalid == "rate":
        sf.write(speech, [0.25] * 480, 16000, subtype="PCM_16")
    else:
        speech.write_bytes(b"matching digest for an unreadable recording")
    row["sources"]["speech"]["sha256"] = hashlib.sha256(speech.read_bytes()).hexdigest()
    version = _write(manifest, row)
    dataset = VoiceBankPairs.build(settings, root=tmp_path)
    assert dataset.create_version("registered") == version
    view = dataset.open_version(version)
    assert view.sample_ids("test") == ["utterance"]

    displaced = speech.rename(speech.with_name("unmounted.wav"))
    with closing(sqlite3.connect(dataset.catalog)) as db:
        assert audit_catalog(store, db) == {version: {"utterance"}}
    displaced.rename(speech)
    with pytest.raises(ValueError, match=message):
        dataset.verify_version(settings, tmp_path, version)
    with pytest.raises(ValueError, match=message):
        view.get_sample("utterance")


@pytest.mark.parametrize(("samples", "message"), [
    ([[0.125, 0.25], [0.125, 0.25]], "Expected nonempty mono audio"),
    ([0.125] * 3, "Waveform lengths differ"),
])
def test_paired_waves_validate_format_and_resampled_length(tmp_path, monkeypatch, samples, message):
    import soundfile as sf

    store = tmp_path / "data/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    manifest = tmp_path / "pairs.jsonl"
    settings = {"manifest": manifest.name, "corpus": "."}
    hashes = {}
    for name, values, rate in (("clean", [0.25], 8000), ("noisy", samples, 16000)):
        path = tmp_path / (name + ".wav")
        sf.write(path, values, rate, subtype="PCM_16")
        hashes[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    version = _write(manifest, _row(**hashes))
    dataset = VoiceBankPairs.build(settings, root=tmp_path)
    assert dataset.create_version("registered") == version
    with pytest.raises(ValueError, match=message):
        dataset.verify_version(settings, tmp_path, version)
    with pytest.raises(ValueError, match=message):
        dataset.open_version(version).get_sample("utterance")


def test_voicebank_registration_validates_before_publishing_and_retries(tmp_path, monkeypatch):
    store = tmp_path / "data/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    experiment = Experiment(store)
    experiment.branch()
    manifest = tmp_path / "pairs.jsonl"
    settings = {"manifest": manifest.name, "corpus": "recordings"}
    dataset = VoiceBankPairs.build(settings, root=tmp_path)
    for rows, message in [
        ([_row(), _row(split="other")], "Duplicate VoiceBank sample ID"),
        ([_row(split="   ")], "nonempty strings"),
        ([_row(noisy="../noisy.wav")], "asset path"),
        ([_row(transcript=None)], "transcript"),
        ([_row(clean_sha256="")], "digest"),
        ([], "Empty VoiceBank manifest"),
    ]:
        digest = _write(manifest, *rows)
        with pytest.raises(ValueError, match=message):
            dataset.create_version("create")
        with pytest.raises(KeyError, match="Unregistered dataset version"):
            dataset.open_version(digest)
    assert experiment.verify()["ready"]
    expected = _write(manifest, _row())
    assert dataset.create_version("create") == expected
    # A resend returns the original successful version even across build(), after the input disappeared.
    manifest.unlink()
    assert VoiceBankPairs.build(settings, root=tmp_path).create_version("create") == expected
    assert experiment.verify()["ready"]
    # Old catalog data with no version receipt/table is not silently reconstituted.
    with sqlite3.connect(dataset.catalog) as db:
        db.execute("DROP TABLE versions")
    assert not experiment.verify()["ready"]
    with pytest.raises(ValueError, match="Incomplete dataset version registration"):
        dataset.open_version(expected)


def test_a_later_good_version_does_not_hide_an_invalid_published_version(tmp_path, monkeypatch):
    store = tmp_path / "data/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    experiment = Experiment(store)
    experiment.branch()
    manifest = tmp_path / "pairs.jsonl"
    dataset = VoiceBankPairs.build({"manifest": manifest.name, "corpus": "recordings"}, root=tmp_path)
    _write(manifest, _row("old"))
    old = dataset.create_version("first")
    _write(manifest, _row("good"))
    good = dataset.create_version("later")
    # Reproduce the historical bad registration with a genuine content digest and its request/receipts.
    invalid = _write(manifest, _row("old"), _row("old"))
    shutil.copyfile(manifest, store / "inputs" / invalid)
    with sqlite3.connect(dataset.catalog) as db:
        db.execute("UPDATE versions SET id=? WHERE id=?", (invalid, old))
        db.execute("UPDATE requests SET version=? WHERE id='first'", (invalid,))
        db.execute("UPDATE catalog_receipts SET key=? WHERE kind='version' AND key=?", (invalid, old))
        db.execute("UPDATE catalog_receipts SET digest=? WHERE kind='request' AND key='first'", (invalid,))
    assert dataset.open_version(good).sample_ids("train") == ["good"]
    report = experiment.verify()
    assert not report["ready"]
    assert any(invalid in issue["reason"] and "Duplicate VoiceBank sample ID" in issue["reason"]
               for issue in report["issues"])
    with pytest.raises(ValueError, match="Duplicate VoiceBank sample ID"):
        dataset.open_version(invalid)


def test_voicebank_opens_only_registered_manifests_and_requires_the_retained_input(tmp_path, monkeypatch):
    store = tmp_path / "data/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    (store / "inputs").mkdir(parents=True)
    manifest = tmp_path / "pairs.jsonl"
    version = _write(manifest, _row())
    retained = store / "inputs" / version
    shutil.copyfile(manifest, retained)
    settings = {"manifest": manifest.name, "sha256": version, "corpus": "recordings"}
    dataset = VoiceBankPairs.build(settings, root=tmp_path)
    for op in (lambda: dataset.open_version(version),
               lambda: dataset.verify_version(settings, tmp_path, version)):
        with pytest.raises(KeyError, match="Unregistered dataset version"):
            op()
        assert not dataset.catalog.exists()
    manifest.unlink()  # Shared exact bytes can be registered explicitly.
    assert dataset.create_version("register") == version
    view = dataset.open_version(version)
    assert view.sample_ids("train") == ["utterance"]
    shutil.copyfile(retained, manifest)
    retained.unlink()
    for op in (lambda: dataset.open_version(version),
               lambda: dataset.verify_version(settings, tmp_path, version)):
        with pytest.raises(FileNotFoundError, match="Missing registered VoiceBank manifest"):
            op()
        assert not retained.exists()
    retained.write_text("corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        view.sample_ids("train")


def test_voicebank_lookup_rebuilds_from_registered_jsonl_and_preserves_split_order(tmp_path, monkeypatch):
    import soundfile as sf
    import torch

    original = tmp_path / "original"
    store = original / "data/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    exp = Experiment(store)
    exp.branch()
    audio = original / "recordings"
    audio.mkdir()
    for name, samples in (("clean", [0.25, -0.125]), ("noisy", [0.5, -0.25])):
        sf.write(audio / f"{name}.wav", samples, 16000, subtype="FLOAT")
    hashes = {name + "_sha256": hashlib.sha256((audio / f"{name}.wav").read_bytes()).hexdigest()
              for name in ("clean", "noisy")}
    pairs = [("z", "test"), ("d", "tuning-2"), ("b", "test"), ("a", "train"), ("m", "test")]
    manifest = original / "pairs.jsonl"
    version = _write(manifest, *[_row(uid, split, **hashes) for uid, split in pairs])
    settings = {"manifest": manifest.name, "corpus": audio.name}
    dataset = VoiceBankPairs.build(settings, root=original)
    assert dataset.create_version("pairs") == version
    manifest.unlink()
    dataset.verify_version(settings, original, version)
    assert exp.verify()["ready"]  # No run needs to have used this manifest.

    def assert_content(view):
        test_ids = view.sample_ids("test")
        assert test_ids == ["z", "b", "m"] and test_ids[:2] == ["z", "b"]
        assert [s.sample_id for s in view.iter_samples(split="tuning-2")] == ["d"]
        assert view.sample_ids("train") == ["a"]
        with pytest.raises(ValueError, match="Unknown VoiceBank split"):
            list(view.iter_samples(split="validation"))
        with pytest.raises(KeyError, match="missing"):
            view.get_sample("missing")
        sample = view.get_sample("b")
        assert sample.metadata == {"transcript": "b"}
        assert_finite_close(sample.data[0], torch.tensor([0.5, -0.25]))
        assert_finite_close(sample.data[1], torch.tensor([1.0, -0.5]))

    view = dataset.open_version(version)
    assert_content(view)
    index = view.index
    assert index.is_relative_to(original / "data/work")
    with sqlite3.connect(index) as db:
        db.execute("UPDATE samples SET split='train' WHERE id='z'")
    assert_content(view)
    with sqlite3.connect(index) as db:
        db.execute("UPDATE metadata SET version=?", ("9" * 64,))
    assert_content(dataset.open_version(version))
    index.write_bytes(b"abandoned partial index")
    assert_content(dataset.open_version(version))
    # Restore only the quiescent authoritative store and the required external WAVs.
    restored = tmp_path / "restored"
    restored_store = restored / "data/store"
    shutil.copytree(store, restored_store)
    shutil.copytree(audio, restored / audio.name)
    original.rename(tmp_path / "retired")
    assert not original.exists() and not (restored / "data/work").exists()
    monkeypatch.setenv("AUTOML_STORE", str(restored_store))
    restored_dataset = VoiceBankPairs.build(settings, root=restored)
    assert_content(restored_dataset.open_version(version))
    restored_dataset.verify_version(settings, restored, version)
    assert Experiment(restored_store, read_only=True).verify()["ready"]


@pytest.mark.parametrize("reopen_first", [False, True], ids=["held", "reopened"])
def test_voicebank_wal_changes_preserve_split_order_and_samples(tmp_path, monkeypatch, reopen_first):
    import soundfile as sf

    store = tmp_path / "data/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    manifest = tmp_path / "pairs.jsonl"
    rows = []
    levels = {"a": 0.125, "z": 0.25, "b": 0.375}
    for uid, level in levels.items():
        fields = {}
        for field, value in (("clean", level), ("noisy", 0.5)):
            wav = tmp_path / f"{uid}-{field}.wav"
            sf.write(wav, [value], 16000, subtype="PCM_16")
            fields[field] = wav.name
            fields[field + "_sha256"] = hashlib.sha256(wav.read_bytes()).hexdigest()
        rows.append(_row(uid, "train" if uid == "a" else "test", **fields))
    version = _write(manifest, *rows)
    dataset = VoiceBankPairs.build({"manifest": manifest.name, "corpus": "."}, root=tmp_path)
    assert dataset.create_version("pairs") == version
    index = dataset.open_version(version).index

    def assert_content(view):
        assert view.version == version
        assert view.sample_ids("test") == ["z", "b"]
        assert view.sample_ids("train") == ["a"]
        for uid, level in levels.items():
            sample = view.get_sample(uid)
            assert sample.sample_id == uid and sample.metadata["transcript"] == uid
            assert sample.data[0].tolist() == [level / 0.5]
            assert sample.data[1].tolist() == [1.0]

    with closing(sqlite3.connect(index)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        held = dataset.open_version(version)
        assert_content(held)
        before = index.stat()
        writer.execute("UPDATE samples SET split='train' WHERE id='z'")
        writer.execute("""UPDATE samples SET (offset, length)=(
            SELECT offset, length FROM samples WHERE id='z') WHERE id='b'""")
        writer.commit()
        after = index.stat()
        assert (after.st_ino, after.st_size, after.st_ctime_ns, after.st_mtime_ns) == (
            before.st_ino, before.st_size, before.st_ctime_ns, before.st_mtime_ns)
        assert Path(f"{index}-wal").stat().st_size > 0
        if reopen_first:
            assert_content(dataset.open_version(version))
        else:
            assert held.get_sample("b").sample_id == "b"
        assert_content(held)
        assert_content(dataset.open_version(version))
    assert_content(held)
    assert_content(dataset.open_version(version))
    assert hashlib.sha256((store / "inputs" / version).read_bytes()).hexdigest() == version
