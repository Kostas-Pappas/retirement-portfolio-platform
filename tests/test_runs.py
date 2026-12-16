"""Run publication protocol: readers only ever see complete, verified runs."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import Engine

from rpp.config.models import Workspace
from rpp.storage.runs import PublicationError, RunStore, verify_run_dir
from rpp.storage.workspace import open_reader, open_writer

Writer = tuple[RunStore, Engine]


def test_publish_makes_run_visible_with_hashes(ws: Workspace, writer: Writer) -> None:
    store, _ = writer
    with store.begin("test") as r:
        r.write_text("result.json", '{"nav": 1}')
        r.write_bytes("sub/data.bin", b"\x00\x01")
        final = r.publish({"note": "x"})
    assert final == ws.runs_dir / r.run_id
    assert not (ws.staging_dir / r.run_id).exists()
    [rec] = store.completed_runs()
    assert rec.run_id == r.run_id and rec.manifest_sha256
    assert {a.relpath for a in verify_run_dir(final)} == {"result.json", "sub/data.bin"}


def test_reader_does_not_see_running_run(ws: Workspace, writer: Writer) -> None:
    store, _ = writer
    staged = store.begin("test")
    staged.write_text("partial.txt", "half")
    with open_reader(ws) as reader:
        assert reader.completed_runs() == []
        with pytest.raises(PublicationError):
            reader.open_completed(staged.run_id)
        staged.publish()
        assert [r.run_id for r in reader.completed_runs()] == [staged.run_id]


def test_reader_cannot_write(ws: Workspace) -> None:
    with open_reader(ws) as reader, pytest.raises(PublicationError):
        reader.begin("test")


def test_exception_marks_failed_and_removes_staging(ws: Workspace, writer: Writer) -> None:
    store, _ = writer
    with pytest.raises(ValueError), store.begin("test") as r:
        r.write_text("a.txt", "a")
        raise ValueError("boom")
    assert store.run_status(r.run_id) == "failed"
    assert not (ws.staging_dir / r.run_id).exists()
    assert store.completed_runs() == []


def test_exit_without_publish_is_failure(writer: Writer) -> None:
    store, _ = writer
    with store.begin("test") as r:
        r.write_text("a.txt", "a")
    assert store.run_status(r.run_id) == "failed"


@pytest.mark.parametrize("bad", ["manifest.json", "../escape.txt", "/abs.txt", "a/../../b"])
def test_rejects_unsafe_artifact_paths(writer: Writer, bad: str) -> None:
    store, _ = writer
    r = store.begin("test")
    with pytest.raises(ValueError):
        r.file(bad)
    r.fail("test")


def test_interrupted_before_publication_is_discarded(ws: Workspace, writer: Writer) -> None:
    store, engine = writer
    r = store.begin("test")
    r.write_text("a.txt", "a")
    # simulate a killed process: nothing else happens; new writer starts
    engine.dispose()
    store2, engine2, report = open_writer(ws)
    assert report.failed == [r.run_id]
    assert store2.run_status(r.run_id) == "failed"
    assert not (ws.staging_dir / r.run_id).exists()
    assert store2.completed_runs() == []
    engine2.dispose()


def test_crash_after_rename_is_finalised(
    ws: Workspace, writer: Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, engine = writer

    def crash(*_a: object, **_k: object) -> None:
        raise SystemExit("killed between rename and catalog mark")

    monkeypatch.setattr(store, "_mark_complete", crash)
    r = store.begin("test")
    r.write_text("a.txt", "a")
    with pytest.raises(SystemExit):
        r.publish()
    assert (ws.runs_dir / r.run_id).is_dir()
    with open_reader(ws) as reader:
        assert reader.completed_runs() == []  # still invisible
    engine.dispose()
    store2, engine2, report = open_writer(ws)
    assert report.finalised == [r.run_id]
    assert [x.run_id for x in store2.completed_runs()] == [r.run_id]
    engine2.dispose()


def test_crash_after_rename_with_tampering_is_failed(
    ws: Workspace, writer: Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, engine = writer
    monkeypatch.setattr(
        store, "_mark_complete", lambda *a, **k: (_ for _ in ()).throw(SystemExit("killed"))
    )
    r = store.begin("test")
    r.write_text("a.txt", "a")
    with pytest.raises(SystemExit):
        r.publish()
    (ws.runs_dir / r.run_id / "a.txt").write_text("tampered")
    engine.dispose()
    store2, engine2, report = open_writer(ws)
    assert report.failed == [r.run_id]
    assert store2.completed_runs() == []
    engine2.dispose()


def test_orphan_staging_removed(ws: Workspace, writer: Writer) -> None:
    store, _ = writer
    orphan = ws.staging_dir / "orphan"
    orphan.mkdir()
    (orphan / "x").write_text("x")
    report = store.recover()
    assert report.removed_orphan_staging == ["orphan"]
    assert not orphan.exists()


def test_open_completed_detects_tampering(ws: Workspace, writer: Writer) -> None:
    store, _ = writer
    with store.begin("test") as r:
        r.write_text("a.txt", "a")
        final = r.publish()
    (final / "a.txt").write_text("changed")
    with pytest.raises(PublicationError):
        store.open_completed(r.run_id)
    (final / "a.txt").write_text("a")
    (final / "extra.txt").write_text("e")
    with pytest.raises(PublicationError):
        store.open_completed(r.run_id)


@settings(
    max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    files=st.dictionaries(
        st.text(alphabet="abcdefghij", min_size=1, max_size=6),
        st.binary(max_size=256),
        min_size=0,
        max_size=6,
    )
)
def test_property_published_hashes_match(
    tmp_path_factory: pytest.TempPathFactory, files: dict[str, bytes]
) -> None:
    from rpp.storage.workspace import init_workspace

    ws = init_workspace(tmp_path_factory.mktemp("p") / "ws")
    store, engine, _ = open_writer(ws)
    with store.begin("prop") as r:
        for name, data in files.items():
            r.write_bytes(f"{name}.bin", data)
        final = r.publish()
    arts = {a.relpath: a for a in verify_run_dir(final)}
    assert set(arts) == {f"{n}.bin" for n in files}
    for n, data in files.items():
        assert arts[f"{n}.bin"].bytes == len(data)
        assert (final / f"{n}.bin").read_bytes() == data
    engine.dispose()


def test_staging_and_final_on_same_filesystem(ws: Workspace) -> None:
    # os.replace is only atomic within one filesystem; the layout guarantees that.
    assert os.stat(ws.staging_dir).st_dev == os.stat(ws.runs_dir).st_dev
    assert Path(ws.staging_dir).parent == ws.runs_dir
