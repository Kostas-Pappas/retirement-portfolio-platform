from __future__ import annotations

from pathlib import Path

import pytest

from rpp.cli import main


def test_cli_init_snapshot_restore(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "ws"
    assert main(["init", str(root)]) == 0
    assert main(["snapshot", str(root)]) == 0
    archive = Path(capsys.readouterr().out.strip().splitlines()[-1])
    assert archive.is_file()
    assert main(["restore", str(archive), str(tmp_path / "r")]) == 0
    assert main(["runs", str(tmp_path / "r")]) == 0
    assert main(["recover", str(root)]) == 0
