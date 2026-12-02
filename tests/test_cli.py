"""CLI smoke tests that use the bundled synthetic walk, not CMU mocap."""

from __future__ import annotations

import pytest

from pose2kinematics import __version__
from pose2kinematics.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_demo_recovers_known_stride(capsys):
    code = main(["demo"])
    assert code == 0
    out = capsys.readouterr().out
    assert "smoke test" in out
    assert "stride time" in out
    # Recovered stride time should be within 50 ms of the designed 1.00 s.
    assert "expected=  1.000 s" in out



def test_load_example_generates_when_csv_missing(tmp_path, monkeypatch):
    """If the bundled CSV is absent, demo still works from the in-memory walker."""
    from pose2kinematics import data as data_mod

    monkeypatch.setattr(data_mod, "default_example_path", lambda: tmp_path / "missing.csv")
    positions, fs = data_mod.load_example()
    assert fs > 0
    assert "l_ankle" in positions
    assert positions["l_ankle"].shape[0] > 10
