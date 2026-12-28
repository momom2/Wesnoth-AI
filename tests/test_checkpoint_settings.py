"""A checkpoint's settings read without torch (tools/checkpoint_settings.py)."""
from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import pytest
import torch

from tools.checkpoint_settings import checkpoint_settings


def test_the_settings_are_those_torch_reads(tmp_path):
    net = torch.nn.Linear(3, 2)
    saved = {"model_state": net.state_dict(), "arch": {"d_model": 384, "num_heads": 12}, "memory_slots": 64, "turn_form": 5,
             "relevant_set_hexes": True, "unit_types": ["Ghoul", "Mage"], "lr": 1e-4, "nothing": None}
    path = tmp_path / "net.pt"
    torch.save(saved, path)
    got, whole = checkpoint_settings(path), torch.load(path, map_location="cpu", weights_only=True)
    assert set(got) == set(whole)
    assert {k: v for k, v in got.items() if k != "model_state"} == {k: v for k, v in whole.items() if k != "model_state"}
    assert set(got["model_state"]) == set(whole["model_state"])


class _Calls:
    def __init__(self, path: Path):
        self.path = path

    def __reduce__(self):
        return Path.touch, (self.path,)


def test_a_file_runs_no_code(tmp_path):
    touched, path = tmp_path / "touched", tmp_path / "net.pt"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("net/data.pkl", pickle.dumps({"memory_slots": 8, "x": _Calls(touched)}, protocol=2))
    assert checkpoint_settings(path)["memory_slots"] == 8
    assert not touched.exists()


@pytest.mark.parametrize("content", [b"weights", b""])
def test_another_file_is_refused(tmp_path, content):
    path = tmp_path / "net.pt"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="does not read as a checkpoint"):
        checkpoint_settings(path)
    with pytest.raises(ValueError, match="does not read as a checkpoint"):
        checkpoint_settings(tmp_path / "absent.pt")
