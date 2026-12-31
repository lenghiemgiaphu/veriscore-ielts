"""Hardware detection without a GPU: ``torch.cuda`` is replaced."""

from types import SimpleNamespace

import pytest
import torch

from veriscore.utils.hw import detect_hardware


@pytest.mark.parametrize(
    ("name", "major", "expected"), [("Tesla T4", 7, "fp16"), ("A100", 8, "bf16")]
)
def test_auto_precision_ignores_emulated_bf16(monkeypatch, name, major, expected) -> None:
    device = SimpleNamespace(name=name, major=major, total_memory=16 * 1024**3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: device)
    hardware = detect_hardware()
    assert (hardware.precision, hardware.bf16) == (expected, expected == "bf16")
