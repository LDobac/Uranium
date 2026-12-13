import pytest
import torch

from uranium import device

ON = "expandable_segments:True"


@pytest.fixture
def clean(monkeypatch):
    for k in device.ALLOC_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("URANIUM_ENTITY_ATTN", "torch")
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
    return monkeypatch


@pytest.mark.parametrize("key", device.ALLOC_KEYS)
@pytest.mark.parametrize("value", [ON, "max_split_size_mb:512,expandable_segments:True", "expandable_segments: true"])
def test_rocm_entry_refuses_expandable_segments_060_r9(clean, key, value):
    clean.setattr(torch.version, "hip", "7.16.0")
    clean.setenv(key, value)
    for backend in ("rocm", "cuda"):
        with pytest.raises(RuntimeError, match="060-R9"):
            device.configure(backend)
    device.configure("cpu")


@pytest.mark.parametrize("value", ["", "expandable_segments:False", "max_split_size_mb:512"])
def test_rocm_entry_runs_without_expandable_segments_060_r9(clean, value):
    clean.setattr(torch.version, "hip", "7.16.0")
    clean.setenv("PYTORCH_CUDA_ALLOC_CONF", value)
    device.configure("rocm")


def test_cuda_entry_keeps_expandable_segments_060_r9(clean):
    clean.setattr(torch.version, "hip", None)
    clean.setenv("PYTORCH_CUDA_ALLOC_CONF", ON)
    device.configure("cuda")
    assert device.expandable_settings() == [f"PYTORCH_CUDA_ALLOC_CONF={ON}"]
