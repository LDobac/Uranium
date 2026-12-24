import pytest

torch = pytest.importorskip("torch")

from safetensors.torch import load_file, save_file  # noqa: E402

from uranium import train  # noqa: E402


def _tensors() -> dict:
    g = torch.Generator().manual_seed(3)
    return {"b.weight": torch.randn(7, 5, generator=g), "a.weight": torch.randn(3, 4, generator=g).t(), "a.step": torch.tensor(4.0),
            "z.count": torch.arange(5), "m.half": torch.randn(9, generator=g).to(torch.bfloat16), "m.mask": torch.tensor([True, False, True]),
            "e.empty": torch.zeros(0, 3), "i.short": torch.arange(3, dtype=torch.int16), "d.wide": torch.randn(2, generator=g, dtype=torch.float64),
            "u.bytes": torch.arange(7, dtype=torch.uint8), "가.weight": torch.randn(2, 2, generator=g)}


@pytest.mark.parametrize("flush", [1, 256 << 20])
def test_checkpoint_writer_matches_the_library_file_041_r40(tmp_path, monkeypatch, flush):
    monkeypatch.setattr(train, "SAVE_FLUSH", flush)
    want = _tensors()
    save_file({k: v.contiguous() for k, v in want.items()}, str(tmp_path / "lib"))
    train.write_tensors(want, tmp_path / "ours")
    assert (tmp_path / "ours").read_bytes() == (tmp_path / "lib").read_bytes()
    got = load_file(str(tmp_path / "ours"))
    assert got.keys() == want.keys() and all(got[k].dtype == v.dtype and torch.equal(got[k], v) for k, v in want.items())


def test_model_and_optimizer_files_match_the_library_and_load_041_r40(tmp_path):
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.BatchNorm1d(5), torch.nn.Linear(5, 2))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(3):
        m(torch.randn(8, 6)).pow(2).sum().backward()
        opt.step()
        opt.zero_grad()
    train.save_model(m, tmp_path / "model")
    groups = train.save_optimizer(opt, m, tmp_path / "optim")
    names = [n for n, _ in m.named_parameters()]
    flat = {f"{names[i]}.{k}": v for i, st in opt.state_dict()["state"].items() for k, v in st.items()}
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(tmp_path / "model.lib"))
    save_file({k: v.contiguous() for k, v in flat.items()}, str(tmp_path / "optim.lib"))
    for f in ("model", "optim"):
        assert (tmp_path / f).read_bytes() == (tmp_path / f"{f}.lib").read_bytes()
    back = torch.optim.AdamW(m.parameters(), lr=1e-3)
    train.load_optimizer(back, m, tmp_path / "optim", groups)
    for p, a in opt.state.items():
        assert a.keys() == back.state[p].keys() and all(torch.equal(v, back.state[p][k]) for k, v in a.items())
