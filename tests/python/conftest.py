import os

import pytest


def pytest_runtest_setup(item):
    if item.get_closest_marker("cpp") is None:
        return
    from uranium import cpp

    p = cpp.lib_path()
    if p.is_file():
        return
    if os.environ.get(cpp.REQUIRED_KEY, "") == "1":
        pytest.fail(f"C++ library not built: {p} ({cpp.REQUIRED_KEY}=1)", pytrace=False)
    pytest.skip(f"C++ library not built: {p}")


@pytest.fixture(autouse=True)
def environ_restored():
    before = dict(os.environ)
    yield
    for k in set(os.environ) - set(before):
        del os.environ[k]
    os.environ.update(before)


@pytest.fixture(autouse=True)
def no_host_env(request, monkeypatch):
    if request.node.get_closest_marker("host_env") is None:
        monkeypatch.setenv("URANIUM_ENV_FILE", os.devnull)


@pytest.fixture(autouse=True)
def torch_determinism_restored():
    import torch

    before = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.use_deterministic_algorithms(before[0], warn_only=before[1])


