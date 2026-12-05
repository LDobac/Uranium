import pytest

from uranium import tables as tb


def test_action_names_cover_the_action_table_034():
    names = tb.action_names()
    assert sorted(names) == list(range(len(names)))
    assert names[tb.action_id("Build_Bunker")] == "Build_Bunker"


@pytest.mark.cpp
def test_action_names_match_the_cpp_dims_034():
    from uranium import feat

    with feat.Features() as f:
        assert len(tb.action_names()) == f.dims["actions"]
