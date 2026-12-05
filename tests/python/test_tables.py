from uranium import tables as tb


def test_action_names_cover_the_action_table_034():
    names = tb.action_names()
    assert sorted(names) == list(range(101))
    assert names[tb.action_id("Build_Bunker")] == "Build_Bunker"
