from uranium.runner import start_slots as s

C0_HEADERS = [(43_001, 2, 3), (43_002, 1, 3), (43_003, 1, 3), (43_004, 0, 3), (43_005, 1, 3), (43_006, 1, 0), (43_007, 0, 1), (43_008, 1, 0)]


def test_c0_replay_headers_020_ac8():
    for seed, a, b in C0_HEADERS:
        assert s.start_slots(seed) == (a, b), seed


def test_random_players_draw_first_020_ac8():
    for seed in (1, 43_001, 45_001, 4_000_000_000):
        def after(k):
            x = s.Lcg(seed)
            for _ in range(k):
                x.draw()
            return s.start_slots(x.state)

        assert s.start_slots(seed, 1) == after(1)
        assert s.start_slots(seed, 2) == after(2)
    assert any(s.start_slots(v, 1) != s.start_slots(v, 0) for v in range(100))


def test_hit_pairs_020_r21():
    pairs = s.all_pairs()
    assert len(pairs) == 12
    hits = [p for p in pairs if s.start_hit(*p)]
    assert hits == [(0, 1), (0, 2), (0, 3), (1, 0)]
    assert set(s.HIT_PAIRS) == set(hits)
    assert s.start_condition(43_006) == (1, 0, True)
    assert s.start_condition(43_001) == (2, 3, False)


def test_pairs_are_even_and_hits_one_third_020_r21():
    n = 60_000
    pairs = s.all_pairs()
    count = dict.fromkeys(pairs, 0)
    hits = 0
    for i in range(n):
        a, b = s.start_slots((i * 2_654_435_761 + 12_345) & 0xFFFFFFFF)
        count[(a, b)] += 1
        hits += s.start_hit(a, b)
    even = n / 12
    for p, c in count.items():
        assert abs(c - even) < 0.05 * even, (p, c)
    assert abs(hits / n - 1 / 3) < 0.01


def test_check_seed_list_050_ac3():
    seeds = s.check_seeds(4)
    assert len(seeds) == 128 and seeds == s.check_seeds(4)
    assert seeds[0] == s.CHECK_FIRST_SEED
    assert all(a < b for a, b in zip(seeds, seeds[1:]))
    for i in range(0, 128, 32):
        conds = [s.start_condition(v) for v in seeds[i:i + 32]]
        assert sum(c[2] for c in conds) == 16
        for p in s.all_pairs():
            assert sum((c[0], c[1]) == p for c in conds) == (4 if p in s.HIT_PAIRS else 2)
    assert s.check_seeds(2) == seeds[:64]
