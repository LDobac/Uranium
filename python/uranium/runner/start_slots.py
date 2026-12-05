OPEN_SLOTS = 4
HIT_PAIRS = ((1, 0), (0, 1), (0, 2), (0, 3))
HIT_GAMES_PER_PAIR = 4
MISS_GAMES_PER_PAIR = 2
CHECK_FIRST_SEED = 45_001
U32 = 0xFFFFFFFF


class Lcg:
    def __init__(self, state: int):
        self.state = state & U32

    def draw(self) -> int:
        self.state = (self.state * 22_695_477 + 1) & U32
        return (self.state >> 16) & 0x7FFF

    def range(self, lo: int, hi: int) -> int:
        return lo + ((self.draw() * (hi - lo + 1)) >> 15)


def start_slots(seed: int, random_players: int = 0) -> tuple[int, int]:
    x = Lcg(seed)
    for _ in range(random_players):
        x.range(0, 2)
    place = list(range(OPEN_SLOTS))
    for i in range(OPEN_SLOTS - 1, 0, -1):
        j = x.range(0, i)
        place[i], place[j] = place[j], place[i]
    return place.index(0), place.index(1)


def start_hit(slot_self: int, slot_enemy: int) -> bool:
    return slot_self == next(i for i in range(OPEN_SLOTS) if i != slot_enemy)


def start_condition(seed: int, random_players: int = 0) -> tuple[int, int, bool]:
    a, b = start_slots(seed, random_players)
    return a, b, start_hit(a, b)


def all_pairs() -> list[tuple[int, int]]:
    return [(a, b) for a in range(OPEN_SLOTS) for b in range(OPEN_SLOTS) if b != a]


def check_seeds(blocks: int, first: int = CHECK_FIRST_SEED) -> list[int]:
    pairs = all_pairs()
    quota = [HIT_GAMES_PER_PAIR if p in HIT_PAIRS else MISS_GAMES_PER_PAIR for p in pairs]
    per_block = sum(quota)
    out, seed = [], first
    for _ in range(blocks):
        left, n = list(quota), 0
        while n < per_block:
            k = pairs.index(start_slots(seed))
            if left[k] > 0:
                left[k] -= 1
                n += 1
                out.append(seed)
            seed += 1
            if seed > U32:
                raise ValueError("050-R6 candidate seeds must stay below 2^32")
    return out
