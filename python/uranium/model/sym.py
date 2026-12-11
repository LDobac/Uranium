import torch

FLIP_X, FLIP_Y = 1, 2


def _flip(i, size, on):
    return torch.where(on, size - 1 - i, i)


def grid_source(map_w, map_h, sym, side: int):
    b = map_w.shape[0]
    dev = map_w.device
    y = torch.arange(side, device=dev).view(1, side, 1).expand(b, side, side)
    x = torch.arange(side, device=dev).view(1, 1, side).expand(b, side, side)
    w, h = map_w.long().view(b, 1, 1), map_h.long().view(b, 1, 1)
    s = sym.long().view(b, 1, 1)
    inside = (x < w) & (y < h)
    sx = _flip(x, w, (s & FLIP_X) != 0)
    sy = _flip(y, h, (s & FLIP_Y) != 0)
    src = torch.where(inside, sy * side + sx, torch.zeros_like(x))
    return src.view(b, side * side), inside.view(b, side * side)


def augment_grid(t, map_w, map_h, sym):
    b, c, side, _ = t.shape
    src, inside = grid_source(map_w, map_h, sym, side)
    flat = t.reshape(b, c, side * side).gather(2, src[:, None, :].expand(b, c, side * side))
    return torch.where(inside[:, None, :], flat, torch.zeros_like(flat)).view(b, c, side, side)


def augment_rect(tile, map_w, map_h, sym, fw, fh, side: int):
    tile = tile.long()
    y, x = tile // side, tile % side
    s = sym.long()
    nx = torch.where((s & FLIP_X) != 0, map_w.long() - x - fw, x)
    ny = torch.where((s & FLIP_Y) != 0, map_h.long() - y - fh, y)
    return ny * side + nx
