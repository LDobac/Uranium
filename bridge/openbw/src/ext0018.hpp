#pragma once

namespace urb {

struct Vision0018 {
    int (*detected_by_fn)(const void* unit, const void* player) = nullptr;
    int (*tile_vision_fn)(int x, int y, const void* player) = nullptr;

    bool ok() const { return detected_by_fn != nullptr && tile_vision_fn != nullptr; }
    bool detected_by(const void* unit, const void* player) const { return detected_by_fn(unit, player) != 0; }
    bool tile_visible(int x, int y, const void* player) const { return (tile_vision_fn(x, y, player) & 1) != 0; }
    bool tile_explored(int x, int y, const void* player) const { return (tile_vision_fn(x, y, player) & 2) != 0; }
};

Vision0018 resolve_vision_0018();

}
