#include "uranium/label.h"

#include <algorithm>
#include <deque>
#include <unordered_map>
#include <vector>

#include "../layout.hpp"
#include "session.hpp"

using namespace ur::feat;

namespace {

enum Family : uint8_t { kNoFamily = 0, kUnitOrder = 1, kBuildPlace = 2, kRally = 3 };

Family family_of(Cmd c) {
    switch (c) {
        case Cmd::UnitMove:
        case Cmd::UnitAttack:
        case Cmd::UnitPatrol:
        case Cmd::UnitHold:
        case Cmd::UnitStop:
        case Cmd::UnitRightClick:
        case Cmd::UnitGather:
        case Cmd::UnitReturnCargo:
        case Cmd::UnitRepair:
            return kUnitOrder;
        case Cmd::Build:
            return kBuildPlace;
        case Cmd::SetRally:
            return kRally;
        default:
            return kNoFamily;
    }
}

int click_class(const Action& a) {
    if (a.name == "Smart_Pos" || a.name == "SetRally_Pos") return 1;
    if (a.name == "Smart_Unit" || a.name == "SetRally_Unit") return 2;
    return 0;
}

struct Known {
    uint32_t index;
    uint32_t frame;
    uint16_t action;
    uint8_t queued;
    uint8_t raw_queued;
    int32_t target_unit;
    int32_t target_tile;
    std::vector<int32_t> sel;
};

struct Group {
    uint32_t first;
    uint32_t frame;
    uint16_t action;
    uint8_t queued;
    uint8_t raw_queued;
    int32_t target_unit;
    int32_t target_tile;
    uint32_t n_raw;
    std::vector<int32_t> sel;
    std::vector<int32_t> sorted;
};

uint32_t step_of(uint32_t frame, uint32_t step_frames) { return frame == 0 ? 0 : (frame - 1) / step_frames; }

bool step_frames_ok(uint32_t s) { return s > 0 && s % 2 == 0; }

bool contains(const std::vector<int32_t>& v, int32_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }

bool same_click(const Tables& t, const Group& g, const Known& k) {
    if (g.raw_queued != k.raw_queued) return false;
    if (g.action == k.action) return true;
    if (g.action >= t.actions.size() || k.action >= t.actions.size()) return false;
    int a = click_class(t.actions[g.action]), b = click_class(t.actions[k.action]);
    return a != 0 && a == b;
}

std::vector<Group> group_commands(const Tables& t, const std::vector<Known>& known) {
    std::vector<Group> groups;
    for (const Known& k : known) {
        if (!groups.empty()) {
            Group& g = groups.back();
            if (g.frame == k.frame && !g.sel.empty() && !k.sel.empty() && g.target_unit == k.target_unit && g.target_tile == k.target_tile &&
                same_click(t, g, k)) {
                std::vector<int32_t> u = g.sel;
                for (int32_t id : k.sel)
                    if (!contains(u, id)) u.push_back(id);
                if (u.size() <= UR_LABEL_MAX_GROUP) {
                    g.sel = std::move(u);
                    g.n_raw += 1;
                    continue;
                }
            }
        }
        groups.push_back(Group{k.index, k.frame, k.action, k.queued, k.raw_queued, k.target_unit, k.target_tile, 1, k.sel, {}});
    }
    for (Group& g : groups) {
        g.sorted = g.sel;
        std::sort(g.sorted.begin(), g.sorted.end());
    }
    return groups;
}

Family group_family(const Tables& t, const Group& g) {
    return g.action < t.actions.size() ? family_of(t.actions[g.action].command) : kNoFamily;
}

}

UR_API int32_t ur_label_steps(const UrFeat* f, const UrLabelCmds* c, uint32_t n_steps, uint32_t step_frames, uint32_t cutoff_frame,
                              const uint8_t* teacher_drop, UrLabelStep* out, UrLabelCounts* counts) {
    if (!f || !c || !counts || (n_steps > 0 && !out) || !step_frames_ok(step_frames)) return UR_LABEL_ERR_ARG;
    if (!f->tables) return UR_LABEL_ERR_STATE;
    if (c->n > 0 && (!c->frame || !c->tile_coords || !c->action || !c->n_sel || !c->target || !c->x || !c->y || !c->queued || !c->unknown))
        return UR_LABEL_ERR_ARG;
    if (c->n_sel_total > 0 && !c->sel) return UR_LABEL_ERR_ARG;
    try {
        const Tables& t = *f->tables;
        UrLabelCounts n{};
        n.commands = c->n;
        n.steps = n_steps;
        std::vector<uint8_t> unknown_at(n_steps, 0), known_at(n_steps, 0);
        std::vector<Known> known;
        uint64_t off = 0;
        for (uint64_t i = 0; i < c->n; ++i) {
            uint32_t ns = c->n_sel[i];
            if (off + ns > c->n_sel_total) return UR_LABEL_ERR_FORMAT;
            if (ns > UR_LABEL_MAX_GROUP) return UR_LABEL_ERR_FORMAT;
            if (i > 0 && c->frame[i] < c->frame[i - 1]) return UR_LABEL_ERR_FORMAT;
            uint32_t st = step_of(c->frame[i], step_frames);
            if (c->unknown[i] || c->action[i] == UR_LABEL_UNKNOWN_ACTION) {
                n.unknown += 1;
                if (st < n_steps) unknown_at[st] = 1;
                off += ns;
                continue;
            }
            Known k{static_cast<uint32_t>(i), c->frame[i], c->action[i], 0, static_cast<uint8_t>(c->queued[i] != 0), -1, -1, {}};
            if (k.action < t.actions.size()) {
                const Action& a = t.actions[k.action];
                k.queued = static_cast<uint8_t>(k.raw_queued && a.uses_queued);
                if (a.uses_select) {
                    for (uint32_t j = 0; j < ns; ++j)
                        if (!contains(k.sel, c->sel[off + j])) k.sel.push_back(c->sel[off + j]);
                }
                if (a.target == Target::Unit && c->target[i] >= 0) k.target_unit = c->target[i];
                if (a.target == Target::Loc) {
                    uint32_t tx = c->tile_coords[i] ? c->x[i] : c->x[i] / 32u;
                    uint32_t ty = c->tile_coords[i] ? c->y[i] : c->y[i] / 32u;
                    k.target_tile = static_cast<int32_t>((ty << 16) | tx);
                }
            } else {
                k.queued = k.raw_queued;
                for (uint32_t j = 0; j < ns; ++j)
                    if (!contains(k.sel, c->sel[off + j])) k.sel.push_back(c->sel[off + j]);
                k.target_unit = c->target[i];
            }
            off += ns;
            if (st < n_steps) known_at[st] = 1;
            known.push_back(std::move(k));
        }
        if (off != c->n_sel_total) return UR_LABEL_ERR_FORMAT;
        n.known = known.size();
        std::vector<Group> groups = group_commands(t, known);
        n.groups = groups.size();

        for (uint32_t st = 0; st < n_steps; ++st) {
            UrLabelStep& s = out[st];
            s = UrLabelStep{};
            s.action = 0;
            s.kind = UR_LABEL_KIND_NOOP;
            s.target_unit = -1;
            s.target_tile = -1;
            s.obs_step = st;
            s.cmd_frame = UR_LABEL_NONE;
            s.first_cmd = UR_LABEL_NONE;
        }

        std::deque<std::pair<uint32_t, uint32_t>> pending;
        size_t gi = 0;
        for (uint32_t st = 0; st < n_steps; ++st) {
            while (gi < groups.size() && step_of(groups[gi].frame, step_frames) == st) {
                const Group& g = groups[gi];
                Family fam = group_family(t, g);
                if (fam != kNoFamily && !g.raw_queued && !g.sel.empty()) {
                    std::deque<std::pair<uint32_t, uint32_t>> keep;
                    for (const auto& p : pending) {
                        const Group& h = groups[p.first];
                        if (group_family(t, h) == fam && h.sorted == g.sorted) {
                            n.overwrite += 1;
                            n.overwrite_raw += h.n_raw;
                        } else {
                            keep.push_back(p);
                        }
                    }
                    pending.swap(keep);
                }
                pending.emplace_back(static_cast<uint32_t>(gi), st);
                ++gi;
            }
            while (!pending.empty() && st - pending.front().second > UR_LABEL_MAX_DEFER) {
                n.cap += 1;
                n.cap_raw += groups[pending.front().first].n_raw;
                pending.pop_front();
            }
            UrLabelStep& s = out[st];
            if (!pending.empty()) {
                const auto [idx, arr] = pending.front();
                pending.pop_front();
                const Group& g = groups[idx];
                s.action = g.action;
                s.kind = UR_LABEL_KIND_CMD;
                s.queued = g.queued;
                s.n_sel = static_cast<uint8_t>(g.sel.size());
                s.n_raw = static_cast<uint16_t>(std::min<uint32_t>(g.n_raw, 0xFFFFu));
                s.target_unit = g.target_unit;
                s.target_tile = g.target_tile;
                s.obs_step = arr;
                s.cmd_frame = g.frame;
                s.first_cmd = g.first;
                s.delay = st - arr;
                for (size_t j = 0; j < g.sel.size(); ++j) s.sel[j] = g.sel[j];
                n.emitted += 1;
                n.delay_hist[s.delay] += 1;
            } else if (unknown_at[st] && !known_at[st]) {
                s.kind = UR_LABEL_KIND_UNKNOWN_ONLY;
                n.unknown_only_steps += 1;
            } else {
                n.noop_steps += 1;
            }
            if (cutoff_frame > 0 && 1ull + uint64_t(step_frames) * st >= cutoff_frame) {
                s.drop |= UR_LABEL_DROP_CUTOFF;
                n.cutoff_steps += 1;
            }
            if (teacher_drop && teacher_drop[st]) {
                s.drop |= UR_LABEL_DROP_TEACHER_REPEAT;
                n.teacher_drop_steps += 1;
            }
        }
        for (const auto& p : pending) {
            n.end += 1;
            n.end_raw += groups[p.first].n_raw;
        }
        for (; gi < groups.size(); ++gi) {
            n.end += 1;
            n.end_raw += groups[gi].n_raw;
        }
        *counts = n;
        return UR_LABEL_OK;
    } catch (...) {
        return UR_LABEL_ERR_STATE;
    }
}

UR_API int32_t ur_label_resolve(const UrFeat* f, const UrFeatObs* o, const void* raw_frame, uint64_t len, const UrLabelStep* s,
                                uint32_t step_frames, UrLabelHost* out) {
    if (!f || !o || !s || !out || !step_frames_ok(step_frames)) return UR_LABEL_ERR_ARG;
    if (!f->begun || !f->tables) return UR_LABEL_ERR_STATE;
    if (o->frame != 1ull + uint64_t(step_frames) * s->obs_step) return UR_LABEL_ERR_ARG;
    if (o->n > o->n_cap || (o->n > 0 && (!o->entity_id || !o->unit_cap || !o->is_building)) || !o->type_mask || !o->loc_class_mask)
        return UR_LABEL_ERR_ARG;
    if (s->n_sel > UR_LABEL_MAX_GROUP) return UR_LABEL_ERR_ARG;
    try {
        const Tables& t = *f->tables;
        UrLabelHost h{};
        h.target_unit = -1;
        h.target_loc = -1;
        h.record_action = 0;
        if (s->kind == UR_LABEL_KIND_UNKNOWN_ONLY) {
            h.reason = UR_LABEL_R_UNKNOWN;
            *out = h;
            return UR_LABEL_OK;
        }
        h.action = s->action;
        h.queued = s->queued;
        if (h.action >= t.actions.size()) {
            h.reason = UR_LABEL_R_UNKNOWN_ACTION;
            *out = h;
            return UR_LABEL_OK;
        }
        h.record_action = s->action;
        std::unordered_map<uint32_t, uint32_t> index;
        index.reserve(o->n * 2 + 1);
        for (uint32_t i = 0; i < o->n; ++i) index[o->entity_id[i]] = i;
        auto find = [&](int32_t id) -> int64_t {
            if (id < 0) return -1;
            auto it = index.find(static_cast<uint32_t>(id));
            return it == index.end() ? -1 : static_cast<int64_t>(it->second);
        };
        std::vector<uint32_t> sel;
        for (uint32_t j = 0; j < s->n_sel; ++j) {
            int64_t i = find(s->sel[j]);
            if (i >= 0 && !std::count(sel.begin(), sel.end(), static_cast<uint32_t>(i))) sel.push_back(static_cast<uint32_t>(i));
        }
        int64_t tu = find(s->target_unit);
        int64_t tl = -1;
        uint32_t tile = static_cast<uint32_t>(s->target_tile);
        uint32_t tx = tile & 0xFFFF, ty = tile >> 16;
        if (tx < o->map_w && ty < o->map_h) tl = ty * UR_FEAT_MAP + tx;
        h.target_unit = static_cast<int32_t>(tu);
        h.target_loc = static_cast<int32_t>(tl);
        uint8_t why = UR_LABEL_VALID;
        auto cap = [&](uint32_t i, int c) { return c >= 0 && c < static_cast<int>(UR_FEAT_CAPS) && o->unit_cap[i * UR_FEAT_CAPS + c] != 0; };
        {
            const Action& a = t.actions[h.action];
            size_t visible = sel.size();
            bool mixed = false;
            if (s->n_raw > 1 && visible > 1)
                for (uint32_t i : sel) mixed = mixed || o->is_building[i] != 0;
            bool self_only = false;
            if (a.uses_select) {
                sel.erase(std::remove_if(sel.begin(), sel.end(), [&](uint32_t i) { return !cap(i, a.select_cap); }), sel.end());
                bool capable = !sel.empty();
                if (a.target == Target::Unit && !a.self_target && tu >= 0)
                    sel.erase(std::remove(sel.begin(), sel.end(), static_cast<uint32_t>(tu)), sel.end());
                self_only = capable && sel.empty();
                if (sel.size() > static_cast<size_t>(std::max(a.max_select, 0))) sel.resize(static_cast<size_t>(std::max(a.max_select, 0)));
            }
            std::sort(sel.begin(), sel.end());
            bool building = false;
            for (uint32_t i : sel) building = building || o->is_building[i] != 0;
            if (!o->type_mask[a.id]) {
                why = UR_LABEL_R_TYPE_MASK;
            } else if (a.uses_select && s->n_sel == 0) {
                why = UR_LABEL_R_SELECT_EMPTY;
            } else if (a.uses_select && visible == 0) {
                why = UR_LABEL_R_SELECT_NOT_VISIBLE;
            } else if (a.uses_select && mixed) {
                why = UR_LABEL_R_SELECT_BUILDING;
            } else if (self_only) {
                why = UR_LABEL_R_TARGET_SELECTED;
            } else if (a.uses_select && sel.empty()) {
                why = UR_LABEL_R_SELECT_CAP;
            } else if (a.uses_select && sel.size() > 1 && building) {
                why = UR_LABEL_R_SELECT_BUILDING;
            } else if (a.target == Target::Unit && tu < 0) {
                why = UR_LABEL_R_TARGET_UNIT_MISSING;
            } else if (a.target == Target::Unit && !cap(static_cast<uint32_t>(tu), a.target_cap)) {
                why = UR_LABEL_R_TARGET_UNIT_CAP;
            } else if (a.target == Target::Loc &&
                       !(tl >= 0 && tl < static_cast<int64_t>(UR_FEAT_CELLS) && a.loc_class >= 0 &&
                         o->loc_class_mask[static_cast<size_t>(a.loc_class) * UR_FEAT_CELLS + static_cast<size_t>(tl)])) {
                why = UR_LABEL_R_TARGET_LOC;
            }
            if (why == UR_LABEL_VALID && a.command == Cmd::UnitUnload && tu >= 0 && !sel.empty()) {
                Frame decoded;
                const Frame* fr = nullptr;
                if (raw_frame) {
                    if (!decode_frame(raw_frame, len, t, decoded)) return UR_LABEL_ERR_FORMAT;
                    fr = &decoded;
                } else if (f->frame.frame == o->frame) {
                    fr = &f->frame;
                } else {
                    return UR_LABEL_ERR_ARG;
                }
                if (fr->frame != o->frame) return UR_LABEL_ERR_ARG;
                uint32_t target = o->entity_id[tu], transport = o->entity_id[sel.front()];
                bool inside = false;
                for (const Unit& u : fr->units) inside = inside || (u.id == target && u.loaded_in >= 0 && static_cast<uint32_t>(u.loaded_in) == transport);
                if (!inside) why = UR_LABEL_R_TARGET_NOT_IN_TRANSPORT;
            }
        }
        h.reason = why;
        h.n_selected = static_cast<uint8_t>(sel.size());
        for (size_t j = 0; j < sel.size(); ++j) h.selected[j] = sel[j];
        h.n_acting = static_cast<uint32_t>(sel.size());
        for (size_t j = 0; j < sel.size(); ++j) h.acting[j] = o->entity_id[sel[j]];
        h.weight = static_cast<uint8_t>(why == UR_LABEL_VALID && s->drop == 0);
        *out = h;
        return UR_LABEL_OK;
    } catch (...) {
        return UR_LABEL_ERR_STATE;
    }
}

UR_API int32_t ur_label_tally(UrLabelValidity* v, const UrLabelStep* s, const UrLabelHost* h) {
    if (!v || !s || !h || h->reason >= UR_LABEL_REASONS) return UR_LABEL_ERR_ARG;
    if (s->drop != 0) return UR_LABEL_OK;
    if (h->reason == UR_LABEL_R_UNKNOWN) {
        v->unknown += 1;
        return UR_LABEL_OK;
    }
    v->labeled += 1;
    if (h->reason != UR_LABEL_VALID) {
        v->invalid += 1;
        v->by_reason[h->reason] += 1;
    }
    v->bc_excluded = static_cast<uint32_t>(v->labeled > 0 && v->invalid * 1000u >= UR_LABEL_INVALID_MAX_PERMILLE * v->labeled);
    return UR_LABEL_OK;
}

UR_API const char* ur_label_reason_name(uint32_t r) {
    static const char* const names[UR_LABEL_REASONS] = {"valid",           "unknown",           "unknown_action",     "type_mask",
                                                        "select_empty",    "select_not_visible", "target_selected",    "select_cap",
                                                        "select_building", "target_unit_missing", "target_unit_cap",  "target_loc",
                                                        "target_not_in_transport"};
    return r < UR_LABEL_REASONS ? names[r] : nullptr;
}

namespace {
const UrLayoutEntry kLabelLayout[] = {
    UR_LAYOUT(UrLabelCmds, frame), UR_LAYOUT(UrLabelCmds, tile_coords), UR_LAYOUT(UrLabelCmds, action), UR_LAYOUT(UrLabelCmds, n_sel),
    UR_LAYOUT(UrLabelCmds, sel), UR_LAYOUT(UrLabelCmds, target), UR_LAYOUT(UrLabelCmds, x), UR_LAYOUT(UrLabelCmds, y),
    UR_LAYOUT(UrLabelCmds, queued), UR_LAYOUT(UrLabelCmds, unknown), UR_LAYOUT(UrLabelCmds, n), UR_LAYOUT(UrLabelCmds, n_sel_total),
    UR_LAYOUT(UrLabelStep, action), UR_LAYOUT(UrLabelStep, kind), UR_LAYOUT(UrLabelStep, queued), UR_LAYOUT(UrLabelStep, drop),
    UR_LAYOUT(UrLabelStep, n_sel), UR_LAYOUT(UrLabelStep, n_raw), UR_LAYOUT(UrLabelStep, target_unit), UR_LAYOUT(UrLabelStep, target_tile),
    UR_LAYOUT(UrLabelStep, obs_step), UR_LAYOUT(UrLabelStep, cmd_frame), UR_LAYOUT(UrLabelStep, first_cmd), UR_LAYOUT(UrLabelStep, delay),
    UR_LAYOUT(UrLabelStep, sel),
    UR_LAYOUT(UrLabelCounts, commands), UR_LAYOUT(UrLabelCounts, unknown), UR_LAYOUT(UrLabelCounts, known), UR_LAYOUT(UrLabelCounts, groups),
    UR_LAYOUT(UrLabelCounts, emitted), UR_LAYOUT(UrLabelCounts, overwrite), UR_LAYOUT(UrLabelCounts, cap), UR_LAYOUT(UrLabelCounts, end),
    UR_LAYOUT(UrLabelCounts, overwrite_raw), UR_LAYOUT(UrLabelCounts, cap_raw), UR_LAYOUT(UrLabelCounts, end_raw),
    UR_LAYOUT(UrLabelCounts, delay_hist), UR_LAYOUT(UrLabelCounts, steps), UR_LAYOUT(UrLabelCounts, noop_steps),
    UR_LAYOUT(UrLabelCounts, unknown_only_steps), UR_LAYOUT(UrLabelCounts, cutoff_steps), UR_LAYOUT(UrLabelCounts, teacher_drop_steps),
    UR_LAYOUT(UrLabelHost, action), UR_LAYOUT(UrLabelHost, queued), UR_LAYOUT(UrLabelHost, n_selected), UR_LAYOUT(UrLabelHost, reason),
    UR_LAYOUT(UrLabelHost, weight), UR_LAYOUT(UrLabelHost, record_action), UR_LAYOUT(UrLabelHost, target_unit),
    UR_LAYOUT(UrLabelHost, target_loc), UR_LAYOUT(UrLabelHost, selected), UR_LAYOUT(UrLabelHost, n_acting), UR_LAYOUT(UrLabelHost, acting),
    UR_LAYOUT(UrLabelValidity, labeled), UR_LAYOUT(UrLabelValidity, invalid), UR_LAYOUT(UrLabelValidity, unknown),
    UR_LAYOUT(UrLabelValidity, by_reason), UR_LAYOUT(UrLabelValidity, bc_excluded), UR_LAYOUT(UrLabelValidity, reserved),
};
}

UR_API uint32_t ur_label_layout_count(void) { return static_cast<uint32_t>(sizeof(kLabelLayout) / sizeof(kLabelLayout[0])); }

UR_API int32_t ur_label_layout_get(uint32_t index, UrLayoutEntry* out) {
    if (!out || index >= ur_label_layout_count()) return UR_LABEL_ERR_ARG;
    *out = kLabelLayout[index];
    return UR_LABEL_OK;
}
