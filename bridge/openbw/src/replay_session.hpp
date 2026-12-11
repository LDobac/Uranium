#pragma once

#include <BWAPI.h>

#include <cstdint>
#include <string>
#include <vector>

#include "ext0018.hpp"
#include "observe.hpp"
#include "session.hpp"

namespace urb {

class ReplaySession {
public:
    explicit ReplaySession(const Vision0018& vis);
    ~ReplaySession();
    void on_frame();
    void on_end();
    void on_unit_event(uint8_t kind, BWAPI::Unit u);
    void on_nuke(BWAPI::Position p);

private:
    bool fail(const std::string& why);
    void observe(uint32_t live_frame);
    void write_result(uint32_t end_frame);

    Vision0018 vis_;
    View view_;
    Session session_;
    Observation obs_;
    std::string out_dir_;
    int64_t shift_ = 0;
    uint32_t max_frames_ = 0;
    bool time_up_ = false;
    uint32_t last_frame_ = 0;
    uint32_t observations_ = 0;
    bool started_ = false;
    bool failed_ = false;
    bool ended_ = false;
    std::string error_;
};

}
