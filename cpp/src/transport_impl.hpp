#pragma once

#include <cstdint>
#include <string>

#include "uranium/transport.h"

struct UrConn {
    virtual ~UrConn() = default;
    virtual int32_t send(const void* data, uint32_t len, int32_t timeout_ms) = 0;
    virtual int32_t recv(void* buf, uint32_t cap, uint32_t* len, int32_t timeout_ms) = 0;
    virtual bool is_shm() const = 0;
};

struct UrListener {
    virtual ~UrListener() = default;
    virtual int32_t accept(int32_t timeout_ms, UrConn** out) = 0;
    virtual std::string addr() const = 0;
};

namespace ur {

int64_t now_ms();
uint32_t self_pid();
bool pid_alive(uint32_t pid);
void sleep_ms(int32_t ms);

class Deadline {
public:
    explicit Deadline(int32_t timeout_ms);
    bool passed() const;
    int32_t slice(int32_t max_ms) const;

private:
    int64_t end_;
    bool infinite_;
};

bool valid_shm_name(const std::string& name);
int32_t shm_listen(const std::string& name, uint64_t ring_bytes, UrListener** out);
int32_t shm_connect(const std::string& name, int32_t timeout_ms, UrConn** out);
int32_t tcp_listen(const std::string& addr, UrListener** out);
int32_t tcp_connect(const std::string& addr, int32_t timeout_ms, UrConn** out);

}
