#pragma once

#include <cstddef>

#include "uranium/abi.h"

#define UR_LAYOUT(T, F) \
    UrLayoutEntry { #T, #F, sizeof(T), offsetof(T, F), sizeof(static_cast<T*>(nullptr)->F) }
