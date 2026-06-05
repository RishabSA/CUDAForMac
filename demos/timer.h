#pragma once

#include <chrono>

// The current time in milliseconds, used to measure how long something takes
inline double get_milliseconds() {
    auto time = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(time).count();
}
