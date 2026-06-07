#include "timer.h"

#include <chrono>

double get_milliseconds() {
    auto time = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(time).count();
}
