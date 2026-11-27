#pragma once

#include <chrono>

namespace htc {

class ScopedProfileTimer {
public:
    ScopedProfileTimer(bool enabled, double* seconds) : seconds_(enabled ? seconds : nullptr) {
        if (seconds_ != nullptr) {
            begin_ = Clock::now();
        }
    }
    ~ScopedProfileTimer() {
        if (seconds_ != nullptr) {
            *seconds_ += std::chrono::duration<double>(Clock::now() - begin_).count();
        }
    }
    ScopedProfileTimer(const ScopedProfileTimer&) = delete;
    ScopedProfileTimer& operator=(const ScopedProfileTimer&) = delete;

private:
    using Clock = std::chrono::steady_clock;
    double* seconds_;
    Clock::time_point begin_{};
};

}  // namespace htc
