#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "htc/types.hpp"

namespace htc {

// Welford moments with O(1) storage; no samples or cascade states are retained.
class OnlineStatistics {
public:
    void add(long double value) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("statistics require finite samples");
        }
        if (count_ == std::numeric_limits<Count>::max()) {
            throw std::overflow_error("statistics sample count exceeds Count range");
        }
        const Count next_count = count_ + 1U;
        const long double next_sum = sum_ + value;
        const long double delta = value - mean_;
        const long double next_mean = mean_ + delta / static_cast<long double>(next_count);
        const long double next_m2 = m2_ + delta * (value - next_mean);
        if (!std::isfinite(next_sum) || !std::isfinite(next_mean) || !std::isfinite(next_m2)) {
            throw std::overflow_error("statistics accumulation is not finite");
        }
        count_ = next_count;
        sum_ = next_sum;
        mean_ = next_mean;
        m2_ = next_m2;
    }

    Count count() const { return count_; }
    long double sum() const { return sum_; }
    long double average() const {
        return count_ == 0U ? 0.0L : sum_ / static_cast<long double>(count_);
    }

    MCStatistics summarize() const {
        MCStatistics result;
        result.samples = count_;
        if (count_ < 2U) {
            return result;
        }
        const long double variance =
            std::max(0.0L, m2_ / static_cast<long double>(count_ - 1U));
        result.spread_sample_variance = variance;
        result.spread_sample_stddev = std::sqrt(variance);
        result.mean_standard_error = std::sqrt(variance / static_cast<long double>(count_));
        const long double mean = average();
        if (mean != 0.0L) {
            const long double relative_error = result.mean_standard_error.value() / std::abs(mean);
            if (std::isfinite(relative_error)) {
                result.mean_relative_standard_error = relative_error;
            }
        }
        return result;
    }

private:
    Count count_ = 0;
    long double sum_ = 0.0L;
    long double mean_ = 0.0L;
    long double m2_ = 0.0L;
};

}  // namespace htc
