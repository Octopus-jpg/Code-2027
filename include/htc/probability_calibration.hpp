#pragma once

#include <cmath>
#include <stdexcept>

#include "htc/types.hpp"

namespace htc {

// Scale cumulative hazard, not probability: p = 1 - (1 - q)^gamma.
inline Prob calibrated_probability(Prob q, double gamma) {
    if (!std::isfinite(q) || q < 0.0 || q > 1.0 ||
        !std::isfinite(gamma) || gamma <= 0.0) {
        throw std::invalid_argument("q must be in [0,1] and gamma finite and positive");
    }
    if (q == 0.0 || q == 1.0 || gamma == 1.0) {
        return q;
    }
    return -std::expm1(gamma * std::log1p(-q));
}

}  // namespace htc
