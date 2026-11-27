#pragma once

#include <functional>
#include <string>

#include "htc/types.hpp"

namespace htc {

struct RSAConfig {
    long double lower_bound = 0.0L;
    long double upper_bound = 1.0L;
    long double epsilon = 0.1L;
    long double delta = 0.01L;
};

struct RSAProgress {
    std::string phase;
    std::string unit;
    long double completed = 0.0L;
    long double target = 0.0L;
    long double estimate = 0.0L;
    Count samples = 0;
};

struct RSAMeanResult {
    long double estimate = 0.0L;
    Count samples = 0;
    MCStatistics statistics;
    RSADiagnostics diagnostics;
};

using RSASampler = std::function<long double()>;
using RSARewind = std::function<void()>;
using RSAProgressCallback = std::function<void(const RSAProgress&)>;

// The two samplers must produce independent i.i.d. streams with the same law
// and a positive mean, unless the bounds already determine an answer.
// Rewinding must reproduce the main stream's original prefix exactly.
RSAMeanResult estimate_rsa(const RSAConfig& config,
                          const RSASampler& main_sampler,
                          const RSASampler& variance_sampler,
                          const RSARewind& rewind_main,
                          const RSAProgressCallback& progress = {});

}  // namespace htc
