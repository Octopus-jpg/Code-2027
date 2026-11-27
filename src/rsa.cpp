#include "htc/rsa.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "htc/statistics.hpp"

namespace htc {
namespace {

Count checked_ceil(long double value, const char* label) {
    const long double rounded = std::ceil(value);
    // Using a strict bound also avoids an out-of-range cast when long double
    // has only double precision and UINT64_MAX rounds up to 2^64.
    if (!std::isfinite(rounded) || rounded < 0.0L ||
        rounded >= static_cast<long double>(std::numeric_limits<Count>::max())) {
        throw std::overflow_error(std::string("RSA ") + label + " exceeds Count range");
    }
    return std::max<Count>(1U, static_cast<Count>(rounded));
}

long double stopping_threshold(long double a, long double b,
                               long double epsilon, long double delta) {
    // Nguyen et al., arXiv:1704.04794, Algorithm 2: account for the
    // overshoot of the integer-valued stopping time using corrected epsilon.
    const long double range = b - a;
    const long double log_term = std::log(2.0L) - std::log(delta);
    const long double corrected = epsilon *
        (1.0L - epsilon * b / ((2.0L + 2.0L * epsilon / 3.0L) * log_term * range));
    const long double value = (1.0L + epsilon) *
        (2.0L + 2.0L * corrected / 3.0L) * log_term * range / (corrected * corrected);
    if (!(corrected > 0.0L) || !std::isfinite(value) || !(value > 0.0L)) {
        throw std::overflow_error("RSA stopping threshold is not finite and positive");
    }
    (void)checked_ceil(value / b, "minimum stopping sample count");
    return value;
}

class ProgressReporter {
public:
    explicit ProgressReporter(const RSAProgressCallback& callback) : callback_(callback) {}

    void report(const char* phase, const char* unit, long double completed,
                long double target, long double estimate, Count samples, bool force = false) {
        if (!callback_) {
            return;
        }
        const unsigned percent = target > 0.0L
            ? static_cast<unsigned>(std::floor(
                  100.0L * std::min(1.0L, completed / target)))
            : 100U;
        const bool changed = last_phase_ != phase;
        if (!changed && percent == 100U && last_percent_ == 100U) {
            return;
        }
        if (changed || force || percent >= last_percent_ + 5U) {
            callback_(RSAProgress{phase, unit, completed, target, estimate, samples});
            last_phase_ = phase;
            last_percent_ = percent;
        }
    }

private:
    const RSAProgressCallback& callback_;
    std::string last_phase_;
    unsigned last_percent_ = 0U;
};

void store_sample_statistics(const OnlineStatistics& moments, RSAMeanResult* result) {
    result->statistics = moments.summarize();
    auto& diagnostics = result->diagnostics;
    diagnostics.estimation_samples = result->statistics.samples;
    diagnostics.spread_sample_variance = result->statistics.spread_sample_variance;
    diagnostics.spread_sample_stddev = result->statistics.spread_sample_stddev;
    diagnostics.mean_standard_error = result->statistics.mean_standard_error;
}

}  // namespace

RSAMeanResult estimate_rsa(const RSAConfig& config,
                          const RSASampler& main_sampler,
                          const RSASampler& variance_sampler,
                          const RSARewind& rewind_main,
                          const RSAProgressCallback& progress) {
    const long double a = config.lower_bound;
    const long double b = config.upper_bound;
    const long double epsilon = config.epsilon;
    const long double delta = config.delta;
    if (!std::isfinite(a) || !std::isfinite(b) || a < 0.0L || a > b) {
        throw std::invalid_argument("RSA requires finite bounds 0 <= a <= b");
    }
    if (!std::isfinite(epsilon) || epsilon <= 0.0L || epsilon >= 1.0L ||
        !std::isfinite(delta) || delta <= 0.0L || delta >= 1.0L) {
        throw std::invalid_argument("RSA epsilon and delta must be finite and in (0,1)");
    }

    RSAMeanResult result;
    auto& diagnostics = result.diagnostics;
    diagnostics.lower_bound = a;
    diagnostics.upper_bound = b;
    ProgressReporter reporter(progress);
    const long double range = b - a;
    if (range == 0.0L || range < epsilon * b) {
        diagnostics.mode = range == 0.0L ? "exact" : "bounds";
        result.estimate = a;
        reporter.report(diagnostics.mode.c_str(), "known_range", 1.0L, 1.0L, a, 0U);
        return result;
    }
    if (!main_sampler) {
        throw std::invalid_argument("RSA main sampler is required");
    }

    auto draw = [&](const RSASampler& sampler) {
        if (result.samples == std::numeric_limits<Count>::max()) {
            throw std::overflow_error("RSA total simulation count exceeds Count range");
        }
        const long double value = sampler();
        ++result.samples;
        if (!std::isfinite(value) || value < a || value > b) {
            throw std::invalid_argument("RSA sampler produced a value outside its known bounds");
        }
        return value;
    };

    OnlineStatistics main_moments;
    auto gsra = [&](long double e, long double d, const char* phase, bool pilot) {
        if (range < e * b) {
            reporter.report(phase, "known_range", 1.0L, 1.0L, a, result.samples);
            return a;
        }
        const long double threshold = stopping_threshold(a, b, e, d);
        diagnostics.stopping_threshold = threshold;
        reporter.report(phase, "spread_sum", 0.0L, threshold, 0.0L, result.samples);
        while (main_moments.sum() < threshold) {
            main_moments.add(draw(main_sampler));
            if (pilot) {
                ++diagnostics.pilot_samples;
            }
            reporter.report(phase, "spread_sum", main_moments.sum(), threshold,
                            main_moments.average(), result.samples);
        }
        reporter.report(phase, "spread_sum", main_moments.sum(), threshold,
                        main_moments.average(), result.samples, true);
        return main_moments.average();
    };

    if (epsilon >= 0.25L) {
        diagnostics.mode = "gsra";
        result.estimate = gsra(epsilon, delta, "gsra", false);
        store_sample_statistics(main_moments, &result);
        diagnostics.estimation_samples_target = main_moments.count();
        return result;
    }
    if (!variance_sampler) {
        throw std::invalid_argument("RSA variance sampler is required for epsilon < 1/4");
    }

    diagnostics.mode = "three-stage";
    const long double root_epsilon = std::sqrt(epsilon);
    const long double mu0 = gsra(root_epsilon, delta / 3.0L, "pilot", true);
    diagnostics.pilot_estimate = mu0;
    if (!(mu0 > 0.0L)) {
        throw std::runtime_error("RSA pilot mean must be positive");
    }
    const long double threshold = stopping_threshold(a, b, epsilon, delta);
    diagnostics.budget_threshold = threshold;
    const long double log_term = std::log(2.0L) - std::log(delta);
    // Algorithm 3 uses the final epsilon/delta threshold here, not the pilot's.
    const long double upsilon2 = 2.0L * (1.0L + root_epsilon) / (1.0L - root_epsilon) *
        (1.0L + std::log(1.5L) / log_term) * threshold;
    diagnostics.upsilon2 = upsilon2;
    const Count pairs = checked_ceil(upsilon2 * epsilon / mu0, "variance pair budget");
    if (pairs > (std::numeric_limits<Count>::max() - result.samples) / 2U) {
        throw std::overflow_error("RSA variance simulation budget exceeds Count range");
    }
    diagnostics.variance_pairs_target = pairs;

    long double squared_difference_sum = 0.0L;
    reporter.report("variance", "sample_pairs", 0.0L, static_cast<long double>(pairs),
                    mu0, result.samples);
    for (Count pair = 0U; pair < pairs; ++pair) {
        const long double first = draw(variance_sampler);
        ++diagnostics.variance_samples;
        const long double second = draw(variance_sampler);
        ++diagnostics.variance_samples;
        const long double diff = first - second;
        squared_difference_sum += diff * diff / 2.0L;
        ++diagnostics.variance_pairs;
        if (!std::isfinite(squared_difference_sum)) {
            throw std::overflow_error("RSA paired variance accumulation is not finite");
        }
        reporter.report("variance", "sample_pairs",
                        static_cast<long double>(diagnostics.variance_pairs),
                        static_cast<long double>(pairs), mu0, result.samples);
    }
    const long double variance = squared_difference_sum / static_cast<long double>(pairs);
    diagnostics.paired_variance = variance;
    const long double rho = std::max(variance, epsilon * mu0 * range);
    const Count target = checked_ceil(upsilon2 * rho / (mu0 * mu0 * range),
                                     "final estimation budget");
    diagnostics.estimation_samples_target = target;
    diagnostics.reused_samples = std::min(target, main_moments.count());

    // Algorithm 3 uses the original main-stream prefix, not a fresh third
    // stream. Keep O(1) statistics; rewind only if that prefix is shorter.
    const bool replay = target < main_moments.count();
    if (replay) {
        if (!rewind_main) {
            throw std::invalid_argument("RSA requires a rewind callback for main-prefix reuse");
        }
        rewind_main();
        main_moments = OnlineStatistics{};
    }
    const Count new_calls = target - main_moments.count();
    if (new_calls > std::numeric_limits<Count>::max() - result.samples) {
        throw std::overflow_error("RSA final simulation budget exceeds Count range");
    }
    reporter.report("estimation", "main_samples", static_cast<long double>(main_moments.count()),
                    static_cast<long double>(target), main_moments.average(), result.samples);
    while (main_moments.count() < target) {
        main_moments.add(draw(main_sampler));
        if (replay) {
            ++diagnostics.replay_samples;
        }
        reporter.report("estimation", "main_samples",
                        static_cast<long double>(main_moments.count()),
                        static_cast<long double>(target), main_moments.average(), result.samples);
    }
    reporter.report("estimation", "main_samples", static_cast<long double>(target),
                    static_cast<long double>(target), main_moments.average(), result.samples, true);
    result.estimate = main_moments.average();
    store_sample_statistics(main_moments, &result);
    return result;
}

}  // namespace htc
