#include "htc/exact.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

#include "htc/cascade.hpp"

namespace htc {
namespace {

Count checked_product(Count left, Count right, const char* context) {
    if (right != 0U && left > std::numeric_limits<Count>::max() / right) {
        throw std::overflow_error(std::string(context) + " exceeds uint64 range");
    }
    return left * right;
}

Count checked_sum(Count left, Count right, const char* context) {
    if (left > std::numeric_limits<Count>::max() - right) {
        throw std::overflow_error(std::string(context) + " exceeds uint64 range");
    }
    return left + right;
}

class CompensatedSum {
public:
    void add(long double value) {
        const long double next = sum_ + value;
        correction_ += std::abs(sum_) >= std::abs(value) ? (sum_ - next) + value : (value - next) + sum_;
        sum_ = next;
    }
    long double value() const { return sum_ + correction_; }
private:
    long double sum_ = 0.0L;
    long double correction_ = 0.0L;
};

bool next_combination(std::vector<NodeId>& seeds, NodeId n) {
    for (std::size_t i = seeds.size(); i > 0U; --i) {
        const std::size_t position = i - 1U;
        const NodeId maximum = n - static_cast<NodeId>(seeds.size() - position);
        if (seeds[position] < maximum) {
            ++seeds[position];
            for (std::size_t j = position + 1U; j < seeds.size(); ++j) {
                seeds[j] = seeds[j - 1U] + 1U;
            }
            return true;
        }
    }
    return false;
}

}  // namespace

Count exact_binomial(NodeId n, Budget k) {
    if (k > n) { throw std::invalid_argument("exact budget k must be <= n"); }
    k = std::min(k, n - k);
    Count result = 1;
    for (Count i = 1; i <= k; ++i) {
        Count numerator = static_cast<Count>(n) - k + i;
        Count denominator = i;
        const Count common = std::gcd(numerator, denominator);
        numerator /= common;
        denominator /= common;
        const Count remaining = std::gcd(result, denominator);
        result /= remaining;
        denominator /= remaining;
        if (denominator != 1U) { throw std::logic_error("nonintegral binomial recurrence"); }
        result = checked_product(result, numerator, "C(n,k)");
    }
    return result;
}

HTCExactOracle::HTCExactOracle(const HybridHypergraph& graph, ExactConfig config)
    : graph_(graph), config_(config) {
    if (config_.max_random_edges >= std::numeric_limits<Count>::digits ||
        config_.max_closure_calls == 0U || config_.max_seed_sets == 0U ||
        !std::isfinite(config_.absolute_tolerance) || config_.absolute_tolerance < 0.0L ||
        !std::isfinite(config_.relative_tolerance) || config_.relative_tolerance < 0.0L ||
        !std::isfinite(config_.probability_mass_tolerance) || config_.probability_mass_tolerance <= 0.0L) {
        throw std::invalid_argument("invalid exact-oracle resource limits or numerical tolerances");
    }
    if (graph_.num_nodes() > config_.max_nodes) { throw std::length_error("exact oracle exceeds max_nodes"); }
    graph_.validate();
    deterministic_live_.resize(graph_.num_edges(), 0U);
    for (EdgeId id = 0; id < graph_.num_edges(); ++id) {
        const auto probability = graph_.edge(id).prob;
        if (!std::isfinite(probability)) { throw std::invalid_argument("nonfinite edge probability"); }
        if (probability == 1.0) {
            deterministic_live_[id] = 1U;
        } else if (probability > 0.0 && probability < 1.0) {
            random_edges_.push_back(id);
            probabilities_.push_back(static_cast<long double>(probability));
        }
    }
    if (random_edges_.size() > config_.max_random_edges) {
        throw std::length_error("exact oracle exceeds max_random_edges; no MC fallback is performed");
    }
    worlds_ = Count{1} << static_cast<unsigned>(random_edges_.size());
    for (const auto& hyperedge : graph_.hyperedges()) { thresholds_.push_back(hyperedge.threshold); }
}

ExactPlan HTCExactOracle::plan(Budget k, Count query_count, bool optimize) const {
    if (k > graph_.num_nodes()) { throw std::invalid_argument("exact budget k must be <= n"); }
    if (!optimize && query_count == 0U) { throw std::invalid_argument("evaluate mode requires a seed set"); }
    ExactPlan result;
    result.nodes = graph_.num_nodes();
    result.edges = graph_.num_edges();
    result.hyperedges = graph_.num_hyperedges();
    result.k = k;
    result.random_edges = static_cast<unsigned>(random_edges_.size());
    result.worlds_per_seed_set = worlds_;
    result.query_seed_sets = query_count;
    result.optimization_passes = optimize ? 2U : 0U;
    if (optimize) {
        result.feasible_seed_sets = exact_binomial(graph_.num_nodes(), k);
        if (result.feasible_seed_sets > config_.max_seed_sets) {
            throw std::length_error("exact oracle exceeds max_seed_sets");
        }
    }
    const Count search_evaluations = checked_product(result.feasible_seed_sets, result.optimization_passes,
                                                       "search evaluations");
    result.planned_closure_calls = checked_product(
        checked_sum(search_evaluations, query_count, "seed-set evaluations"), worlds_, "closure calls");
    if (result.planned_closure_calls > config_.max_closure_calls) {
        throw std::length_error("exact oracle exceeds max_closure_calls; no partial optimum is reported");
    }
    return result;
}

void HTCExactOracle::validate_seeds(const std::vector<NodeId>& seeds) const {
    std::vector<std::uint8_t> seen(graph_.num_nodes(), 0U);
    for (NodeId node : seeds) {
        if (node >= graph_.num_nodes()) { throw std::out_of_range("exact seed is out of node range"); }
        if (seen[node] != 0U) { throw std::invalid_argument("exact seed set contains duplicate nodes"); }
        seen[node] = 1U;
    }
}

bool HTCExactOracle::within_tolerance(long double left, long double right) const {
    return std::abs(left - right) <= config_.absolute_tolerance +
        config_.relative_tolerance * std::max(std::abs(left), std::abs(right));
}

ExactEvaluation HTCExactOracle::evaluate_unchecked(const std::vector<NodeId>& seeds) const {
    std::vector<std::uint8_t> live = deterministic_live_;
    CompensatedSum mass, spread;
    for (Count world = 0; world < worlds_; ++world) {
        long double probability = 1.0L;
        for (std::size_t i = 0; i < random_edges_.size(); ++i) {
            const bool present = ((world >> i) & 1U) != 0U;
            live[random_edges_[i]] = present ? 1U : 0U;
            probability *= present ? probabilities_[i] : (1.0L - probabilities_[i]);
        }
        if (!(probability > 0.0L) || !std::isfinite(probability)) {
            throw std::runtime_error("positive world probability underflowed or became nonfinite");
        }
        const NodeId value = HTCCascadeSimulator::simulate_spread_in_live_edge_world(
            graph_, seeds, live, thresholds_, "HTCExactOracle");
        mass.add(probability);
        spread.add(probability * static_cast<long double>(value));
    }
    if (std::abs(mass.value() - 1.0L) > config_.probability_mass_tolerance) {
        throw std::runtime_error("exact world probability mass failed normalization check");
    }
    ExactEvaluation result;
    result.seeds = seeds;
    result.expected_spread = spread.value();
    result.probability_mass = mass.value();
    result.worlds = worlds_;
    result.closure_calls = worlds_;
    return result;
}

ExactEvaluation HTCExactOracle::evaluate(const std::vector<NodeId>& seeds) const {
    validate_seeds(seeds);
    plan(static_cast<Budget>(seeds.size()), 1U, false);
    return evaluate_unchecked(seeds);
}

ExactResult HTCExactOracle::run(Budget k, const std::vector<ExactSeedSet>& queries,
                                 bool optimize, const Progress& progress) const {
    std::unordered_set<std::string> labels;
    for (const auto& query : queries) {
        if (query.label.empty() || !labels.insert(query.label).second) {
            throw std::invalid_argument("query labels must be nonempty and unique");
        }
        validate_seeds(query.seeds);
        if (query.seeds.size() != k) { throw std::invalid_argument("query seed count must equal k"); }
    }
    ExactResult result;
    result.plan = plan(k, static_cast<Count>(queries.size()), optimize);
    result.mode = random_edges_.empty() ? "deterministic_closure_enumeration" : "live_edge_world_enumeration";
    const auto begin = std::chrono::steady_clock::now();
    if (optimize) {
        for (unsigned pass = 1; pass <= 2U; ++pass) {
            std::vector<NodeId> seeds(k);
            std::iota(seeds.begin(), seeds.end(), NodeId{0});
            Count completed = 0;
            do {
                const auto value = evaluate_unchecked(seeds);
                result.closure_calls += value.closure_calls;
                result.probability_mass = value.probability_mass;
                if (pass == 1U) {
                    if (!result.optimum.has_value() || value.expected_spread > *result.optimum) {
                        result.optimum = value.expected_spread;
                        result.optimal_seeds = seeds;
                        result.optimal_tie_count = 1U;
                    } else if (value.expected_spread == *result.optimum) {
                        ++result.optimal_tie_count;
                    }
                    if (!result.minimum.has_value() || value.expected_spread < *result.minimum) {
                        result.minimum = value.expected_spread;
                    }
                } else if (within_tolerance(value.expected_spread, *result.optimum)) {
                    ++result.within_tolerance_optimal_seed_sets;
                }
                ++completed;
                if (progress) { progress(pass, completed, result.plan.feasible_seed_sets); }
            } while (next_combination(seeds, graph_.num_nodes()));
            if (completed != result.plan.feasible_seed_sets) { throw std::logic_error("incomplete seed enumeration"); }
        }
    }
    for (const auto& query : queries) {
        auto value = evaluate_unchecked(query.seeds);
        value.label = query.label;
        if (result.optimum.has_value() && *result.optimum > 0.0L) {
            value.ratio_to_optimum = value.expected_spread / *result.optimum;
        }
        result.closure_calls += value.closure_calls;
        result.probability_mass = value.probability_mass;
        result.evaluations.push_back(std::move(value));
    }
    if (result.closure_calls != result.plan.planned_closure_calls) {
        throw std::logic_error("exact closure count differs from preflight plan");
    }
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    result.complete = true;
    return result;
}

}  // namespace htc
