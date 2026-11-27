#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "htc/graph.hpp"

namespace htc {

struct ExactConfig {
    NodeId max_nodes = 64;
    unsigned max_random_edges = 12;
    Count max_seed_sets = 1000000;
    Count max_closure_calls = 10000000;
    long double absolute_tolerance = 1e-12L;
    long double relative_tolerance = 1e-12L;
    long double probability_mass_tolerance = 1e-12L;
};

struct ExactSeedSet {
    std::string label;
    std::vector<NodeId> seeds;
};

struct ExactEvaluation {
    std::string label;
    std::vector<NodeId> seeds;
    long double expected_spread = 0.0L;
    long double probability_mass = 0.0L;
    Count worlds = 0;
    Count closure_calls = 0;
    std::optional<long double> ratio_to_optimum;
};

struct ExactPlan {
    NodeId nodes = 0;
    EdgeId edges = 0;
    HyperedgeId hyperedges = 0;
    Budget k = 0;
    unsigned random_edges = 0;
    Count worlds_per_seed_set = 0;
    Count feasible_seed_sets = 0;
    Count query_seed_sets = 0;
    unsigned optimization_passes = 0;
    Count planned_closure_calls = 0;
};

struct ExactResult {
    bool complete = false;
    std::string mode;
    ExactPlan plan;
    std::optional<long double> optimum;
    std::optional<long double> minimum;
    std::vector<NodeId> optimal_seeds;
    // Equality in the computed long-double arithmetic, not rational arithmetic.
    Count optimal_tie_count = 0;
    Count within_tolerance_optimal_seed_sets = 0;
    long double probability_mass = 0.0L;
    Count closure_calls = 0;
    double seconds = 0.0;
    std::vector<ExactEvaluation> evaluations;
};

Count exact_binomial(NodeId n, Budget k);

// Requires a finalized graph, which must remain unchanged during its lifetime.
class HTCExactOracle {
public:
    using Progress = std::function<void(unsigned, Count, Count)>;

    explicit HTCExactOracle(const HybridHypergraph& graph, ExactConfig config = {});
    ExactPlan plan(Budget k, Count query_count, bool optimize = true) const;
    ExactEvaluation evaluate(const std::vector<NodeId>& seeds) const;
    ExactResult run(Budget k, const std::vector<ExactSeedSet>& queries = {},
                    bool optimize = true, const Progress& progress = {}) const;

private:
    void validate_seeds(const std::vector<NodeId>& seeds) const;
    ExactEvaluation evaluate_unchecked(const std::vector<NodeId>& seeds) const;
    bool within_tolerance(long double left, long double right) const;

    const HybridHypergraph& graph_;
    ExactConfig config_;
    std::vector<EdgeId> random_edges_;
    std::vector<long double> probabilities_;
    std::vector<std::uint8_t> deterministic_live_;
    std::vector<std::uint32_t> thresholds_;
    Count worlds_ = 0;
};

}  // namespace htc
