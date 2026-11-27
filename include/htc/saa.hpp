#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>

#include "htc/exact.hpp"

namespace htc {

inline constexpr Budget kMaxSAABudget = 4;
using SAABudgetFlags = std::array<bool, kMaxSAABudget + 1>;
using SAABudgetSums = std::array<std::vector<Count>, kMaxSAABudget + 1>;

// Small-graph evaluator only. This does not replace the production cascade.
class SmallLiveEdgeClosure {
public:
    explicit SmallLiveEdgeClosure(const HybridHypergraph& graph);
    void set_world(const std::vector<std::uint8_t>& live);
    NodeId spread(const std::vector<NodeId>& seeds) const;
    // Lexicographic combination order; unrequested budget vectors stay empty.
    void accumulate(const SAABudgetFlags& requested, SAABudgetSums& sums) const;

private:
    struct Mask {
        std::uint64_t low = 0, high = 0;
        void add(NodeId node);
        bool contains(NodeId node) const;
        NodeId size() const;
        Mask operator|(Mask other) const;
        bool covers(Mask other) const;
    };
    Mask close(Mask active, const std::vector<Mask>& expansions) const;
    const HybridHypergraph& graph_;
    std::vector<Mask> groups_, expansions_, singletons_;
    std::vector<std::uint32_t> thresholds_;
    bool ready_ = false;
};

struct SAAConfig {
    Count samples = 10000;
    Count validation_samples = 10000;
    std::uint64_t training_seed = 11001;
    std::uint64_t validation_seed = 22001;
    Count max_seed_sets = 1000000;
    Count max_world_evaluations = 1000000000;
    double max_seconds = 600.0;
};

struct SAAOptimum {
    Budget k = 0;
    Count seed_sets = 0, best_sum = 0, worst_sum = 0, tied_seed_sets = 0;
    std::vector<NodeId> seeds;
    double validation_mean = 0.0;
    MCStatistics validation_statistics;
};

struct SAAEvaluation {
    std::string label;
    std::vector<NodeId> seeds;
    Count sample_sum = 0;
    double sample_mean = 0.0;
    double sample_objective_ratio = 0.0;
    double validation_mean = 0.0;
    MCStatistics validation_statistics;
    // Paired on the same held-out worlds; may be negative.
    double validation_difference_from_reference = 0.0;
    MCStatistics validation_difference_statistics;
};

struct SAAPlan {
    std::array<Count, kMaxSAABudget + 1> seed_sets{};
    Count training_world_evaluations = 0, validation_world_evaluations = 0;
};

struct SAAResult {
    bool complete = false;
    SAAPlan plan;
    std::vector<SAAOptimum> optima;
    std::vector<SAAEvaluation> evaluations;
    double training_seconds = 0.0, validation_seconds = 0.0;
};

// Exhaustive seed search on common MC worlds: exact only for the sampled objective.
// Supports 1..128 nodes and budgets 0..4; never claims a true expected OPT.
SAAPlan plan_saa(const HybridHypergraph& graph, const std::vector<Budget>& budgets,
                 Count queries, const SAAConfig& config);
SAAResult run_saa(const HybridHypergraph& graph, const std::vector<Budget>& budgets,
                  const std::vector<ExactSeedSet>& queries, const SAAConfig& config,
                  const std::function<void(const char*, Count, Count)>& progress = {});

}  // namespace htc
