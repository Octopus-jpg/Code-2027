#include "htc/saa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

#include "htc/random.hpp"
#include "htc/statistics.hpp"

namespace htc {
namespace {

using Clock = std::chrono::steady_clock;

Count product(Count a, Count b) {
    if (b && a > std::numeric_limits<Count>::max() / b) {
        throw std::overflow_error("SAA work/accumulator count overflow");
    }
    return a * b;
}

Count sum(Count a, Count b) {
    if (a > std::numeric_limits<Count>::max() - b) {
        throw std::overflow_error("SAA work count overflow");
    }
    return a + b;
}

unsigned popcount(std::uint64_t value) {
    return static_cast<unsigned>(__builtin_popcountll(value));
}

void draw_world(const HybridHypergraph& graph, Random& random, std::vector<std::uint8_t>& live) {
    // Draw every edge before visiting seeds, including edges never traversed by a cascade.
    for (EdgeId id = 0; id < graph.num_edges(); ++id) {
        const auto p = graph.edge(id).prob;
        live[id] = p == 1.0 || (p > 0.0 && random.bernoulli(p));
    }
}

void validate_seeds(const std::vector<NodeId>& seeds, NodeId n) {
    std::set<NodeId> seen;
    for (auto node : seeds) {
        if (node >= n || !seen.insert(node).second) {
            throw std::invalid_argument("invalid or duplicate SAA seed");
        }
    }
}

bool next_combination(std::vector<NodeId>& seeds, NodeId n) {
    for (std::size_t i = seeds.size(); i-- > 0;) {
        if (seeds[i] < n - seeds.size() + i) {
            ++seeds[i];
            for (std::size_t j = i + 1; j < seeds.size(); ++j) { seeds[j] = seeds[j - 1] + 1; }
            return true;
        }
    }
    return false;
}

}  // namespace

void SmallLiveEdgeClosure::Mask::add(NodeId node) {
    if (node < 64) { low |= std::uint64_t{1} << node; }
    else { high |= std::uint64_t{1} << (node - 64); }
}

bool SmallLiveEdgeClosure::Mask::contains(NodeId node) const {
    return node < 64 ? (low & (std::uint64_t{1} << node)) != 0
                     : (high & (std::uint64_t{1} << (node - 64))) != 0;
}

NodeId SmallLiveEdgeClosure::Mask::size() const { return popcount(low) + popcount(high); }

SmallLiveEdgeClosure::Mask SmallLiveEdgeClosure::Mask::operator|(Mask other) const {
    return {low | other.low, high | other.high};
}

bool SmallLiveEdgeClosure::Mask::covers(Mask other) const {
    return (low & other.low) == other.low && (high & other.high) == other.high;
}

SmallLiveEdgeClosure::SmallLiveEdgeClosure(const HybridHypergraph& graph) : graph_(graph) {
    graph_.validate();
    if (!graph_.num_nodes() || graph_.num_nodes() > 128) {
        throw std::invalid_argument("small-world evaluator requires 1..128 nodes");
    }
    for (const auto& h : graph_.hyperedges()) {
        Mask members;
        for (auto node : h.nodes) { members.add(node); }
        groups_.push_back(members);
        thresholds_.push_back(h.threshold);
    }
}

SmallLiveEdgeClosure::Mask SmallLiveEdgeClosure::close(Mask active,
                                                       const std::vector<Mask>& expansions) const {
    bool changed;
    do {
        changed = false;
        for (std::size_t h = 0; h < groups_.size(); ++h) {
            const auto members = groups_[h];
            if (!active.covers(members) &&
                popcount(active.low & members.low) + popcount(active.high & members.high) >= thresholds_[h]) {
                active = active | expansions[h];
                changed = true;
            }
        }
    } while (changed);
    return active;
}

void SmallLiveEdgeClosure::set_world(const std::vector<std::uint8_t>& live) {
    if (live.size() != graph_.num_edges()) { throw std::invalid_argument("wrong live-edge vector size"); }
    const NodeId n = graph_.num_nodes();
    std::vector<Mask> reach(n);
    for (NodeId v = 0; v < n; ++v) { reach[v].add(v); }
    for (EdgeId id = 0; id < graph_.num_edges(); ++id) {
        if (live[id]) { reach[graph_.edge(id).src].add(graph_.edge(id).dst); }
    }
    // Bitset Warshall gives ordinary transitive closures, including cyclic paths.
    for (NodeId k = 0; k < n; ++k) {
        for (NodeId v = 0; v < n; ++v) {
            if (reach[v].contains(k)) { reach[v] = reach[v] | reach[k]; }
        }
    }
    expansions_.assign(groups_.size(), {});
    for (std::size_t h = 0; h < groups_.size(); ++h) {
        for (auto v : graph_.hyperedge(static_cast<HyperedgeId>(h)).nodes) {
            expansions_[h] = expansions_[h] | reach[v];
        }
    }
    singletons_.resize(n);
    for (NodeId v = 0; v < n; ++v) { singletons_[v] = close(reach[v], expansions_); }
    // Each expansion is now the union of singleton HTC closures of the members.
    for (std::size_t h = 0; h < groups_.size(); ++h) {
        expansions_[h] = {};
        for (auto v : graph_.hyperedge(static_cast<HyperedgeId>(h)).nodes) {
            expansions_[h] = expansions_[h] | singletons_[v];
        }
    }
    ready_ = true;
}

NodeId SmallLiveEdgeClosure::spread(const std::vector<NodeId>& seeds) const {
    if (!ready_) { throw std::logic_error("set_world must precede spread"); }
    validate_seeds(seeds, graph_.num_nodes());
    Mask active;
    for (auto v : seeds) { active = active | singletons_[v]; }
    return close(active, expansions_).size();
}

void SmallLiveEdgeClosure::accumulate(const SAABudgetFlags& requested, SAABudgetSums& sums) const {
    if (!ready_) { throw std::logic_error("set_world must precede accumulate"); }
    for (Budget k = 0; k <= kMaxSAABudget; ++k) {
        if (requested[k] && sums[k].size() != exact_binomial(graph_.num_nodes(), k)) {
            throw std::invalid_argument("wrong SAA accumulator size");
        }
    }
    std::size_t pair = 0, triple = 0, quadruple = 0;
    for (NodeId i = 0; i < graph_.num_nodes(); ++i) {
        const auto a = singletons_[i];
        if (requested[1]) { sums[1][i] += a.size(); }
        if (!requested[2] && !requested[3] && !requested[4]) { continue; }
        for (NodeId j = i + 1; j < graph_.num_nodes(); ++j) {
            const auto b = close(a | singletons_[j], expansions_);
            if (requested[2]) { sums[2][pair++] += b.size(); }
            if (requested[3] || requested[4]) {
                for (NodeId k = j + 1; k < graph_.num_nodes(); ++k) {
                    const auto c = close(b | singletons_[k], expansions_);
                    if (requested[3]) { sums[3][triple++] += c.size(); }
                    if (requested[4]) {
                        for (NodeId l = k + 1; l < graph_.num_nodes(); ++l) {
                            sums[4][quadruple++] += close(c | singletons_[l], expansions_).size();
                        }
                    }
                }
            }
        }
    }
}

SAAPlan plan_saa(const HybridHypergraph& graph, const std::vector<Budget>& budgets,
                 Count queries, const SAAConfig& config) {
    graph.validate();
    if (!graph.num_nodes() || graph.num_nodes() > 128 || budgets.empty() ||
        !config.samples || config.validation_samples < 2 ||
        config.training_seed == config.validation_seed ||
        !std::isfinite(config.max_seconds) || config.max_seconds <= 0) {
        throw std::invalid_argument("invalid SAA graph, worlds, independent streams or time budget");
    }
    SAAPlan plan;
    Count sets = 0;
    std::set<Budget> seen;
    for (auto k : budgets) {
        if (k > kMaxSAABudget || k > graph.num_nodes() || !seen.insert(k).second) {
            throw std::invalid_argument("SAA budgets must be distinct, in 0..min(4,n)");
        }
        plan.seed_sets[k] = exact_binomial(graph.num_nodes(), k);
        sets = sum(sets, plan.seed_sets[k]);
    }
    if (sets > config.max_seed_sets) { throw std::length_error("SAA exceeds max_seed_sets"); }
    // Include all required prefixes, even if their budgets were not requested.
    Count prefixes = graph.num_nodes();
    const auto largest = *std::max_element(budgets.begin(), budgets.end());
    for (Budget k = 2; k <= largest; ++k) { prefixes = sum(prefixes, exact_binomial(graph.num_nodes(), k)); }
    plan.training_world_evaluations = product(sum(prefixes, queries), config.samples);
    plan.validation_world_evaluations = product(sum(budgets.size(), queries), config.validation_samples);
    if (sum(plan.training_world_evaluations, plan.validation_world_evaluations) > config.max_world_evaluations) {
        throw std::length_error("SAA exceeds max_world_evaluations; no partial optimum is published");
    }
    product(config.samples, graph.num_nodes());  // Integer totals cannot overflow.
    return plan;
}

SAAResult run_saa(const HybridHypergraph& graph, const std::vector<Budget>& budgets,
                  const std::vector<ExactSeedSet>& queries, const SAAConfig& config,
                  const std::function<void(const char*, Count, Count)>& progress) {
    SAAResult result;
    result.plan = plan_saa(graph, budgets, queries.size(), config);
    SAABudgetFlags requested{};
    SAABudgetSums sums;
    for (auto k : budgets) { requested[k] = true; sums[k].resize(result.plan.seed_sets[k]); }
    std::set<std::string> labels;
    for (const auto& query : queries) {
        validate_seeds(query.seeds, graph.num_nodes());
        if (query.seeds.size() > kMaxSAABudget || !requested[query.seeds.size()] || query.label.empty() ||
            !labels.insert(query.label).second) {
            throw std::invalid_argument("query labels must be unique and budgets must be requested");
        }
        SAAEvaluation evaluation;
        evaluation.label = query.label;
        evaluation.seeds = query.seeds;
        result.evaluations.push_back(evaluation);
    }
    const auto start = Clock::now();
    auto checkpoint = [&](const char* phase, Count done, Count total) {
        if (std::chrono::duration<double>(Clock::now() - start).count() > config.max_seconds) {
            throw std::runtime_error("SAA time limit reached; no partial optimum is published");
        }
        if (progress && (done == total || done % std::max<Count>(1, total / 20) == 0)) {
            progress(phase, done, total);
        }
    };
    SmallLiveEdgeClosure evaluator(graph);
    std::vector<std::uint8_t> live(graph.num_edges());
    Random training(config.training_seed);
    for (Count world = 0; world < config.samples; ++world) {
        draw_world(graph, training, live);
        evaluator.set_world(live);
        evaluator.accumulate(requested, sums);
        for (auto& query : result.evaluations) { query.sample_sum += evaluator.spread(query.seeds); }
        checkpoint("training", world + 1, config.samples);
    }
    for (Budget k = 0; k <= kMaxSAABudget; ++k) {
        if (!requested[k]) { continue; }
        const auto best = std::max_element(sums[k].begin(), sums[k].end());
        SAAOptimum optimum;
        optimum.k = k;
        optimum.seed_sets = sums[k].size();
        optimum.best_sum = *best;
        optimum.worst_sum = *std::min_element(sums[k].begin(), sums[k].end());
        optimum.tied_seed_sets = std::count(sums[k].begin(), sums[k].end(), *best);
        std::vector<NodeId> seeds(k);
        std::iota(seeds.begin(), seeds.end(), NodeId{0});
        for (auto index = static_cast<std::size_t>(best - sums[k].begin()); index; --index) {
            if (!next_combination(seeds, graph.num_nodes())) { throw std::logic_error("combination index mismatch"); }
        }
        optimum.seeds = seeds;
        result.optima.push_back(optimum);
    }
    result.training_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    Random validation(config.validation_seed);
    std::vector<OnlineStatistics> reference_stats(result.optima.size()), query_stats(queries.size()), differences(queries.size());
    std::array<NodeId, kMaxSAABudget + 1> reference_spread{};
    for (Count world = 0; world < config.validation_samples; ++world) {
        draw_world(graph, validation, live);
        evaluator.set_world(live);
        for (std::size_t i = 0; i < result.optima.size(); ++i) {
            const auto value = evaluator.spread(result.optima[i].seeds);
            reference_stats[i].add(value);
            reference_spread[result.optima[i].k] = value;
        }
        for (std::size_t i = 0; i < queries.size(); ++i) {
            const auto value = evaluator.spread(queries[i].seeds);
            query_stats[i].add(value);
            differences[i].add(static_cast<long double>(value) - reference_spread[queries[i].seeds.size()]);
        }
        checkpoint("validation", world + 1, config.validation_samples);
    }
    for (std::size_t i = 0; i < result.optima.size(); ++i) {
        result.optima[i].validation_mean = reference_stats[i].average();
        result.optima[i].validation_statistics = reference_stats[i].summarize();
    }
    for (std::size_t i = 0; i < queries.size(); ++i) {
        auto& value = result.evaluations[i];
        value.sample_mean = static_cast<double>(value.sample_sum) / config.samples;
        const auto optimum = std::find_if(result.optima.begin(), result.optima.end(), [&](const auto& reference) {
            return reference.k == queries[i].seeds.size();
        });
        // Empty seeds yield zero; the undefined 0/0 ratio is written as null by the CLI.
        value.sample_objective_ratio = optimum->best_sum ? static_cast<double>(value.sample_sum) / optimum->best_sum : 0;
        value.validation_mean = query_stats[i].average();
        value.validation_statistics = query_stats[i].summarize();
        value.validation_difference_from_reference = differences[i].average();
        value.validation_difference_statistics = differences[i].summarize();
    }
    result.validation_seconds = std::chrono::duration<double>(Clock::now() - start).count() - result.training_seconds;
    result.complete = true;
    return result;
}

}  // namespace htc
