#include "htc/cascade.hpp"

#include <cstddef>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace htc {
namespace {

template <typename IsEdgeLive, typename ThresholdFor>
NodeId simulate_spread_impl(const HybridHypergraph& graph,
                            const std::vector<NodeId>& seeds,
                            IsEdgeLive&& is_edge_live,
                            ThresholdFor&& threshold_for,
                            const char* seed_out_of_range_context) {
    const char* out_of_range_context =
        (seed_out_of_range_context == nullptr) ? "HTCCascadeSimulator"
                                               : seed_out_of_range_context;

    std::vector<std::uint8_t> active(graph.num_nodes(), 0U);
    std::vector<std::uint32_t> hyper_active_count(graph.num_hyperedges(), 0U);
    std::queue<NodeId> queue;

    auto activate = [&](NodeId v) {
        if (active[v] != 0U) {
            return;
        }
        active[v] = 1U;
        queue.push(v);
        for (HyperedgeId hid : graph.incident_hyperedges(v)) {
            ++hyper_active_count[hid];
        }
    };

    for (NodeId seed : seeds) {
        if (seed >= graph.num_nodes()) {
            throw std::out_of_range(std::string("seed out of range in ") + out_of_range_context);
        }
        activate(seed);
    }

    while (!queue.empty()) {
        const NodeId u = queue.front();
        queue.pop();

        for (EdgeId eid : graph.out_edges(u)) {
            const auto& edge = graph.edge(eid);
            if (active[edge.dst] == 0U && is_edge_live(eid, edge)) {
                activate(edge.dst);
            }
        }

        for (HyperedgeId hid : graph.incident_hyperedges(u)) {
            const auto& hyperedge = graph.hyperedge(hid);
            if (hyper_active_count[hid] < threshold_for(hid, hyperedge)) {
                continue;
            }
            for (NodeId v : hyperedge.nodes) {
                if (active[v] == 0U) {
                    activate(v);
                }
            }
        }
    }

    NodeId spread = 0U;
    for (std::uint8_t value : active) {
        spread += (value != 0U) ? 1U : 0U;
    }
    return spread;
}

}  // namespace

NodeId HTCCascadeSimulator::simulate_spread(const HybridHypergraph& graph,
                                            const std::vector<NodeId>& seeds,
                                            Random* random,
                                            const char* seed_out_of_range_context) {
    if (random == nullptr) {
        throw std::invalid_argument("random cannot be null");
    }

    return simulate_spread_impl(
        graph,
        seeds,
        [random](EdgeId, const DirectedEdge& edge) {
            return random->bernoulli(edge.prob);
        },
        [](HyperedgeId, const Hyperedge& hyperedge) {
            return hyperedge.threshold;
        },
        seed_out_of_range_context);
}

NodeId HTCCascadeSimulator::simulate_spread_in_live_edge_world(
    const HybridHypergraph& graph,
    const std::vector<NodeId>& seeds,
    const std::vector<std::uint8_t>& live_edges,
    const std::vector<std::uint32_t>& hyperedge_thresholds,
    const char* seed_out_of_range_context) {
    if (live_edges.size() != static_cast<std::size_t>(graph.num_edges())) {
        throw std::invalid_argument("live-edge vector size does not match graph edge count");
    }
    if (hyperedge_thresholds.size() !=
        static_cast<std::size_t>(graph.num_hyperedges())) {
        throw std::invalid_argument(
            "threshold vector size does not match graph hyperedge count");
    }
    for (HyperedgeId hid = 0U; hid < graph.num_hyperedges(); ++hid) {
        const auto threshold = hyperedge_thresholds[hid];
        const auto size = graph.hyperedge(hid).nodes.size();
        if (threshold < 1U || threshold >= size) {
            throw std::invalid_argument(
                "calibration threshold must satisfy 1 <= threshold <= |h|-1");
        }
    }

    return simulate_spread_impl(
        graph,
        seeds,
        [&live_edges](EdgeId eid, const DirectedEdge&) {
            return live_edges[eid] != 0U;
        },
        [&hyperedge_thresholds](HyperedgeId hid, const Hyperedge&) {
            return hyperedge_thresholds[hid];
        },
        seed_out_of_range_context);
}

NodeId simulate_htc_spread(const HybridHypergraph& graph,
                           const std::vector<NodeId>& seeds,
                           Random* random,
                           const char* seed_out_of_range_context) {
    return HTCCascadeSimulator::simulate_spread(
        graph, seeds, random, seed_out_of_range_context);
}

}  // namespace htc
