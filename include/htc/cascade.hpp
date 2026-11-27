#pragma once

#include <vector>

#include "htc/graph.hpp"
#include "htc/random.hpp"
#include "htc/types.hpp"

namespace htc {

class HTCCascadeSimulator {
public:
    static NodeId simulate_spread(
        const HybridHypergraph& graph,
        const std::vector<NodeId>& seeds,
        Random* random,
        const char* seed_out_of_range_context = "HTCCascadeSimulator");

    // Evaluates one pre-sampled IC live-edge world with caller-provided gate
    // thresholds. This keeps different calibration candidates on identical
    // random worlds and therefore reduces their comparison variance.
    static NodeId simulate_spread_in_live_edge_world(
        const HybridHypergraph& graph,
        const std::vector<NodeId>& seeds,
        const std::vector<std::uint8_t>& live_edges,
        const std::vector<std::uint32_t>& hyperedge_thresholds,
        const char* seed_out_of_range_context = "HTCCascadeSimulator");
};

NodeId simulate_htc_spread(const HybridHypergraph& graph,
                           const std::vector<NodeId>& seeds,
                           Random* random,
                           const char* seed_out_of_range_context = "HTCCascadeSimulator");

}  // namespace htc
