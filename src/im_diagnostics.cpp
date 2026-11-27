#include "htc/im_diagnostics.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <string>

namespace htc {
namespace {

class Writer {
public:
    Writer(std::ostream& out, bool json) : out_(out), json_(json) {}

    template <class T>
    void field(const std::string& name, const T& item) {
        if (json_) {
            out_ << ',' << std::quoted(name) << ':';
        } else {
            out_ << name << '=';
        }
        value(item);
        if (!json_) {
            out_ << '\n';
        }
    }

private:
    template <class T> void value(const T& item) { out_ << item; }
    void value(bool item) { out_ << (item ? "true" : "false"); }
    void value(double item) {
        if (std::isfinite(item)) { out_ << item; } else { out_ << (json_ ? "null" : "NA"); }
    }
    void value(const std::string& item) {
        if (!json_) { out_ << item; return; }
        constexpr char hex[] = "0123456789abcdef";
        out_ << '"';
        for (unsigned char character : item) {
            if (character == '"' || character == '\\') {
                out_ << '\\' << character;
            } else if (character < 0x20U) {
                out_ << "\\u00" << hex[character >> 4U] << hex[character & 15U];
            } else {
                out_ << character;
            }
        }
        out_ << '"';
    }
    template <class T> void value(const std::optional<T>& item) {
        if (item.has_value()) { value(*item); } else { out_ << (json_ ? "null" : "NA"); }
    }
    void value(const std::vector<NodeId>& nodes) {
        if (json_) { out_ << '['; }
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if (i != 0U) { out_ << ','; }
            out_ << nodes[i];
        }
        if (json_) { out_ << ']'; }
    }
    std::ostream& out_;
    bool json_;
};

void candidate_fields(Writer& out, const std::string& prefix, const RTWCandidateDiagnostics& candidate) {
    out.field(prefix + "seeds", candidate.seeds);
    out.field(prefix + "source", candidate.source);
    out.field(prefix + "training_estimate", candidate.training_estimate);
    out.field(prefix + "training_satisfied", candidate.training_satisfied);
    out.field(prefix + "training_estimate_source", std::string(candidate.training_estimate.has_value()
        ? "shared_training_rtw" : "not_evaluated"));
    const auto& validation = candidate.validation;
    out.field(prefix + "validation_available", validation.available);
    out.field(prefix + "validation_source", std::string(validation.available ? "independent_adaptive_rtw" : "not_run"));
    out.field(prefix + "validation_estimate", validation.available ? std::optional<double>(validation.estimate) : std::nullopt);
    out.field(prefix + "validation_samples", validation.samples);
    out.field(prefix + "validation_satisfied", validation.satisfied);
    out.field(prefix + "validation_epsilon", validation.available ? std::optional<double>(validation.epsilon) : std::nullopt);
    out.field(prefix + "validation_delta", validation.available ? std::optional<double>(validation.delta) : std::nullopt);
    out.field(prefix + "validation_random_seed", validation.available ? std::optional<std::uint64_t>(validation.random_seed) : std::nullopt);
}

void fields(Writer& out, const IMResult& result) {
    out.field("im_diagnostics_version", std::string("p4_v1"));
    out.field("certificate_available", result.certificate_available);
    out.field("certificate_status", result.certificate_status);
    out.field("certificate_source", result.certificate_source);
    out.field("certificate_upper_bound", result.certificate_upper_bound);
    out.field("certificate_influence_lower_bound", result.certificate_influence_lower_bound);
    out.field("certificate_delta", result.certificate_delta);
    out.field("certificate_required_rtw_samples", result.certificate_required_rtw_samples);
    out.field("certificate_legacy_estimate", result.certificate_legacy_estimate);
    out.field("upper_bound_B_source", result.upper_bound_B_source);
    out.field("opimc_confidence_upper_bound", result.opimc_confidence_upper_bound);
    out.field("opimc_converged", result.opimc_converged);
    candidate_fields(out, "rtw_candidate_s_prime_", result.rtw_candidate_s_prime);
    candidate_fields(out, "rtw_candidate_s_plus_", result.rtw_candidate_s_plus);
    out.field("rtw_selected_candidate", result.rtw_selected_candidate);
    out.field("rtw_training_random_seed", result.rtw_training_random_seed);
    out.field("rtw_representation_version", result.rtw_representation_version);
    out.field("rtw_witness_size_definition", std::string("logical_expanded_formula_nodes_dependencies_gates_inputs"));
    out.field("rtw_total_compressed_hyperedges", result.rtw_total_compressed_hyperedges);
    out.field("rtw_total_member_incidences", result.rtw_total_member_incidences);
    out.field("rtw_total_stored_structure_units", result.rtw_total_stored_structure_units);
    out.field("rtw_avg_compressed_hyperedges", result.rtw_avg_compressed_hyperedges);
    out.field("rtw_avg_member_incidences", result.rtw_avg_member_incidences);
    out.field("rtw_avg_stored_structure_units", result.rtw_avg_stored_structure_units);
    out.field("rtw_gain_changed_candidates", result.rtw_gain_changed_candidates);
    const auto& profile = result.rtw_profile;
    out.field("rtw_profile_enabled", profile.enabled);
    out.field("rtw_profile_witness_generation_seconds", profile.witness_generation_seconds);
    out.field("rtw_profile_sample_ingestion_seconds", profile.sample_ingestion_seconds);
    out.field("rtw_profile_occurrence_index_seconds", profile.occurrence_index_seconds);
    out.field("rtw_profile_state_initialization_seconds", profile.state_initialization_seconds);
    out.field("rtw_profile_gain_initialization_seconds", profile.gain_initialization_seconds);
    out.field("rtw_profile_best_candidate_seconds", profile.best_candidate_seconds);
    out.field("rtw_profile_true_propagation_seconds", profile.true_propagation_seconds);
    out.field("rtw_profile_local_candidates_seconds", profile.local_candidates_seconds);
    out.field("rtw_profile_candidate_propagation_seconds", profile.candidate_propagation_seconds);
    out.field("rtw_profile_gain_writeback_seconds", profile.gain_writeback_seconds);
    out.field("rtw_profile_progress_score_seconds", profile.progress_score_seconds);
    out.field("rtw_profile_progress_cache_hits", profile.progress_cache_hits);
    out.field("rtw_profile_progress_cache_misses", profile.progress_cache_misses);
    const double sampling_measured = profile.witness_generation_seconds + profile.sample_ingestion_seconds +
        profile.occurrence_index_seconds + profile.state_initialization_seconds + profile.gain_initialization_seconds;
    const double greedy_measured = profile.best_candidate_seconds + profile.true_propagation_seconds +
        profile.local_candidates_seconds + profile.candidate_propagation_seconds + profile.gain_writeback_seconds;
    out.field("rtw_profile_sampling_residual_seconds", profile.enabled
        ? std::optional<double>(std::max(0.0, result.time_sampling_seconds - sampling_measured)) : std::nullopt);
    out.field("rtw_profile_greedy_residual_seconds", profile.enabled
        ? std::optional<double>(std::max(0.0, result.time_greedy_seconds - greedy_measured)) : std::nullopt);
}

}  // namespace

void write_im_diagnostics_json(std::ostream& out, const IMResult& result) {
    Writer writer(out, true);
    fields(writer, result);
}

void write_im_diagnostics_text(std::ostream& out, const IMResult& result) {
    Writer writer(out, false);
    fields(writer, result);
}

}  // namespace htc
