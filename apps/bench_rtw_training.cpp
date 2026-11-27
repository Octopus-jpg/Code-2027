#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#include "htc/io.hpp"
#include "htc/random.hpp"
#include "htc/rtw.hpp"
#include "htc/runtime_clock.hpp"

namespace {

using Clock = std::chrono::steady_clock;

std::string quoted(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') {
            out << '\\' << ch;
        } else if (ch < 32U) {
            out << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                << static_cast<unsigned>(ch) << std::dec;
        } else {
            out << ch;
        }
    }
    out << '"';
    return out.str();
}

std::uint64_t unsigned_arg(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected an unsigned integer: " + text);
    }
    return std::stoull(text);
}

struct Memory {
    std::uint64_t rss = 0;
    std::uint64_t peak = 0;
    std::uint64_t allocated = 0;
    bool allocator_available = false;
};

Memory memory() {
    Memory result;
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        std::istringstream fields(line);
        std::string key;
        fields >> key;
        if (key == "VmRSS:") fields >> result.rss;
        if (key == "VmHWM:") fields >> result.peak;
    }
#if defined(__unix__) || defined(__APPLE__)
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss > 0) {
#if defined(__APPLE__)
        result.peak = std::max(result.peak, static_cast<std::uint64_t>(usage.ru_maxrss / 1024));
#else
        result.peak = std::max(result.peak, static_cast<std::uint64_t>(usage.ru_maxrss));
#endif
    }
#endif
#if defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 33)
    const auto info = mallinfo2();
    result.allocated = static_cast<std::uint64_t>(info.uordblks) +
                       static_cast<std::uint64_t>(info.hblkhd);
    result.allocator_available = true;
#endif
#endif
    return result;
}

std::string allocated_json(const Memory& value) {
    return value.allocator_available ? std::to_string(value.allocated) : "null";
}

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Report {
    std::filesystem::path directory;
    std::ofstream stages;
    std::ofstream samples;
    Clock::time_point begin = Clock::now();
    std::string last_phase = "process_start";

    explicit Report(std::filesystem::path path) : directory(std::move(path)) {
        if (!std::filesystem::create_directories(directory)) {
            throw std::runtime_error("refusing existing output directory: " + directory.string());
        }
        stages.open(directory / "stages.jsonl");
        samples.open(directory / "samples.jsonl");
        if (!stages || !samples) throw std::runtime_error("cannot open diagnostic output");
        stages << std::setprecision(17);
        samples << std::setprecision(17);
        status("running", "");
    }

    void status(const std::string& value, const std::string& message) {
        std::ofstream out(directory / "status.json");
        out << "{\"status\":" << quoted(value) << ",\"last_phase\":" << quoted(last_phase)
            << ",\"message\":" << quoted(message) << ",\"full_im_run\":false}\n";
    }

    Memory stage(const std::string& phase, double duration, htc::Count completed) {
        last_phase = phase;
        const Memory snapshot = memory();
        stages << "{\"phase\":" << quoted(phase) << ",\"seconds\":" << duration
               << ",\"total_elapsed_seconds\":" << seconds(begin)
               << ",\"samples_completed\":" << completed << ",\"rss_kib\":" << snapshot.rss
               << ",\"process_peak_rss_kib\":" << snapshot.peak
               << ",\"allocator_allocated_bytes\":" << allocated_json(snapshot) << '}' << std::endl;
        std::cout << "[rtw-training-bench] phase=" << phase << ", seconds=" << duration
                  << ", samples=" << completed << ", rss_kib=" << snapshot.rss
                  << ", process_peak_rss_kib=" << snapshot.peak
                  << ", allocator_allocated_bytes=" << allocated_json(snapshot) << std::endl;
        status("running", "");
        return snapshot;
    }
};

void run(const std::filesystem::path& data, htc::Count count, std::uint64_t seed, Report& report) {
    htc::reset_runtime_clock();
    report.stage("load_started", 0.0, 0);
    auto start = Clock::now();
    const auto graph = htc::load_hybrid_hypergraph_from_files(
        (data / "edges.txt").string(), (data / "hyperedges.txt").string(),
        (data / "hyperedge_thresholds_uniform.txt").string());
    const double load_seconds = seconds(start);
    const Memory graph_memory = report.stage("graph_loaded", load_seconds, 0);
    if (graph.num_nodes() == 0U) throw std::invalid_argument("empty graph");

    // Match RTWGreedy::run_practical's independent training stream and call order.
    htc::Random random(seed + 1U);
    htc::RTWSampler sampler(graph);
    htc::RTWCollection collection;
    collection.set_profiling(true);
    htc::RTWStats stats;
    htc::Count maximum_nodes = 0, maximum_units = 0;
    double generation_seconds = 0.0, ingestion_seconds = 0.0;
    report.stage("sampling_started", 0.0, 0);
    const auto sampling_begin = Clock::now();
    for (htc::Count index = 0; index < count; ++index) {
        std::cout << "[rtw-training-bench] sample started=" << index + 1U << '/' << count << std::endl;
        start = Clock::now();
        auto sample = sampler.sample(random);
        const double generation = seconds(start);
        generation_seconds += generation;
        stats.add_sample(sample);
        const auto root = sample.root;
        const auto nodes = sample.formula_nodes.size();
        const auto deps = sample.deps.size();
        const auto hyperedges = sample.hyperedges.size();
        const auto members = sample.member_incidence_count();
        const auto units = sample.stored_structure_units();
        maximum_nodes = std::max(maximum_nodes, static_cast<htc::Count>(nodes));
        maximum_units = std::max(maximum_units, units);
        start = Clock::now();
        collection.add_sample(std::move(sample));
        const double ingestion = seconds(start);
        ingestion_seconds += ingestion;
        const Memory snapshot = report.stage("sample_stored", generation + ingestion, index + 1U);
        report.samples << "{\"sample_id\":" << index << ",\"root\":" << root
                       << ",\"formula_nodes\":" << nodes << ",\"dependencies\":" << deps
                       << ",\"compressed_hyperedges\":" << hyperedges
                       << ",\"member_incidences\":" << members << ",\"stored_structure_units\":" << units
                       << ",\"generation_seconds\":" << generation << ",\"ingestion_seconds\":" << ingestion
                       << ",\"rss_kib\":" << snapshot.rss
                       << ",\"allocator_allocated_bytes\":" << allocated_json(snapshot) << '}' << std::endl;
    }
    const double sampling_seconds = seconds(sampling_begin);
    const Memory samples_memory = report.stage("sampling_done", sampling_seconds, count);

    report.stage("occurrence_index_started", 0.0, count);
    start = Clock::now();
    collection.build_global_occurrence_index(graph.num_nodes());
    const double index_seconds = seconds(start);
    const Memory index_memory = report.stage("occurrence_index_done", index_seconds, count);
    report.stage("state_initialization_started", 0.0, count);
    start = Clock::now();
    collection.initialize_incremental_state();
    const double state_seconds = seconds(start);
    const Memory state_memory = report.stage("state_initialization_done", state_seconds, count);
    report.stage("gain_initialization_started", 0.0, count);
    start = Clock::now();
    collection.initialize_gain_cache();
    const double gain_seconds = seconds(start);
    const Memory final_memory = report.stage("gain_initialization_done", gain_seconds, count);

    std::ofstream out(report.directory / "summary.json");
    if (!out) throw std::runtime_error("cannot write summary");
    out << std::setprecision(17)
        << "{\n  \"status\":\"completed\",\n  \"benchmark\":\"rtw_greedy_p_training_only\",\n"
        << "  \"full_im_run\":false,\n  \"opimc_run\":false,\n  \"seed_selection_run\":false,\n"
        << "  \"validation_run\":false,\n  \"final_mc_run\":false,\n  \"profiling_enabled\":true,\n"
        << "  \"data_directory\":" << quoted(data.string()) << ",\n  \"main_seed\":" << seed
        << ",\n  \"training_seed\":" << seed + 1U << ",\n  \"n\":" << graph.num_nodes()
        << ",\n  \"m\":" << graph.num_edges() << ",\n  \"hyperedges\":" << graph.num_hyperedges()
        << ",\n  \"samples\":" << count << ",\n  \"load_seconds\":" << load_seconds
        << ",\n  \"sampling_seconds\":" << sampling_seconds
        << ",\n  \"witness_generation_seconds\":" << generation_seconds
        << ",\n  \"sample_ingestion_seconds\":" << ingestion_seconds
        << ",\n  \"occurrence_index_seconds\":" << index_seconds
        << ",\n  \"state_initialization_seconds\":" << state_seconds
        << ",\n  \"gain_initialization_seconds\":" << gain_seconds
        << ",\n  \"initialization_total_seconds\":" << index_seconds + state_seconds + gain_seconds
        << ",\n  \"avg_formula_nodes\":" << stats.avg_formula_nodes()
        << ",\n  \"max_formula_nodes\":" << maximum_nodes
        << ",\n  \"avg_dependencies\":" << stats.avg_dependencies()
        << ",\n  \"avg_compressed_hyperedges\":" << stats.avg_compressed_hyperedges()
        << ",\n  \"avg_member_incidences\":" << stats.avg_member_incidences()
        << ",\n  \"avg_stored_structure_units\":" << stats.avg_stored_structure_units()
        << ",\n  \"max_stored_structure_units\":" << maximum_units
        << ",\n  \"avg_logical_witness_size\":" << stats.avg_witness_size()
        << ",\n  \"occurrence_entries\":" << collection.stats().occurrence_index_entries
        << ",\n  \"rss_after_graph_kib\":" << graph_memory.rss
        << ",\n  \"rss_after_samples_kib\":" << samples_memory.rss
        << ",\n  \"rss_after_index_kib\":" << index_memory.rss
        << ",\n  \"rss_after_state_kib\":" << state_memory.rss
        << ",\n  \"rss_after_gain_init_kib\":" << final_memory.rss
        << ",\n  \"process_peak_rss_kib\":" << final_memory.peak
        << ",\n  \"allocator_after_graph_bytes\":" << allocated_json(graph_memory)
        << ",\n  \"allocator_after_samples_bytes\":" << allocated_json(samples_memory)
        << ",\n  \"allocator_after_index_bytes\":" << allocated_json(index_memory)
        << ",\n  \"allocator_after_state_bytes\":" << allocated_json(state_memory)
        << ",\n  \"allocator_after_gain_init_bytes\":" << allocated_json(final_memory)
        << ",\n  \"memory_note\":\"RSS includes allocator retention; peak is cumulative. Allocator snapshots use glibc mallinfo2 uordblks+hblkhd, include allocation overhead, and are not RSS or exact object-owned bytes.\"\n}\n";
    out.close();
    if (!out) throw std::runtime_error("failed to flush summary");
    report.status("completed", "training only; no optimized seed set or influence estimate produced");
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path data, output;
    htc::Count count = 10;
    std::uint64_t seed = 1;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string key(argv[i]);
            if (key == "--help") {
                std::cout << "bench_rtw_training --data <dir> --output-dir <new-dir> [--samples 10] [--seed 1]\n";
                return 0;
            }
            if (i + 1 == argc) throw std::invalid_argument("missing value: " + key);
            const std::string value(argv[++i]);
            if (key == "--data") data = value;
            else if (key == "--output-dir") output = value;
            else if (key == "--samples") count = unsigned_arg(value);
            else if (key == "--seed") seed = unsigned_arg(value);
            else throw std::invalid_argument("unknown option: " + key);
        }
        if (data.empty() || output.empty() || count == 0U || seed == std::numeric_limits<std::uint64_t>::max()) {
            throw std::invalid_argument("data/output required, samples > 0, and seed+1 must fit uint64");
        }
        data = std::filesystem::absolute(data);
        Report report(std::filesystem::absolute(output));
        try {
            run(data, count, seed, report);
        } catch (const std::exception& error) {
            report.status("failed", error.what());
            throw;
        }
    } catch (const std::exception& error) {
        std::cerr << "bench_rtw_training failed: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}
