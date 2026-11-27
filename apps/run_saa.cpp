#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include "htc/io.hpp"
#include "htc/saa.hpp"

namespace {
using Path = std::filesystem::path;

htc::Count number(const std::string& text) {
    if (text.empty() || !std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isdigit(c); })) {
        throw std::invalid_argument("expected an unsigned integer: " + text);
    }
    return std::stoull(text);
}

std::string read(const Path& path) {
    std::ifstream file(path);
    if (!file) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::vector<htc::NodeId> seeds(const std::string& text) {
    std::istringstream lines(text);
    std::vector<htc::NodeId> nodes;
    for (std::string line; std::getline(lines, line);) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) { line.resize(comment); }
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream tokens(line);
        for (std::string token; tokens >> token;) {
            const auto value = number(token);
            if (value >= htc::kInvalidNodeId) { throw std::invalid_argument("node/budget exceeds uint32"); }
            nodes.push_back(static_cast<htc::NodeId>(value));
        }
    }
    return nodes;
}

std::vector<htc::ExactSeedSet> queries(const Path& path) {
    if (path.empty()) { return {}; }
    std::istringstream input(read(path));
    std::string line;
    if (!std::getline(input, line)) { throw std::invalid_argument("empty query TSV"); }
    if (!line.empty() && line.back() == '\r') { line.pop_back(); }
    if (line != "label\tseeds_file") {
        throw std::invalid_argument("query TSV header must be label<TAB>seeds_file");
    }
    std::vector<htc::ExactSeedSet> result;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        if (line.empty()) { continue; }
        const auto tab = line.find('\t');
        if (tab == std::string::npos || line.find('\t', tab + 1) != std::string::npos) {
            throw std::invalid_argument("query TSV requires exactly two columns");
        }
        Path file = line.substr(tab + 1);
        if (!file.is_absolute()) { file = path.parent_path() / file; }
        result.push_back({line.substr(0, tab), seeds(read(file))});
    }
    return result;
}

void quote(std::ostream& out, const std::string& value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') { out << '\\' << c; }
        else if (c < 32) { out << "\\u00" << hex[c >> 4] << hex[c & 15]; }
        else { out << c; }
    }
    out << '"';
}

void nodes(std::ostream& out, const std::vector<htc::NodeId>& values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) { out << (i ? "," : "") << values[i]; }
    out << ']';
}

void moments(std::ostream& out, const htc::MCStatistics& stats) {
    out << "{\"samples\":" << stats.samples << ",\"spread_stddev\":";
    if (stats.spread_sample_stddev) { out << *stats.spread_sample_stddev; } else { out << "null"; }
    out << ",\"mean_standard_error\":";
    if (stats.mean_standard_error) { out << *stats.mean_standard_error; } else { out << "null"; }
    out << '}';
}

std::string report(const htc::SAAResult& result, const htc::SAAConfig& config,
                    const htc::HybridHypergraph& graph, const std::string& input,
                    const std::string& status, const std::string& error) {
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\n  \"schema_version\":\"htc-saa-v1\",\n  \"status\":";
    quote(out, status);
    out << ",\n  \"complete\":" << (result.complete ? "true" : "false")
        << ",\n  \"true_expectation_optimum_available\":false,\n  \"objective\":\"common_fixed_MC_world_sample_average\",\n  \"error\":";
    if (error.empty()) { out << "null"; } else { quote(out, error); }
    out << ",\n  \"input_directory\":"; quote(out, input);
    out << ",\n  \"n\":" << graph.num_nodes() << ",\n  \"m\":" << graph.num_edges()
        << ",\n  \"hyperedges\":" << graph.num_hyperedges()
        << ",\n  \"samples\":" << config.samples << ",\n  \"validation_samples\":" << config.validation_samples
        << ",\n  \"training_seed\":" << config.training_seed << ",\n  \"validation_seed\":" << config.validation_seed
        << ",\n  \"training_world_evaluations\":" << result.plan.training_world_evaluations
        << ",\n  \"validation_world_evaluations\":" << result.plan.validation_world_evaluations
        << ",\n  \"training_seconds\":" << result.training_seconds
        << ",\n  \"validation_seconds\":" << result.validation_seconds
        << ",\n  \"budget_seed_sets\":[";
    for (unsigned k = 0; k <= htc::kMaxSAABudget; ++k) { out << (k ? "," : "") << result.plan.seed_sets[k]; }
    out << "],\n  \"sample_optima\":[";
    for (std::size_t i = 0; i < result.optima.size(); ++i) {
        const auto& value = result.optima[i];
        out << (i ? ",\n    " : "\n    ") << "{\"k\":" << value.k << ",\"feasible_seed_sets\":" << value.seed_sets
            << ",\"best_spread_sum\":" << value.best_sum << ",\"sample_optimum\":"
            << static_cast<double>(value.best_sum) / config.samples
            << ",\"sample_minimum\":" << static_cast<double>(value.worst_sum) / config.samples
            << ",\"tied_seed_sets\":" << value.tied_seed_sets << ",\"seeds\":";
        nodes(out, value.seeds);
        out << ",\"validation_mean\":" << value.validation_mean << ",\"validation_statistics\":";
        moments(out, value.validation_statistics); out << '}';
    }
    out << "\n  ],\n  \"evaluations\":[";
    for (std::size_t i = 0; i < result.evaluations.size(); ++i) {
        const auto& value = result.evaluations[i];
        out << (i ? ",\n    " : "\n    ") << "{\"label\":"; quote(out, value.label);
        out << ",\"k\":" << value.seeds.size() << ",\"seeds\":"; nodes(out, value.seeds);
        out << ",\"sample_spread_sum\":" << value.sample_sum << ",\"sample_mean\":" << value.sample_mean
            << ",\"sample_objective_ratio\":";
        if (value.seeds.empty()) { out << "null"; } else { out << value.sample_objective_ratio; }
        out << ",\"validation_mean\":" << value.validation_mean << ",\"validation_statistics\":";
        moments(out, value.validation_statistics);
        out << ",\"validation_difference_from_reference\":" << value.validation_difference_from_reference
            << ",\"validation_difference_statistics\":";
        moments(out, value.validation_difference_statistics); out << '}';
    }
    out << "\n  ]\n}\n";
    return out.str();
}

void write(const Path& path, const std::string& text) {
    if (path.empty()) { return; }
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }
    std::ofstream file(path);
    if (!file || !(file << text)) { throw std::runtime_error("cannot write " + path.string()); }
}
}  // namespace

int main(int argc, char** argv) {
    Path output;
    htc::SAAConfig config;
    htc::SAAResult result;
    htc::HybridHypergraph graph;
    std::string directory;
    bool can_write = false;
    try {
        std::map<std::string, std::string> args;
        bool plan_only = false;
        const std::vector<std::string> allowed = {"--data", "--k-list", "--samples", "--validation-samples",
            "--training-seed", "--validation-seed", "--seed-sets-file", "--output", "--max-seed-sets",
            "--max-world-evaluations", "--max-seconds"};
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--help") {
                std::cout << "htc_saa --data DIR [--k-list 1,2,3] [--samples 10000] [--validation-samples 10000]\n"
                             "  [--seed-sets-file TSV] [--output FILE.json] [--plan-only]\n"
                             "  [--training-seed 11001] [--validation-seed 22001]\n"
                             "  [--max-seed-sets 1000000] [--max-world-evaluations 1000000000] [--max-seconds 600]\n"
                             "Exact seed enumeration of a FIXED-SAMPLE objective, NOT true expected OPT. Nodes <=128; k<=4.\n";
                return 0;
            }
            if (flag == "--plan-only") {
                if (plan_only) { throw std::invalid_argument("duplicate --plan-only"); }
                plan_only = true; continue;
            }
            if (std::find(allowed.begin(), allowed.end(), flag) == allowed.end() || i + 1 >= argc || args.count(flag)) {
                throw std::invalid_argument("unknown, duplicate or missing CLI argument: " + flag);
            }
            args[flag] = argv[++i];
        }
        if (args.count("--output")) {
            output = args.at("--output");
            if (std::filesystem::exists(output) || std::filesystem::exists(output.string() + ".readable.txt")) {
                throw std::runtime_error("refusing to overwrite SAA results");
            }
            can_write = true;
        }
        if (!args.count("--data")) { throw std::invalid_argument("--data is required"); }
        directory = std::filesystem::absolute(args.at("--data")).string();
        graph = htc::load_hybrid_hypergraph_from_dir(directory);
        auto set = [&](const char* name, auto& value) { if (args.count(name)) { value = number(args.at(name)); } };
        set("--samples", config.samples); set("--validation-samples", config.validation_samples);
        set("--training-seed", config.training_seed); set("--validation-seed", config.validation_seed);
        set("--max-seed-sets", config.max_seed_sets); set("--max-world-evaluations", config.max_world_evaluations);
        if (args.count("--max-seconds")) {
            std::size_t end = 0;
            config.max_seconds = std::stod(args.at("--max-seconds"), &end);
            if (end != args.at("--max-seconds").size()) { throw std::invalid_argument("invalid time limit"); }
        }
        const auto budgets = seeds(args.count("--k-list") ? args.at("--k-list") : "1,2,3");
        const auto query_sets = queries(args.count("--seed-sets-file") ? Path(args.at("--seed-sets-file")) : Path{});
        result.plan = htc::plan_saa(graph, budgets, query_sets.size(), config);
        if (!plan_only) {
            const auto started = std::chrono::steady_clock::now();
            result = htc::run_saa(graph, budgets, query_sets, config, [started](const char* phase, htc::Count done, htc::Count total) {
                std::cerr << "[saa] " << phase << " worlds=" << done << '/' << total
                          << ", total_elapsed_s=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << '\n';
            });
        }
        const auto json = report(result, config, graph, directory, plan_only ? "planned" : "complete", "");
        std::cout << json;
        write(output, json);
        if (!output.empty()) {
            std::ostringstream readable;
            readable << "SAA exhaustive seed search; NOT true expected OPT.\n"
                     << "Training worlds: " << config.samples << "; independent validation worlds: " << config.validation_samples << '\n';
            for (const auto& value : result.optima) {
                readable << "k=" << value.k << ", sample optimum=" << static_cast<double>(value.best_sum) / config.samples
                         << ", held-out reference=" << value.validation_mean << ", SE="
                         << value.validation_statistics.mean_standard_error.value_or(0) << '\n';
            }
            for (const auto& value : result.evaluations) {
                readable << value.label << ", k=" << value.seeds.size() << ", sample mean=" << value.sample_mean
                         << ", sample ratio=" << value.sample_objective_ratio << ", held-out=" << value.validation_mean
                         << ", paired difference from reference=" << value.validation_difference_from_reference << '\n';
            }
            write(output.string() + ".readable.txt", readable.str());
        }
        return 0;
    } catch (const std::exception& error) {
        // Never expose a provisional best as an optimum after rejection/timeout.
        result.complete = false;
        result.optima.clear(); result.evaluations.clear();
        std::cerr << "htc_saa failed: " << error.what() << '\n';
        if (can_write) {
            try { write(output, report(result, config, graph, directory, "rejected", error.what())); }
            catch (const std::exception& writing) { std::cerr << writing.what() << '\n'; }
        }
        return 1;
    }
}
