#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#include "htc/cascade.hpp"
#include "htc/io.hpp"
#include "htc/random.hpp"
#include "htc/statistics.hpp"
#include "htc/types.hpp"

namespace {

using Args = std::unordered_map<std::string, std::string>;

struct ThresholdConfig {
    double representative_alpha = 0.0;
    std::vector<std::uint32_t> thresholds;
    std::uint64_t signature = 0U;
    long double spread_sum = 0.0L;
    long double spread_square_sum = 0.0L;
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            args[key] = "1";
            continue;
        }
        if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
            throw std::invalid_argument("arguments must be --key value pairs: " + key);
        }
        if (args.count(key) != 0U) {
            throw std::invalid_argument("duplicate argument: " + key);
        }
        args[key] = argv[++i];
    }
    return args;
}

std::string require_arg(const Args& args, const std::string& key) {
    const auto it = args.find(key);
    if (it == args.end() || it->second.empty()) {
        throw std::invalid_argument("missing required argument: " + key);
    }
    return it->second;
}

std::uint64_t parse_u64(const std::string& text, const char* label) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    std::uint64_t value = 0U;
    std::istringstream input(text);
    if (!(input >> value) || !(input >> std::ws).eof()) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return value;
}

double parse_double(const std::string& text, const char* label) {
    double value = 0.0;
    std::istringstream input(text);
    if (!(input >> value) || !(input >> std::ws).eof() || !std::isfinite(value)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return value;
}

std::vector<double> parse_alphas(const std::string& text) {
    if (text.empty() || text.back() == ',') {
        throw std::invalid_argument("--alphas contains an empty value");
    }
    std::vector<double> alphas;
    std::istringstream input(text);
    std::string token;
    while (std::getline(input, token, ',')) {
        if (token.empty()) {
            throw std::invalid_argument("--alphas contains an empty value");
        }
        const double alpha = parse_double(token, "alpha");
        if (alpha <= 0.0) {
            throw std::invalid_argument("every alpha must be positive");
        }
        alphas.push_back(alpha);
    }
    if (alphas.empty()) {
        throw std::invalid_argument("--alphas must contain at least one value");
    }
    return alphas;
}

std::vector<std::string> read_numeric_lines(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("cannot open file: " + path.string());
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) {
            line.erase(comment);
        }
        std::istringstream tokens(line);
        std::string token;
        if (tokens >> token) {
            std::string extra;
            if (tokens >> extra) {
                throw std::runtime_error("expected one value per line in " + path.string());
            }
            lines.push_back(std::move(token));
        }
    }
    return lines;
}

std::vector<double> read_rhos(const std::filesystem::path& path,
                              htc::HyperedgeId expected_count) {
    const auto lines = read_numeric_lines(path);
    if (lines.size() != static_cast<std::size_t>(expected_count)) {
        throw std::runtime_error(
            "base-rho count does not match graph hyperedge count: expected=" +
            std::to_string(expected_count) + ", actual=" + std::to_string(lines.size()));
    }
    std::vector<double> rhos;
    rhos.reserve(lines.size());
    for (const std::string& line : lines) {
        const double rho = parse_double(line, "rho");
        if (rho < 0.0 || rho > 1.0) {
            throw std::runtime_error("rho must lie in [0,1]: " + line);
        }
        rhos.push_back(rho);
    }
    return rhos;
}

std::vector<htc::NodeId> read_seeds(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("cannot open seed file: " + path.string());
    }
    std::ostringstream contents;
    contents << input.rdbuf();
    return htc::parse_seed_list(contents.str());
}

std::vector<std::uint32_t> thresholds_for_alpha(const htc::HybridHypergraph& graph,
                                                const std::vector<double>& rhos,
                                                double alpha) {
    std::vector<std::uint32_t> thresholds;
    thresholds.reserve(rhos.size());
    for (htc::HyperedgeId hid = 0U; hid < graph.num_hyperedges(); ++hid) {
        const auto size = graph.hyperedge(hid).nodes.size();
        const long double raw = static_cast<long double>(alpha) *
                                static_cast<long double>(rhos[hid]) *
                                static_cast<long double>(size - 1U);
        const long double rounded = std::ceil(raw);
        const auto upper = static_cast<std::uint32_t>(size - 1U);
        std::uint32_t threshold = 2U;
        if (rounded > 2.0L) {
            threshold = rounded >= static_cast<long double>(upper)
                            ? upper
                            : static_cast<std::uint32_t>(rounded);
        }
        thresholds.push_back(threshold);
    }
    return thresholds;
}

std::uint64_t threshold_signature(const std::vector<std::uint32_t>& thresholds) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::uint32_t threshold : thresholds) {
        for (unsigned shift = 0U; shift < 32U; shift += 8U) {
            hash ^= static_cast<std::uint8_t>(threshold >> shift);
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

std::size_t find_or_add_config(std::vector<ThresholdConfig>* configs,
                               std::vector<std::uint32_t> thresholds,
                               double alpha) {
    const std::uint64_t signature = threshold_signature(thresholds);
    for (std::size_t index = 0; index < configs->size(); ++index) {
        if ((*configs)[index].signature == signature &&
            (*configs)[index].thresholds == thresholds) {
            return index;
        }
    }
    configs->push_back(
        ThresholdConfig{alpha, std::move(thresholds), signature, 0.0L, 0.0L});
    return configs->size() - 1U;
}

void print_usage() {
    std::cout
        << "Usage:\n"
        << "  htc_alpha_calibrate --edges-file <path> --hyperedges-file <path> \\\n"
        << "    --thresholds-file <path> --base-rhos-file <path> --seeds-file <path> \\\n"
        << "    --observed-spread <int> --alphas <csv> --simulations <int> \\\n"
        << "    --seed <int> --output <path>\n"
        << "Batch mode: replace --seeds-file, --observed-spread and --seed with\n"
        << "    --cases-file <tsv>; header: case_id, seeds_file, observed_spread, random_seed\n"
        << "    (tab-separated; relative seed paths are relative to that TSV).\n";
}

struct CalibrationCase {
    std::string id;
    std::filesystem::path seeds_file;
    htc::Count observed = 0U;
    std::uint64_t seed = 0U;
};

std::string peak_rss_kb() {
#if defined(__unix__) || defined(__APPLE__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
        return std::to_string(usage.ru_maxrss / 1024);
#else
        return std::to_string(usage.ru_maxrss);
#endif
    }
#endif
    return "NA";
}

double seconds_since(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
}

std::vector<std::string> tsv_fields(std::string line) {
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    std::vector<std::string> values;
    std::size_t begin = 0U;
    for (;;) {
        const auto end = line.find('\t', begin);
        values.push_back(line.substr(begin, end == std::string::npos ? end : end-begin));
        if (end == std::string::npos) {
            return values;
        }
        begin = end+1U;
    }
}

std::vector<htc::NodeId> checked_seeds(const CalibrationCase& item,
                                       htc::NodeId nodes) {
    auto seeds = read_seeds(item.seeds_file);
    for (htc::NodeId seed : seeds) {
        if (seed >= nodes) {
            throw std::invalid_argument("seed out of range for case: " + item.id);
        }
    }
    if (item.observed < seeds.size() || item.observed > nodes) {
        throw std::invalid_argument("observed spread outside seed-count/node bounds: " + item.id);
    }
    return seeds;
}

std::vector<CalibrationCase> read_cases(const std::filesystem::path& path,
                                        htc::NodeId nodes) {
    std::ifstream input(path);
    std::string line;
    if (!input || !std::getline(input, line) || tsv_fields(line) != std::vector<std::string>{
            "case_id", "seeds_file", "observed_spread", "random_seed"}) {
        throw std::invalid_argument("invalid cases-file header: " + path.string());
    }
    std::vector<CalibrationCase> cases;
    std::set<std::string> ids;
    while (std::getline(input, line)) {
        const auto values = tsv_fields(line);
        if (values.size() != 4U || values[0].empty() || values[1].empty() ||
            values[0].find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-") !=
                std::string::npos || !ids.insert(values[0]).second) {
            throw std::invalid_argument("invalid or duplicate case row");
        }
        auto seeds = std::filesystem::path(values[1]);
        if (seeds.is_relative()) {
            seeds = path.parent_path()/seeds;
        }
        CalibrationCase item{values[0], seeds,
            parse_u64(values[2], "observed spread"), parse_u64(values[3], "random seed")};
        checked_seeds(item, nodes);
        cases.push_back(std::move(item));
    }
    if (cases.empty() || input.bad()) {
        throw std::invalid_argument("cases file is empty or unreadable");
    }
    return cases;
}

class StagedTable {
public:
    explicit StagedTable(const std::filesystem::path& target) : target_(target) {
        std::filesystem::create_directories(target_.parent_path());
        directory_ = target_.parent_path()/(
            ".alpha_work_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        if (!std::filesystem::create_directory(directory_)) {
            throw std::runtime_error("cannot create unique output staging directory");
        }
        output.open(directory_/"result.tsv");
        if (!output) {
            std::filesystem::remove_all(directory_);
            throw std::runtime_error("cannot open staged batch output");
        }
    }
    ~StagedTable() {
        output.close();
        std::error_code ignored;
        std::filesystem::remove_all(directory_, ignored);
    }
    void publish() {
        output.flush();
        if (!output) {
            throw std::runtime_error("failed writing batch result");
        }
        output.close();
        if (output.fail()) {
            throw std::runtime_error("failed closing batch result");
        }
        std::filesystem::rename(directory_/"result.tsv", target_);
    }
    std::ofstream output;
private:
    std::filesystem::path target_;
    std::filesystem::path directory_;
};

int run_batch(const Args& args) {
    for (const auto& entry : args) {
        if (entry.first != "--edges-file" && entry.first != "--hyperedges-file" &&
            entry.first != "--thresholds-file" && entry.first != "--base-rhos-file" &&
            entry.first != "--cases-file" && entry.first != "--alphas" &&
            entry.first != "--simulations" && entry.first != "--output") {
            throw std::invalid_argument("unknown or single-case-only batch argument: " + entry.first);
        }
    }
    const auto started = std::chrono::steady_clock::now();
    const auto simulations = parse_u64(require_arg(args, "--simulations"), "simulation count");
    const auto alphas = parse_alphas(require_arg(args, "--alphas"));
    if (simulations == 0U) {
        throw std::invalid_argument("--simulations must be positive");
    }
    const std::filesystem::path cases_path(require_arg(args, "--cases-file"));
    const auto graph = htc::load_hybrid_hypergraph_from_files(
        require_arg(args, "--edges-file"), require_arg(args, "--hyperedges-file"),
        require_arg(args, "--thresholds-file"));
    for (const auto& group : graph.hyperedges()) {
        if (group.nodes.size() < 3U) {
            throw std::invalid_argument("batch alpha calibration requires hyperedge size >=3");
        }
    }
    const auto rhos = read_rhos(require_arg(args, "--base-rhos-file"), graph.num_hyperedges());
    const auto cases = read_cases(cases_path, graph.num_nodes());
    const auto output_path = std::filesystem::absolute(require_arg(args, "--output"));
    const auto canonical_output = std::filesystem::weakly_canonical(output_path);
    for (const char* key : {"--edges-file", "--hyperedges-file", "--thresholds-file",
                            "--base-rhos-file", "--cases-file"}) {
        if (canonical_output == std::filesystem::weakly_canonical(require_arg(args, key))) {
            throw std::invalid_argument("batch output cannot overwrite an input");
        }
    }
    for (const auto& item : cases) {
        if (canonical_output == std::filesystem::weakly_canonical(item.seeds_file)) {
            throw std::invalid_argument("batch output cannot overwrite seeds");
        }
    }
    std::vector<ThresholdConfig> configs;
    std::vector<std::size_t> indices;
    for (double alpha : alphas) {
        const auto index = find_or_add_config(&configs, thresholds_for_alpha(graph, rhos, alpha), alpha);
        configs[index].representative_alpha = std::max(configs[index].representative_alpha, alpha);
        indices.push_back(index);
    }
    if (configs.size() > std::numeric_limits<htc::Count>::max()/simulations) {
        throw std::overflow_error("candidate cascade budget overflow");
    }
    const double load_seconds = seconds_since(started);
    std::cout << "[alpha-batch] loaded: nodes=" << graph.num_nodes() << ", edges=" << graph.num_edges()
              << ", hyperedges=" << graph.num_hyperedges() << ", cases=" << cases.size()
              << ", unique_configs=" << configs.size() << ", load_s=" << load_seconds
              << ", total_elapsed_s=" << seconds_since(started) << std::endl;
    StagedTable table(output_path);
    auto& out = table.output;
    out << std::setprecision(17)
        << "case_id\trandom_seed\talpha\tconfig_id\trepresentative_alpha\tthreshold_signature"
        << "\trequested_simulations\tsimulations\tprediction_mode\tseed_count\tpredicted_spread"
        << "\tsample_variance\tsample_stddev\tstandard_error\tobserved_spread\tabsolute_error"
        << "\trelative_error\tunique_threshold_configs\tlive_edge_worlds\tcandidate_cascades"
        << "\tworld_sampling_seconds\tcascade_seconds\tcase_seconds\tgraph_load_seconds\tpeak_rss_kb\n";
    std::vector<std::uint8_t> live_edges(graph.num_edges(), 0U);
    for (std::size_t cid = 0U; cid < cases.size(); ++cid) {
        const auto& item = cases[cid];
        const auto seeds = checked_seeds(item, graph.num_nodes());
        const auto case_started = std::chrono::steady_clock::now();
        std::vector<htc::OnlineStatistics> moments(configs.size());
        htc::Random random(item.seed);
        double sampling_seconds = 0.0;
        double cascade_seconds = 0.0;
        const htc::Count actual = seeds.empty() ? 0U : simulations;
        std::cout << "[alpha-batch] case started: case=" << item.id << ", index=" << cid+1U
                  << "/" << cases.size() << ", seeds=" << seeds.size()
                  << ", worlds=" << actual << ", total_elapsed_s=" << seconds_since(started) << std::endl;
        unsigned next_percent = 10U;
        for (htc::Count world = 0U; world < actual; ++world) {
            const auto sampling_started = std::chrono::steady_clock::now();
            for (htc::EdgeId eid = 0U; eid < graph.num_edges(); ++eid) {
                live_edges[eid] = random.bernoulli(graph.edge(eid).prob) ? 1U : 0U;
            }
            sampling_seconds += seconds_since(sampling_started);
            const auto cascade_started = std::chrono::steady_clock::now();
            for (std::size_t index = 0U; index < configs.size(); ++index) {
                moments[index].add(htc::HTCCascadeSimulator::simulate_spread_in_live_edge_world(
                    graph, seeds, live_edges, configs[index].thresholds, "batch alpha calibration"));
            }
            cascade_seconds += seconds_since(cascade_started);
            const double percent = 100.0*static_cast<double>(world+1U)/static_cast<double>(actual);
            if (percent >= next_percent) {
                std::cout << "[alpha-batch] progress: case=" << item.id << ", worlds=" << world+1U
                          << "/" << actual << ", elapsed_s=" << seconds_since(case_started)
                          << ", total_elapsed_s=" << seconds_since(started) << std::endl;
                while (next_percent <= 100U && percent >= next_percent) {
                    next_percent += 10U;
                }
            }
        }
        const double case_seconds = seconds_since(case_started);
        const auto case_peak_rss = peak_rss_kb();
        for (std::size_t a = 0U; a < alphas.size(); ++a) {
            const auto index = indices[a];
            const auto& config = configs[index];
            const auto stats = moments[index].summarize();
            const auto mean = moments[index].average();
            const auto error = std::abs(mean-static_cast<long double>(item.observed));
            out << item.id << '\t' << item.seed << '\t' << alphas[a] << '\t' << index << '\t'
                << config.representative_alpha << '\t' << std::hex << config.signature << std::dec << '\t'
                << simulations << '\t' << actual << '\t' << (seeds.empty() ? "exact_empty" : "mc")
                << '\t' << seeds.size() << '\t' << mean << '\t';
            if (stats.available()) {
                out << stats.spread_sample_variance.value() << '\t' << stats.spread_sample_stddev.value()
                    << '\t' << stats.mean_standard_error.value();
            } else {
                out << "NA\tNA\t" << (seeds.empty() ? "0" : "NA");
            }
            out << '\t' << item.observed << '\t' << error << '\t';
            if (item.observed != 0U) {
                out << error/static_cast<long double>(item.observed);
            } else {
                out << "NA";
            }
            out << '\t' << configs.size() << '\t' << actual << '\t' << actual*configs.size()
                << '\t' << sampling_seconds << '\t' << cascade_seconds << '\t' << case_seconds
                << '\t' << load_seconds << '\t' << case_peak_rss << '\n';
        }
        std::cout << "[alpha-batch] case done: case=" << item.id << ", elapsed_s=" << case_seconds
                  << ", peak_rss_kb=" << peak_rss_kb()
                  << ", total_elapsed_s=" << seconds_since(started) << std::endl;
    }
    table.publish();
    std::cout << "[alpha-batch] complete: cases=" << cases.size()
              << ", peak_rss_kb=" << peak_rss_kb()
              << ", total_elapsed_s=" << seconds_since(started) << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        if (args.count("--help") != 0U || args.count("-h") != 0U) {
            print_usage();
            return 0;
        }
        if (args.count("--cases-file") != 0U) {
            return run_batch(args);
        }

        const std::string edges_file = require_arg(args, "--edges-file");
        const std::string hyperedges_file = require_arg(args, "--hyperedges-file");
        const std::string thresholds_file = require_arg(args, "--thresholds-file");
        const std::string base_rhos_file = require_arg(args, "--base-rhos-file");
        const std::string seeds_file = require_arg(args, "--seeds-file");
        const std::string output_file = require_arg(args, "--output");
        const htc::Count observed_spread =
            parse_u64(require_arg(args, "--observed-spread"), "observed spread");
        const htc::Count simulations =
            parse_u64(require_arg(args, "--simulations"), "simulation count");
        const std::uint64_t random_seed =
            parse_u64(require_arg(args, "--seed"), "random seed");
        const std::vector<double> alphas = parse_alphas(require_arg(args, "--alphas"));
        if (simulations == 0U) {
            throw std::invalid_argument("--simulations must be positive");
        }

        const auto load_started = std::chrono::steady_clock::now();
        const htc::HybridHypergraph graph = htc::load_hybrid_hypergraph_from_files(
            edges_file, hyperedges_file, thresholds_file);
        const std::vector<double> rhos = read_rhos(base_rhos_file, graph.num_hyperedges());
        const std::vector<htc::NodeId> seeds = read_seeds(seeds_file);
        if (seeds.empty()) {
            throw std::invalid_argument("seed set cannot be empty");
        }
        if (observed_spread < seeds.size() || observed_spread > graph.num_nodes()) {
            throw std::invalid_argument(
                "observed spread must be between seed count and graph node count");
        }

        std::vector<ThresholdConfig> configs;
        std::vector<std::size_t> alpha_config_indices;
        alpha_config_indices.reserve(alphas.size());
        for (double alpha : alphas) {
            alpha_config_indices.push_back(find_or_add_config(
                &configs, thresholds_for_alpha(graph, rhos, alpha), alpha));
        }

        const double load_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - load_started).count();
        std::cout << "[alpha-calibrate] loaded: nodes=" << graph.num_nodes()
                  << ", edges=" << graph.num_edges()
                  << ", hyperedges=" << graph.num_hyperedges()
                  << ", seeds=" << seeds.size()
                  << ", observed_spread=" << observed_spread
                  << ", alpha_values=" << alphas.size()
                  << ", unique_threshold_configs=" << configs.size()
                  << ", load_s=" << load_seconds << std::endl;

        htc::Random random(random_seed);
        std::vector<std::uint8_t> live_edges(graph.num_edges(), 0U);
        const auto simulation_started = std::chrono::steady_clock::now();
        htc::Count next_percent = 10U;
        for (htc::Count simulation = 0U; simulation < simulations; ++simulation) {
            for (htc::EdgeId eid = 0U; eid < graph.num_edges(); ++eid) {
                live_edges[eid] = random.bernoulli(graph.edge(eid).prob) ? 1U : 0U;
            }
            for (ThresholdConfig& config : configs) {
                const htc::NodeId spread =
                    htc::HTCCascadeSimulator::simulate_spread_in_live_edge_world(
                        graph,
                        seeds,
                        live_edges,
                        config.thresholds,
                        "alpha calibration");
                config.spread_sum += static_cast<long double>(spread);
                config.spread_square_sum +=
                    static_cast<long double>(spread) * static_cast<long double>(spread);
            }

            const htc::Count completed = simulation + 1U;
            while (next_percent <= 100U &&
                   completed * 100U >= simulations * next_percent) {
                const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - simulation_started).count();
                const double rate = elapsed > 0.0 ? static_cast<double>(completed) / elapsed : 0.0;
                const double eta = rate > 0.0
                                       ? static_cast<double>(simulations - completed) / rate
                                       : 0.0;
                std::cout << "[alpha-calibrate] progress=" << next_percent
                          << "%, worlds=" << completed << "/" << simulations
                          << ", candidate_cascades=" << completed * configs.size()
                          << ", elapsed_s=" << elapsed
                          << ", eta_s=" << eta << std::endl;
                next_percent += 10U;
            }
        }
        const double simulation_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - simulation_started).count();

        const std::filesystem::path output_path(output_file);
        if (!output_path.parent_path().empty()) {
            std::filesystem::create_directories(output_path.parent_path());
        }
        std::ofstream output(output_path);
        if (!output.is_open()) {
            throw std::runtime_error("cannot open output file: " + output_path.string());
        }
        output << std::setprecision(17);
        output << "alpha\tconfig_id\trepresentative_alpha\tis_representative"
               << "\tthreshold_signature\tsimulations\tpredicted_spread"
               << "\tsample_stddev\tstandard_error\tobserved_spread"
               << "\tabsolute_error\trelative_error\ttheta2_count"
               << "\ttheta2_fraction\tmin_threshold\tmax_threshold\n";
        for (std::size_t alpha_index = 0U; alpha_index < alphas.size(); ++alpha_index) {
            const std::size_t config_index = alpha_config_indices[alpha_index];
            const ThresholdConfig& config = configs[config_index];
            const long double sample_count = static_cast<long double>(simulations);
            const long double mean = config.spread_sum / sample_count;
            long double variance = 0.0L;
            if (simulations > 1U) {
                const long double numerator = config.spread_square_sum -
                                              config.spread_sum * config.spread_sum /
                                                  sample_count;
                variance = std::max(0.0L, numerator / (sample_count - 1.0L));
            }
            const long double stddev = std::sqrt(variance);
            const long double standard_error = stddev / std::sqrt(sample_count);
            const long double absolute_error =
                std::abs(mean - static_cast<long double>(observed_spread));
            const long double relative_error =
                absolute_error / static_cast<long double>(observed_spread);
            const auto theta2_count = static_cast<std::uint64_t>(std::count(
                config.thresholds.begin(), config.thresholds.end(), 2U));
            const auto minmax = std::minmax_element(
                config.thresholds.begin(), config.thresholds.end());
            const std::uint32_t min_threshold =
                config.thresholds.empty() ? 0U : *minmax.first;
            const std::uint32_t max_threshold =
                config.thresholds.empty() ? 0U : *minmax.second;
            output << alphas[alpha_index] << '\t'
                   << config_index << '\t'
                   << config.representative_alpha << '\t'
                   << (alphas[alpha_index] == config.representative_alpha ? 1 : 0) << '\t'
                   << std::hex << config.signature << std::dec << '\t'
                   << simulations << '\t'
                   << static_cast<double>(mean) << '\t'
                   << static_cast<double>(stddev) << '\t'
                   << static_cast<double>(standard_error) << '\t'
                   << observed_spread << '\t'
                   << static_cast<double>(absolute_error) << '\t'
                   << static_cast<double>(relative_error) << '\t'
                   << theta2_count << '\t'
                   << (config.thresholds.empty()
                           ? 0.0
                           : static_cast<double>(theta2_count) /
                                 static_cast<double>(config.thresholds.size()))
                   << '\t' << min_threshold << '\t' << max_threshold << '\n';
        }

        std::cout << "[alpha-calibrate] completed: worlds=" << simulations
                  << ", unique_threshold_configs=" << configs.size()
                  << ", candidate_cascades=" << simulations * configs.size()
                  << ", simulation_s=" << simulation_seconds
                  << ", output=" << output_path.string() << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "htc_alpha_calibrate failed: " << error.what() << '\n';
        return 1;
    }
}
