#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#include "htc/cascade.hpp"
#include "htc/io.hpp"
#include "htc/probability_calibration.hpp"
#include "htc/statistics.hpp"

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Options = std::map<std::string, std::string>;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::uint64_t integer(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected unsigned decimal integer: " + text);
    std::size_t end = 0;
    const auto value = std::stoull(text, &end);
    if (end != text.size()) throw std::invalid_argument("invalid integer: " + text);
    return value;
}

double number(const std::string& text) {
    std::size_t end = 0;
    const double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value))
        throw std::invalid_argument("expected finite number: " + text);
    return value;
}

Options arguments(int argc, char** argv) {
    const std::set<std::string> allowed = {"mode", "model", "base-edges-file", "hyperedges-file",
        "thresholds-file", "cases-file", "output", "gammas", "simulations",
        "spread-counts-file", "max-probability-bytes"};
    Options result;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (key.size() < 3 || key.substr(0, 2) != "--" || !allowed.count(key.substr(2)) ||
            i + 1 >= argc || !result.emplace(key.substr(2), argv[i + 1]).second)
            throw std::invalid_argument("unknown, duplicate or incomplete argument: " + key);
    }
    return result;
}

std::string required(const Options& options, const std::string& key) {
    const auto found = options.find(key);
    if (found == options.end() || found->second.empty())
        throw std::invalid_argument("missing --" + key);
    return found->second;
}

std::vector<double> gammas(const std::string& text) {
    std::vector<double> result;
    std::istringstream input(text);
    std::string token;
    if (text.empty() || text.back() == ',') throw std::invalid_argument("empty gamma");
    while (std::getline(input, token, ',')) {
        const double value = number(token);
        (void)htc::calibrated_probability(0.5, value);
        if (std::find(result.begin(), result.end(), value) != result.end())
            throw std::invalid_argument("duplicate gamma");
        result.push_back(value);
    }
    return result;
}

// Require explicit q on every edge; this entry must never silently apply WC.
void validate_base_edges(const fs::path& path) {
    std::ifstream input(path);
    std::string line, marker, n, m, extra;
    if (!input || !std::getline(input, line)) throw std::runtime_error("cannot read base edges");
    std::istringstream header(line);
    if (!(header >> marker >> n >> m) || marker != "#" || (header >> extra))
        throw std::runtime_error("base edges require '# n m' header");
    const auto nodes = integer(n), expected = integer(m);
    if (!nodes || nodes >= htc::kInvalidNodeId || expected >= htc::kInvalidEdgeId)
        throw std::runtime_error("base graph exceeds index range");
    std::uint64_t count = 0;
    while (std::getline(input, line)) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) line.resize(comment);
        std::istringstream row(line);
        std::string u, v, q;
        if (!(row >> u)) continue;
        if (!(row >> v >> q) || (row >> extra) || integer(u) >= nodes || integer(v) >= nodes)
            throw std::runtime_error("base edges must contain valid 'u v q' rows");
        (void)htc::calibrated_probability(number(q), 1);
        ++count;
    }
    if (!input.eof() || count != expected) throw std::runtime_error("base edge count/read mismatch");
}

struct Case {
    std::string id;
    fs::path path;
    std::vector<htc::NodeId> seeds;
    std::uint64_t observed = 0;
    std::uint64_t random_seed = 0;
};

std::vector<Case> read_cases(const fs::path& path, htc::NodeId nodes) {
    std::ifstream input(path);
    std::string line;
    if (!input || !std::getline(input, line)) throw std::runtime_error("cannot read cases");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "case_id\tseeds_file\tobserved_spread\trandom_seed")
        throw std::runtime_error("invalid cases header");
    std::vector<Case> result;
    std::set<std::string> ids;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream row(line);
        std::vector<std::string> fields;
        std::string field;
        while (std::getline(row, field, '\t')) fields.push_back(field);
        if (fields.size() != 4 || fields[0].empty() ||
            fields[0].find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-") != std::string::npos ||
            !ids.insert(fields[0]).second)
            throw std::runtime_error("invalid/duplicate case");
        Case item;
        item.id = fields[0];
        if (fields[1].empty()) throw std::runtime_error("missing seed path");
        item.path = fs::weakly_canonical(path.parent_path() / fields[1]);
        std::ifstream seeds(item.path);
        if (!seeds) throw std::runtime_error("cannot open seeds: " + item.path.string());
        std::ostringstream contents;
        contents << seeds.rdbuf();
        item.seeds = htc::parse_seed_list(contents.str());
        item.observed = integer(fields[2]);
        item.random_seed = integer(fields[3]);
        if (item.observed > nodes || item.observed < item.seeds.size() ||
            std::any_of(item.seeds.begin(), item.seeds.end(), [nodes](auto v) { return v >= nodes; }))
            throw std::runtime_error("invalid seed/observed counts");
        result.push_back(std::move(item));
    }
    if (!input.eof() || result.empty()) throw std::runtime_error("empty/invalid cases file");
    return result;
}

std::string peak_rss() {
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

void statistic(std::ostream& output, const std::optional<long double>& value) {
    if (value) output << *value;
    else output << "NA";
}

void write_count(std::ostream& output, std::uint32_t count) {
    for (unsigned shift = 0; shift < 32; shift += 8) output.put(static_cast<char>((count >> shift) & 255));
}

struct Staging {
    fs::path directory;
    explicit Staging(fs::path path) : directory(std::move(path)) {
        if (!fs::create_directory(directory)) throw std::runtime_error("cannot create staging directory");
    }
    ~Staging() { std::error_code ignored; fs::remove_all(directory, ignored); }
};

int run(int argc, char** argv) {
    const auto started = Clock::now();
    const auto options = arguments(argc, argv);
    const auto mode = required(options, "mode"), model = required(options, "model");
    if ((mode != "bounds" && mode != "pilot") || (model != "htc" && model != "ic"))
        throw std::invalid_argument("mode must be bounds/pilot; model must be htc/ic");
    const fs::path edge_path = fs::weakly_canonical(required(options, "base-edges-file"));
    const fs::path hyper_path = fs::weakly_canonical(required(options, "hyperedges-file"));
    const fs::path threshold_path = fs::weakly_canonical(required(options, "thresholds-file"));
    const fs::path case_path = fs::weakly_canonical(required(options, "cases-file"));
    const fs::path output = fs::weakly_canonical(fs::absolute(required(options, "output")));
    const bool pilot = mode == "pilot";
    std::vector<double> candidates;
    std::uint64_t simulations = 0, cache_limit = 128U * 1024U * 1024U;
    fs::path counts_path;
    if (pilot) {
        candidates = gammas(required(options, "gammas"));
        simulations = integer(required(options, "simulations"));
        if (!simulations) throw std::invalid_argument("simulations must be positive");
        counts_path = fs::weakly_canonical(fs::absolute(required(options, "spread-counts-file")));
        if (options.count("max-probability-bytes")) cache_limit = integer(options.at("max-probability-bytes"));
        if (counts_path.parent_path() != output.parent_path() || counts_path == output)
            throw std::invalid_argument("counts/table need distinct names in the same directory");
    } else {
        for (const auto& key : {"gammas", "simulations", "spread-counts-file", "max-probability-bytes"})
            if (options.count(key)) throw std::invalid_argument("pilot-only option in bounds mode");
    }
    if (!fs::is_directory(output.parent_path()) || fs::exists(output) ||
        (pilot && fs::exists(counts_path)))
        throw std::invalid_argument("output directory must exist; output files must be new");
    validate_base_edges(edge_path);
    const auto graph = htc::load_hybrid_hypergraph_from_files(
        edge_path.string(), hyper_path.string(), threshold_path.string());
    if (model == "ic" && graph.num_hyperedges() != 0)
        throw std::invalid_argument("IC requires empty hyperedge/threshold files; do not prune V");
    const auto cases = read_cases(case_path, graph.num_nodes());
    std::set<fs::path> inputs{edge_path, hyper_path, threshold_path, case_path};
    for (const auto& item : cases) inputs.insert(item.path);
    if (inputs.count(output) || (pilot && inputs.count(counts_path)))
        throw std::invalid_argument("output would overwrite an input");
    std::vector<std::uint32_t> thresholds;
    for (const auto& edge : graph.hyperedges()) thresholds.push_back(edge.threshold);
    const auto m = static_cast<std::size_t>(graph.num_edges());
    if (pilot && m != 0 && (candidates.size() > cache_limit / sizeof(double) / m))
        throw std::invalid_argument("probability cache exceeds --max-probability-bytes; split candidates and replay seeds");
    if (pilot && simulations > std::numeric_limits<std::uint64_t>::max() / candidates.size() / 4 / cases.size())
        throw std::invalid_argument("spread stream size exceeds uint64 range");
    std::vector<std::vector<double>> probabilities;
    struct Profile { double min = 1, max = 0; std::uint64_t zeros = 0, ones = 0; };
    std::vector<Profile> profiles;
    for (double gamma : candidates) {
        probabilities.emplace_back();
        auto& values = probabilities.back();
        values.reserve(m);
        Profile profile;
        for (const auto& edge : graph.edges()) {
            const double p = htc::calibrated_probability(edge.prob, gamma);
            values.push_back(p);
            profile.min = std::min(profile.min, p);
            profile.max = std::max(profile.max, p);
            profile.zeros += p == 0;
            profile.ones += p == 1;
        }
        if (m == 0) profile.min = 0;
        profiles.push_back(profile);
    }
    const double load_seconds = seconds(started);
    Staging staging{output.parent_path() / (".probability_work_" +
        std::to_string(Clock::now().time_since_epoch().count()))};
    std::ofstream table(staging.directory / "table.tsv"), counts;
    table << std::setprecision(std::numeric_limits<long double>::max_digits10);
    if (!table) throw std::runtime_error("cannot open staged table");
    if (pilot) {
        counts.open(staging.directory / "counts.u32le", std::ios::binary);
        if (!counts) throw std::runtime_error("cannot open staged counts");
        table << "model\tcase_id\trandom_seed\tgamma\trequested_simulations\tsimulations\tprediction_mode\tseed_count"
            "\tpredicted_spread\tsample_variance\tsample_stddev\tstandard_error\tobserved_spread\tabsolute_error"
            "\trelative_error\tlive_edge_worlds\tcandidate_cascades\tworld_sampling_seconds\tcascade_seconds"
            "\tcase_seconds\tgraph_load_seconds\tpeak_rss_kb\tspread_record_offset\tgamma_index"
            "\tprobability_min\tprobability_max\tprobability_zeros\tprobability_ones\n";
    } else {
        table << "model\tcase_id\tseed_count\tobserved_spread\tlower\tupper\tunavoidable_absolute_error"
            "\tin_bounds\tcase_seconds\tgraph_load_seconds\tpeak_rss_kb\n";
    }
    std::vector<std::uint8_t> live(m, 0);
    std::vector<double> uniforms(pilot ? m : 0);
    std::uint64_t record_offset = 0;
    std::size_t completed = 0;
    for (const auto& item : cases) {
        const auto case_started = Clock::now();
        if (!pilot) {
            std::fill(live.begin(), live.end(), 0);
            const auto lower = htc::HTCCascadeSimulator::simulate_spread_in_live_edge_world(graph, item.seeds, live, thresholds);
            std::fill(live.begin(), live.end(), 1);
            const auto upper = htc::HTCCascadeSimulator::simulate_spread_in_live_edge_world(graph, item.seeds, live, thresholds);
            const auto error = std::max({static_cast<std::int64_t>(lower) - static_cast<std::int64_t>(item.observed),
                static_cast<std::int64_t>(item.observed) - static_cast<std::int64_t>(upper), std::int64_t{0}});
            table << model << '\t' << item.id << '\t' << item.seeds.size() << '\t' << item.observed << '\t'
                << lower << '\t' << upper << '\t' << error << '\t' << (error == 0) << '\t'
                << seconds(case_started) << '\t' << load_seconds << '\t' << peak_rss() << '\n';
        } else {
            htc::Random random(item.random_seed);
            std::vector<htc::OnlineStatistics> moments(candidates.size());
            const std::uint64_t actual = item.seeds.empty() ? 0 : simulations;
            double sampling_seconds = 0, cascade_seconds = 0;
            for (std::uint64_t world = 0; world < actual; ++world) {
                const auto sampling_started = Clock::now();
                for (auto& u : uniforms) u = random.uniform_real();
                sampling_seconds += seconds(sampling_started);
                const auto cascade_started = Clock::now();
                for (std::size_t g = 0; g < candidates.size(); ++g) {
                    for (std::size_t e = 0; e < m; ++e) live[e] = uniforms[e] < probabilities[g][e];
                    const auto spread = htc::HTCCascadeSimulator::simulate_spread_in_live_edge_world(graph, item.seeds, live, thresholds);
                    moments[g].add(spread);
                    write_count(counts, spread);
                }
                cascade_seconds += seconds(cascade_started);
            }
            const double case_seconds = seconds(case_started);
            for (std::size_t g = 0; g < candidates.size(); ++g) {
                const auto& stats = moments[g];
                const auto summary = stats.summarize();
                const auto prediction = stats.average();
                table << model << '\t' << item.id << '\t' << item.random_seed << '\t' << candidates[g] << '\t'
                    << simulations << '\t' << actual << '\t' << (actual ? "mc" : "exact_empty") << '\t'
                    << item.seeds.size() << '\t' << prediction << '\t';
                statistic(table, summary.spread_sample_variance); table << '\t';
                statistic(table, summary.spread_sample_stddev); table << '\t';
                if (actual == 0) table << 0; else statistic(table, summary.mean_standard_error);
                const auto error = std::abs(prediction - item.observed);
                table << '\t' << item.observed << '\t' << error << '\t';
                if (item.observed) table << error / item.observed; else table << "NA";
                table << '\t' << actual << '\t' << actual * candidates.size() << '\t' << sampling_seconds << '\t'
                    << cascade_seconds << '\t' << case_seconds << '\t' << load_seconds << '\t' << peak_rss() << '\t'
                    << record_offset << '\t' << g << '\t' << profiles[g].min << '\t' << profiles[g].max << '\t'
                    << profiles[g].zeros << '\t' << profiles[g].ones << '\n';
            }
            record_offset += actual * candidates.size();
        }
        ++completed;
        if (pilot || completed == cases.size() || completed % std::max<std::size_t>(1, cases.size() / 10) == 0)
            std::cout << "[probability-calibrate] " << mode << ": model=" << model << ", cases="
                << completed << '/' << cases.size() << ", case_id=" << item.id << ", total_elapsed_s="
                << seconds(started) << std::endl;
    }
    table.close();
    if (!table) throw std::runtime_error("failed to write table");
    if (pilot) {
        counts.close();
        if (!counts) throw std::runtime_error("failed to write counts");
    }
    if (fs::exists(output) || (pilot && fs::exists(counts_path))) throw std::runtime_error("output appeared during run");
    if (pilot) fs::rename(staging.directory / "counts.u32le", counts_path);
    fs::rename(staging.directory / "table.tsv", output);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& error) {
        std::cerr << "htc_probability_calibrate failed: " << error.what() << '\n';
        return 1;
    }
}
