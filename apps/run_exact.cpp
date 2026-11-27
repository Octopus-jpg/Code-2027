#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "htc/exact.hpp"
#include "htc/io.hpp"

namespace {

using Path = std::filesystem::path;

std::string read_file(const Path& path) {
    std::ifstream file(path);
    if (!file) { throw std::runtime_error("cannot read " + path.string()); }
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

htc::Count count(const std::string& text, const char* name) {
    if (text.empty() || !std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isdigit(c); })) {
        throw std::invalid_argument(std::string("invalid nonnegative integer for ") + name);
    }
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size()) { throw std::invalid_argument("invalid integer suffix"); }
    return value;
}

std::vector<htc::NodeId> seeds_from_text(const std::string& text) {
    std::vector<htc::NodeId> seeds;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        line.erase(line.find('#') == std::string::npos ? line.size() : line.find('#'));
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream tokens(line);
        for (std::string token; tokens >> token;) {
            const auto node = count(token, "seed");
            if (node >= htc::kInvalidNodeId) { throw std::invalid_argument("seed ID exceeds uint32 range"); }
            seeds.push_back(static_cast<htc::NodeId>(node));
        }
    }
    return seeds;
}

void string_json(std::ostream& out, const std::string& value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') { out << '\\' << c; }
        else if (c < 0x20U) { out << "\\u00" << hex[c >> 4U] << hex[c & 15U]; }
        else { out << c; }
    }
    out << '"';
}

void nodes_json(std::ostream& out, const std::vector<htc::NodeId>& nodes) {
    out << '[';
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (i != 0U) { out << ','; }
        out << nodes[i];
    }
    out << ']';
}

void optional_json(std::ostream& out, const std::optional<long double>& value) {
    if (value.has_value()) { out << *value; } else { out << "null"; }
}

std::string report_json(const htc::ExactResult& result, const htc::ExactConfig& config,
                         const std::string& operation, const std::string& status,
                         const std::string& error, const std::map<std::string, std::string>& paths) {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<long double>::max_digits10);
    out << "{\n  \"schema_version\":\"htc-exact-v1\",\n  \"task\":\"exact\",\n  \"status\":";
    string_json(out, status);
    out << ",\n  \"complete\":" << (result.complete ? "true" : "false") << ",\n  \"operation\":";
    string_json(out, operation);
    out << ",\n  \"oracle_mode\":"; string_json(out, result.mode);
    out << ",\n  \"error\":";
    if (error.empty()) { out << "null"; } else { string_json(out, error); }
    out << ",\n  \"input_files\":{";
    bool first = true;
    for (const auto& item : paths) {
        if (!first) { out << ','; }
        string_json(out, item.first); out << ':'; string_json(out, item.second); first = false;
    }
    const auto& plan = result.plan;
    out << "},\n  \"n\":" << plan.nodes << ",\n  \"m\":" << plan.edges
        << ",\n  \"hyperedges\":" << plan.hyperedges << ",\n  \"k\":" << plan.k
        << ",\n  \"random_edges\":" << plan.random_edges
        << ",\n  \"worlds_per_seed_set\":" << plan.worlds_per_seed_set
        << ",\n  \"feasible_seed_sets\":" << plan.feasible_seed_sets
        << ",\n  \"query_seed_sets\":" << plan.query_seed_sets
        << ",\n  \"optimization_passes\":" << plan.optimization_passes
        << ",\n  \"planned_closure_calls\":" << plan.planned_closure_calls
        << ",\n  \"closure_calls\":";
    if (result.complete || status == "planned") { out << result.closure_calls; } else { out << "null"; }
    out << ",\n  \"world_probability_sum\":";
    if (result.complete) { out << result.probability_mass; } else { out << "null"; }
    out << ",\n  \"long_double_digits\":" << std::numeric_limits<long double>::digits
        << ",\n  \"absolute_tolerance\":" << config.absolute_tolerance
        << ",\n  \"relative_tolerance\":" << config.relative_tolerance
        << ",\n  \"probability_mass_tolerance\":" << config.probability_mass_tolerance
        << ",\n  \"max_nodes\":" << config.max_nodes
        << ",\n  \"max_random_edges\":" << config.max_random_edges
        << ",\n  \"max_seed_sets\":" << config.max_seed_sets
        << ",\n  \"max_closure_calls\":" << config.max_closure_calls
        << ",\n  \"optimum\":";
    optional_json(out, result.optimum);
    out << ",\n  \"minimum\":"; optional_json(out, result.minimum);
    out << ",\n  \"optimal_seeds\":"; nodes_json(out, result.optimal_seeds);
    out << ",\n  \"optimal_tie_count\":" << result.optimal_tie_count
        << ",\n  \"within_tolerance_optimal_seed_sets\":" << result.within_tolerance_optimal_seed_sets
        << ",\n  \"seconds\":" << result.seconds << ",\n  \"evaluations\":[";
    for (std::size_t i = 0; i < result.evaluations.size(); ++i) {
        if (i != 0U) { out << ','; }
        const auto& value = result.evaluations[i];
        out << "\n    {\"label\":"; string_json(out, value.label);
        out << ",\"seeds\":"; nodes_json(out, value.seeds);
        out << ",\"exact_spread\":" << value.expected_spread
            << ",\"world_probability_sum\":" << value.probability_mass
            << ",\"worlds\":" << value.worlds
            << ",\"closure_calls\":" << value.closure_calls << ",\"ratio_to_optimum\":";
        optional_json(out, value.ratio_to_optimum);
        out << '}';
    }
    out << "\n  ]\n}\n";
    return out.str();
}

void save_report(const std::string& output, const std::string& json, const htc::ExactResult& result) {
    if (output.empty()) { std::cout << json; return; }
    Path path(output), readable(path);
    readable.replace_extension(".readable.txt");
    if (path == readable || std::filesystem::exists(path) || std::filesystem::exists(readable)) {
        throw std::runtime_error("refusing to overwrite exact result: " + output);
    }
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }
    std::ofstream machine(path), human(readable);
    if (!machine || !human) { throw std::runtime_error("cannot create exact result output"); }
    machine << json;
    human << std::setprecision(std::numeric_limits<long double>::max_digits10)
          << "complete=" << (result.complete ? "true" : "false") << '\n'
          << "oracle_mode=" << result.mode << '\n' << "k=" << result.plan.k << '\n'
          << "worlds_per_seed_set=" << result.plan.worlds_per_seed_set << '\n'
          << "feasible_seed_sets=" << result.plan.feasible_seed_sets << '\n'
          << "closure_calls=";
    if (result.complete || result.mode == "preflight_only") { human << result.closure_calls; } else { human << "NA"; }
    human << '\n' << "world_probability_sum=";
    if (result.complete) { human << result.probability_mass; } else { human << "NA"; }
    human << "\noptimum=";
    if (result.optimum) { human << *result.optimum; } else { human << "NA"; }
    human << "\noptimal_seeds=";
    for (std::size_t i = 0; i < result.optimal_seeds.size(); ++i) {
        if (i != 0U) { human << ','; }
        human << result.optimal_seeds[i];
    }
    human << "\noptimal_tie_count=" << result.optimal_tie_count
          << "\nwithin_tolerance_optimal_seed_sets=" << result.within_tolerance_optimal_seed_sets
          << "\nseconds=" << result.seconds << '\n';
    for (const auto& value : result.evaluations) {
        human << "label=" << value.label << "\nexact_spread=" << value.expected_spread << "\nratio_to_optimum=";
        if (value.ratio_to_optimum) { human << *value.ratio_to_optimum; } else { human << "NA"; }
        human << '\n';
    }
    human << "\nJSON report (including input paths, status and limits):\n" << json;
    if (!machine || !human) { throw std::runtime_error("failed to write exact result"); }
    std::cout << "exact_output=" << std::filesystem::absolute(path).string() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    std::string output, operation = "optimize";
    htc::ExactConfig config;
    std::map<std::string, std::string> paths;
    htc::ExactResult context;
    try {
        std::map<std::string, std::string> args;
        bool plan_only = false;
        const std::set<std::string> accepted = {"--data", "--edges-file", "--hyperedges-file", "--hyperedge-thresholds-file",
            "--mode", "--k", "--seeds", "--seeds-file", "--seed-sets-file", "--output", "--max-nodes",
            "--max-random-edges", "--max-seed-sets", "--max-closure-calls", "--absolute-tolerance", "--relative-tolerance"};
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help" || key == "-h") {
                std::cout << "htc_exact --data DIR --k K [--mode optimize|evaluate] [--plan-only]\n"
                    << "  [--seeds 0,1 | --seeds-file FILE | --seed-sets-file TSV]\n"
                    << "  TSV header: label<TAB>seeds_file (relative paths resolve against the TSV).\n"
                    << "  [--edges-file FILE --hyperedges-file FILE --hyperedge-thresholds-file FILE]\n"
                    << "  [--output FILE.json] (without --output, JSON is written to stdout)\n"
                    << "  [--max-nodes 64 --max-random-edges 12 --max-seed-sets 1000000 --max-closure-calls 10000000]\n"
                    << "  [--absolute-tolerance 1e-12 --relative-tolerance 1e-12]\n"
                    << "  Complete enumeration only; budget rejection never falls back to MC.\n";
                return 0;
            }
            if (key == "--plan-only") { plan_only = true; continue; }
            if (!accepted.count(key) || i + 1 >= argc || args.count(key)) {
                throw std::invalid_argument("unknown, repeated or missing-value option: " + key);
            }
            args[key] = argv[++i];
        }
        output = args.count("--output") ? args.at("--output") : "";
        if (!output.empty()) {
            Path readable(output);
            readable.replace_extension(".readable.txt");
            if (std::filesystem::exists(output) || std::filesystem::exists(readable)) {
                throw std::runtime_error("refusing to overwrite exact output");
            }
        }
        if (!args.count("--data") || !args.count("--k")) { throw std::invalid_argument("--data and --k are required"); }
        if (args.count("--mode")) { operation = args.at("--mode"); }
        if (operation != "optimize" && operation != "evaluate") { throw std::invalid_argument("mode must be optimize or evaluate"); }
        const auto budget = count(args.at("--k"), "k");
        if (budget >= htc::kInvalidNodeId) { throw std::invalid_argument("budget exceeds uint32 range"); }
        for (const auto& key : {"--max-nodes", "--max-random-edges", "--max-seed-sets", "--max-closure-calls"}) {
            if (!args.count(key)) { continue; }
            const auto value = count(args.at(key), key);
            if (std::string(key) == "--max-nodes") {
                if (value >= htc::kInvalidNodeId) { throw std::invalid_argument("max-nodes exceeds uint32 range"); }
                config.max_nodes = static_cast<htc::NodeId>(value);
            } else if (std::string(key) == "--max-random-edges") {
                if (value >= std::numeric_limits<htc::Count>::digits) { throw std::invalid_argument("max-random-edges must be <= 63"); }
                config.max_random_edges = static_cast<unsigned>(value);
            } else if (std::string(key) == "--max-seed-sets") { config.max_seed_sets = value; }
            else { config.max_closure_calls = value; }
        }
        for (const auto& key : {"--absolute-tolerance", "--relative-tolerance"}) {
            if (args.count(key)) {
                std::size_t used = 0;
                const long double value = std::stold(args.at(key), &used);
                if (used != args.at(key).size()) { throw std::invalid_argument("invalid tolerance suffix"); }
                if (std::string(key) == "--absolute-tolerance") { config.absolute_tolerance = value; }
                else { config.relative_tolerance = value; }
            }
        }
        const Path data(args.at("--data"));
        for (const auto& item : std::vector<std::pair<std::string, std::string>>{
                 {"--edges-file", "edges.txt"}, {"--hyperedges-file", "hyperedges.txt"},
                 {"--hyperedge-thresholds-file", "hyperedge_thresholds.txt"}}) {
            const Path path = args.count(item.first) ? Path(args.at(item.first)) : data / item.second;
            paths[item.first.substr(2)] = std::filesystem::absolute(path).lexically_normal().string();
        }
        auto graph = htc::load_hybrid_hypergraph_from_files(paths.at("edges-file"), paths.at("hyperedges-file"),
                                                           paths.at("hyperedge-thresholds-file"));
        context.plan.nodes = graph.num_nodes();
        context.plan.edges = graph.num_edges();
        context.plan.hyperedges = graph.num_hyperedges();
        context.plan.k = static_cast<htc::Budget>(budget);
        context.plan.random_edges = static_cast<unsigned>(std::count_if(graph.edges().begin(), graph.edges().end(),
            [](const htc::DirectedEdge& edge) { return edge.prob > 0.0 && edge.prob < 1.0; }));
        std::vector<htc::ExactSeedSet> queries;
        const unsigned seed_modes = args.count("--seeds") + args.count("--seeds-file") + args.count("--seed-sets-file");
        if (seed_modes > 1U) { throw std::invalid_argument("choose only one seed input mode"); }
        if (args.count("--seeds")) { queries.push_back({"provided", seeds_from_text(args.at("--seeds"))}); }
        if (args.count("--seeds-file")) {
            paths["seeds-file"] = std::filesystem::absolute(args.at("--seeds-file")).string();
            queries.push_back({"provided", seeds_from_text(read_file(paths.at("seeds-file")))});
        }
        if (args.count("--seed-sets-file")) {
            const Path path = std::filesystem::absolute(args.at("--seed-sets-file"));
            paths["seed-sets-file"] = path.string();
            std::istringstream lines(read_file(path));
            std::string line;
            if (!std::getline(lines, line)) { throw std::invalid_argument("empty seed-sets TSV"); }
            if (!line.empty() && line.back() == '\r') { line.pop_back(); }
            if (line != "label\tseeds_file") { throw std::invalid_argument("seed-sets TSV header must be label<TAB>seeds_file"); }
            while (std::getline(lines, line)) {
                if (!line.empty() && line.back() == '\r') { line.pop_back(); }
                if (line.empty()) { continue; }
                const auto tab = line.find('\t');
                if (tab == std::string::npos || line.find('\t', tab + 1U) != std::string::npos) {
                    throw std::invalid_argument("seed-sets TSV requires two columns");
                }
                const auto label = line.substr(0, tab);
                const Path seeds_path = path.parent_path() / Path(line.substr(tab + 1U));
                queries.push_back({label, seeds_from_text(read_file(seeds_path))});
                paths["query:" + label] = seeds_path.lexically_normal().string();
            }
        }
        std::set<std::string> labels;
        for (const auto& query : queries) {
            const std::set<htc::NodeId> unique(query.seeds.begin(), query.seeds.end());
            if (query.label.empty() || !labels.insert(query.label).second || unique.size() != query.seeds.size() ||
                query.seeds.size() != budget || (!unique.empty() && *unique.rbegin() >= graph.num_nodes())) {
                throw std::invalid_argument("invalid query label, duplicate/out-of-range seed, or seed count differs from k");
            }
        }
        htc::HTCExactOracle oracle(graph, config);
        const auto plan = oracle.plan(static_cast<htc::Budget>(budget), queries.size(), operation == "optimize");
        context.plan = plan;
        htc::ExactResult result;
        if (plan_only) {
            result.plan = plan;
            result.mode = "preflight_only";
        } else {
            result = oracle.run(static_cast<htc::Budget>(budget), queries, operation == "optimize",
                [](unsigned pass, htc::Count done, htc::Count total) {
                    if (done == 1U || done == total || done % std::max<htc::Count>(1U, total / 10U) == 0U) {
                        std::cerr << "[htc-exact] pass=" << pass << "/2, seed_sets=" << done << '/' << total << '\n';
                    }
                });
        }
        save_report(output, report_json(result, config, operation, plan_only ? "planned" : "complete", "", paths), result);
        return 0;
    } catch (const std::exception& error) {
        try { save_report(output, report_json(context, config, operation, "rejected", error.what(), paths), context); }
        catch (const std::exception&) { /* Preserve any existing result. */ }
        std::cerr << "htc_exact failed: " << error.what() << '\n';
        return 1;
    }
}
