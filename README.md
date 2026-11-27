# Influence Estimation and Maximization under HTC

Anonymous artifact for **Influence Estimation and Maximization under Hypergraph Threshold Cascades: A Reverse Sampling Approach**.

This repository implements influence estimation (IE) and influence maximization (IM) under the Hypergraph Threshold Cascade (HTC) model. It provides RTW-based algorithms, comparison baselines, a BlogCatalog example, and [preprocessing tools](preprocessing/PREPROCESSING.md) for the seven main datasets. The preprocessing tools generate Base/High/XHigh hyperedge variants and uniform, exponential, and mixed-three thresholds.

## Build

Use CMake 3.16 or newer and a C++17 compiler. From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build -j4
```

The main executables are `build/htc_ie` and `build/htc_im`. For small instances, `build/htc_exact` enumerates live-edge outcomes for exact expected influence, and `build/htc_saa` searches for an optimum over a fixed sample of live-edge worlds. Use `--help` for command options.

## Influence Estimation

```bash
./build/htc_ie \
  --data data/BlogCatalog \
  --hyperedge-thresholds-file data/BlogCatalog/hyperedge_thresholds_uniform.txt \
  --method rtw-est \
  --seeds-file data/BlogCatalog/IE_seeds/topk_outplushyper_k50.txt \
  --epsilon 0.2 \
  --delta 0.01 \
  --seed 1 \
  --output result/ie.jsonl
```

IE methods: `rtw-est`, `rtw-fixed`, `mc-htc`, `mc-htc-adaptive`, and `ur-ie`. Use `--fixed-samples` with `rtw-fixed`; the forward MC methods use `--epsilon` and `--delta`. You can also pass node IDs directly, for example `--seeds 1,5,10`.

## Influence Maximization

```bash
./build/htc_im \
  --data data/BlogCatalog \
  --hyperedge-thresholds-file data/BlogCatalog/hyperedge_thresholds_uniform.txt \
  --method rtw-greedy-p \
  --k 10 \
  --epsilon 0.2 \
  --delta 0.01 \
  --lambda auto \
  --theta0 1000 \
  --mc-simulations 1000 \
  --seed 1 \
  --output result/im.jsonl
```

This example uses small budgets for a quick run. `--theta0` sets the RTW-Greedy-P training sample budget, and `--mc-simulations` sets the independent forward MC budget for evaluating the returned seed set.

Supported IM methods:

```text
rtw-greedy, rtw-greedy-p, mc-greedy,
ur-im, ur-im-hist,
edge-only, edge-only-hist,
htc-ce, htc-ce-hist,
hci1-tm, hci2-tm, hn-moea-htc
```

## Input Files

Node IDs are zero-based. The default input files are resolved from `--data`:

| File | Format |
|---|---|
| `edges.txt` | Header `# <num_nodes> <num_edges>`, then one directed edge `u v` or `u v p` per line. The two-column format uses weighted-cascade probabilities, `p(u,v) = 1 / indegree(v)`. |
| `hyperedges.txt` | Header `# <num_hyperedges>`, then one list of member IDs per line. |
| `hyperedge_thresholds.txt` | Header `# <num_hyperedges>`, then one integer threshold per line in the same order as the hyperedge file. |

Use `--edges-file`, `--hyperedges-file`, and `--hyperedge-thresholds-file` to select different files. See the [preprocessing guide](preprocessing/PREPROCESSING.md) for commands to construct these inputs.

## Output

The IE and IM executables write JSON Lines to `--output` and a companion `.readable.txt` file. IE reports the influence estimate, sample count, and runtime. IM reports the selected seeds, their estimated influence, selection time, peak resident memory, and method-specific diagnostics.
