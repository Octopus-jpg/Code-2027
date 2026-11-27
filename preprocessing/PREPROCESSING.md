# Dataset Preprocessing

Run these commands from the repository root with Python 3.8 or newer. Use
Linux or WSL with GNU `sort` for Pokec. Place the uncompressed source files
under `data/` as shown below. The commands may overwrite generated files in
those directories.

| Directory | Source files |
|---|---|
| `data/BlogCatalog`, `data/Flickr` | `adj_matrix.npy`, `node_attr.npy` in each directory |
| `data/CiaoDVD` | `movie-ratings.txt`, `trusts.txt` |
| `data/GitHub` | `musae_git_edges.csv`, `musae_git_features.json`, `musae_git_target.csv` |
| `data/Epinions/epinions` | `user_rating.txt`, `rating.txt` |
| `data/pokec` | `soc-pokec-profiles.txt`, `soc-pokec-relationships.txt` |
| `data/Yelp` | `yelp_academic_dataset_user.json`, `yelp_academic_dataset_review.json` |

For information on where to download these datasets, see the dataset references in our paper.

## Generate the Main Inputs

Run the commands for the datasets you need:

```bash
for dataset in BlogCatalog Flickr; do
  python3 preprocessing/preprocess_blogcatalog.py \
    --adj-matrix "data/$dataset/adj_matrix.npy" \
    --attr-matrix "data/$dataset/node_attr.npy" \
    --output-dir "data/$dataset" \
    --min-hyperedge-size 5 --max-hyperedge-size 25 --top-k-attrs-per-node 30
done

python3 preprocessing/preprocess_ciaodvd.py
python3 preprocessing/preprocess_github.py \
  --max-feature-support 500 --top-k-features-per-node 15 --disable-social-components
python3 preprocessing/preprocess_epinions.py
python3 preprocessing/preprocess_pokec.py \
  --max-feature-support 2000 --top-k-features-per-node 20
python3 preprocessing/preprocess_yelp.py \
  --min-stars 4.0 --min-business-support 5 --max-business-support 2000 \
  --top-k-businesses-per-user 20 --max-businesses-per-user 100 --disable-friend-components
```

## Generate Threshold Files

Run this after generating `hyperedges.txt`; replace `BlogCatalog` with the
desired dataset. The command writes the uniform, exponential, and mixed-three
threshold files together.

```bash
python3 preprocessing/generate_hyperedge_thresholds.py --data-dir data/BlogCatalog --seed 1
```

## Generate Base, High, and XHigh Variants

Generate the main inputs first, then run:

```bash
python3 preprocessing/generate_hyperedge_variants.py \
  --datasets all --variants base,high,xhigh --threshold-seed 1
```

Use a comma-separated subset such as `--datasets BlogCatalog,Flickr` to process
only those datasets, or add `--dry-run` to print the commands without writing
outputs. The generated hyperedges and matching threshold files are under
`data/<dataset>/hyperedge_variants/<variant>/`.
