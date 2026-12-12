# SemTower

A two-tower retrieval system for e-commerce: items represented by Semantic IDs, users encoded by a
small transformer over recent behaviour, served as one Triton BLS cascade
(user tower -> ANN index -> ranker).

Dataset: [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), Beauty & Personal Care.

## Quickstart

```bash
make setup      # uv sync
make download   # ~14 GB raw jsonl into data/raw (resumable)
make build      # 5-core filter -> data/processed/{interactions,items,user_map}.parquet
make eda        # reports/dataset_stats.md + reports/longtail.png
make test
```

## Layout

```
semtower/    package (data/, later eval/, models/, serving/)
scripts/     download_data.py, build_dataset.py, eda.py
configs/     base.yaml
data/        raw/ and processed/ (gitignored)
reports/     stats and plots
tests/
```
