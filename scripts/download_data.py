"""Download the raw Amazon Reviews 2023 files (resumable). ~11 GB reviews + ~2.8 GB meta."""

import argparse

from huggingface_hub import hf_hub_download

from semtower.config import load_config, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", choices=["review", "meta"], help="download just one file")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    ds, raw_dir = cfg["dataset"], resolve(cfg, "raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)

    files = {"review": ds["review_file"], "meta": ds["meta_file"]}
    for name, fname in files.items():
        if args.only and args.only != name:
            continue
        # hf_hub_download resumes partial downloads and skips complete ones.
        path = hf_hub_download(
            repo_id=ds["hf_repo"], filename=fname, repo_type="dataset", local_dir=raw_dir
        )
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
