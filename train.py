"""CLI:  python train.py --data <folder or .zip> --mode both"""
import argparse
from pathlib import Path

import config
from data_utils import discover, extract_zip
from trainer import run_many

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR), help="dataset folder or .zip")
    ap.add_argument("--mode", choices=["baseline", "heal", "both"], default="both")
    ap.add_argument("--head-epochs", type=int, default=config.HEAD_EPOCHS)
    ap.add_argument("--ft-epochs", type=int, default=config.FT_EPOCHS)
    a = ap.parse_args()

    src = extract_zip(a.data) if a.data.lower().endswith(".zip") else Path(a.data)
    classes, splits, info = discover(src)
    print(info)
    res = run_many(a.mode, classes, splits, a.head_epochs, a.ft_epochs,
                   progress=lambda d: print({k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}))
    for k, m in res.items():
        print(k, "macro recall", round(m["macro_recall"], 4), "accuracy", round(m["accuracy"], 4))
