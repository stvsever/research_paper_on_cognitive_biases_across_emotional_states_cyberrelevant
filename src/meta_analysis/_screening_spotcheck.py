"""Draw the screening spot-check samples from the Stage 18.3 output.

Two deterministic samples of title/abstract exclusions are drawn for reading:

  below_threshold   the 30 exclusions with the highest score among those excluded
                    only for falling below the score threshold
  no_bias_induction 30 exclusions (seeded hash-order draw) whose only reason is
                    `no_bias_construct` and whose title or abstract mentions an emotion
                    induction or manipulation (INDUCTION_MENTION_RE, broader than R1)
  r1_admitted       30 records (same hash order) that relaxation R1 retains, read to
                    estimate its precision; drawn from the canonical screening run

The reader's judgments (relevant experimental emotion-to-judgment study or not)
are recorded in data/screening_spotcheck.csv and summarised in
data/screening_changelog.md.

Usage:  python3 src/meta_analysis/_screening_spotcheck.py [--n 30] [--seed 15]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import textwrap
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ma_lib", _HERE / "_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)
_spec3 = importlib.util.spec_from_file_location("ma_screen", _HERE / "03_screen_title_abstract.py")
s3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(s3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=15)
    ap.add_argument("--out", default=str(lib.OUT / "03_spotcheck_sample.csv"))
    ap.add_argument("--screened", default=str(lib.OUT / "03_records_screened_noR1.parquet"),
                    help="the screening run without the R1 relaxation (03 --no-relax-r1 --tag noR1)")
    args = ap.parse_args()

    df = pd.read_parquet(args.screened)
    ex = df[df["screen_decision"] == "exclude"].copy()
    only = ex["exclude_reasons"].map(lambda r: list(r))
    below = ex[only.map(lambda r: r == ["below_score_threshold"])].sort_values("score", ascending=False)
    a = below.head(args.n).assign(sample="below_threshold")
    nb = ex[only.map(lambda r: r == ["no_bias_construct"])]
    text = nb["title"].fillna("") + ". " + nb["abstract"].fillna("")
    nbi = nb[text.map(lambda t: bool(s3.INDUCTION_MENTION_RE.search(t)))]
    # Hash order (record id + seed) instead of a seeded shuffle: the draw is stable
    # when the record pool grows, apart from new records that rank among the first n.
    key = nbi["record_id"].map(lambda r: hashlib.sha1(f"{args.seed}:{r}".encode()).hexdigest())
    b = nbi.assign(_k=key).sort_values("_k").head(args.n).drop(columns="_k").assign(sample="no_bias_induction")
    parts = [a, b]
    canon = lib.OUT / "03_records_screened.parquet"
    if canon.exists():
        c = pd.read_parquet(canon)
        c = c[(c["bias_construct_source"] == "R1_induction_judgment") & (c["screen_decision"] == "include")]
        ck = c["record_id"].map(lambda r: hashlib.sha1(f"{args.seed}:{r}".encode()).hexdigest())
        parts.append(c.assign(_k=ck).sort_values("_k").head(args.n).drop(columns="_k").assign(sample="r1_admitted"))
    out = pd.concat(parts)[["sample", "record_id", "score", "year", "doi", "title", "abstract"]]
    out["abstract"] = out["abstract"].map(lambda x: textwrap.shorten(str(x), 900))
    out.to_csv(args.out, index=False)
    print(f"below_threshold pool {len(below)} | no_bias_construct-only with an induction mention {len(nbi)}")
    print(f"wrote {len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
