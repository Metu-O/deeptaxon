#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Optional

def load_config(path: str) -> dict:
  with open(path) as f:
    return json.load(f)

def is_blank_series(s: pd.Series) -> pd.Series:
  if (pd.api.types.is_object_dtype(s) or
    pd.api.types.is_string_dtype(s) or
    pd.api.types.is_categorical_dtype(s)):
    ss = s.astype("string") # pandas string dtype, keeps <NA>
    return ss.isna() | ss.str.strip().isin(["", "nan", "none", "null"])
  return s.isna()

def pct(n, d):
  return (100.0 * n / d) if d else 0.0

def describe_conf(x: pd.Series) -> dict:
  x = pd.to_numeric(x, errors="coerce").dropna()
  if x.empty:
    return {
      "conf_count": 0, "conf_mean": None, "conf_std": None,
      "conf_min": None, "conf_p10": None, "conf_p25": None,
      "conf_p50": None, "conf_p75": None, "conf_p90": None,
      "conf_max": None, "conf_missing": None
    }
  q = np.percentile(x, [10, 25, 50, 75, 90])
  return {
    "conf_count": int(x.size),
    "conf_mean": float(x.mean()),
    "conf_std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
    "conf_min": float(x.min()),
    "conf_p10": float(q[0]),
    "conf_p25": float(q[1]),
    "conf_p50": float(q[2]),
    "conf_p75": float(q[3]),
    "conf_p90": float(q[4]),
    "conf_max": float(x.max()),
    "conf_missing": None
  }

def compute_level_stats(df: pd.DataFrame, level: str, conf_col: Optional[str]):
  n_total = len(df)
  if level not in df.columns:
    return {"level": level, "error": f"Missing label column '{level}'", "n_total": n_total}, None, None

  lbl = df[level]
  blank_mask = is_blank_series(lbl)
  n_blank = int(blank_mask.sum())
  n_nonblank = n_total - n_blank
  unique_nonblank = lbl[~blank_mask].nunique(dropna=True)

  # Full frequency table (exclude blanks)
  freq = (
    lbl[~blank_mask]
    .value_counts(dropna=True)
    .rename_axis("label")
    .reset_index(name="count")
  )
  freq["percent"] = freq["count"].apply(lambda c: pct(c, n_total))

  # Confidence stats (if column exists)
  conf_summary = {
    "conf_col": None,
    "conf_count": None, "conf_missing": None,
    "conf_mean": None, "conf_std": None,
    "conf_min": None, "conf_p10": None, "conf_p25": None,
    "conf_p50": None, "conf_p75": None, "conf_p90": None, "conf_max": None
  }
  conf_hist = None

  if conf_col and conf_col in df.columns:
    conf_series = pd.to_numeric(df[conf_col], errors="coerce")
    conf_summary = describe_conf(conf_series)
    conf_summary["conf_col"] = conf_col
    conf_summary["conf_missing"] = int(conf_series.isna().sum())

    # optional histogram (0-1 in 0.05 bins)
    bins = np.linspace(0, 1, 21)
    hist_counts, edges = np.histogram(conf_series.dropna(), bins=bins)
    conf_hist = pd.DataFrame({
      "bin_left": edges[:-1],
      "bin_right": edges[1:],
      "count": hist_counts
    })
    denom = len(conf_series.dropna())
    conf_hist["percent"] = conf_hist["count"].apply(lambda c: pct(c, denom))

  summary = {
    "level": level,
    "n_total": n_total,
    "n_blank": n_blank,
    "pct_blank": pct(n_blank, n_total),
    "n_nonblank": n_nonblank,
    "pct_nonblank": pct(n_nonblank, n_total),
    "n_unique_labels": int(unique_nonblank),
    **conf_summary,
    "error": None
  }

  return summary, freq, conf_hist

def main():
  ap = argparse.ArgumentParser(description="In-depth taxonomy stats (config-driven).")
  ap.add_argument("--config", default="configs.json", help="Path to configs.json")
  args = ap.parse_args()

  cfg = load_config(args.config)
  stats_cfg = cfg["stats"]

  input_csv = Path(stats_cfg["input_csv"])
  out_prefix = Path(stats_cfg["output_prefix"])
  top_k = int(stats_cfg.get("top_k", 50))

  df = pd.read_csv(input_csv)

  # Detect levels from label columns and *_conf pairs
  known_levels = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]
  levels = [lvl for lvl in known_levels if lvl in df.columns]

  # Also include any other columns that look like levels
  extra_levels = [c for c in df.columns if (c.endswith(tuple(known_levels)) and c not in levels)]
  for c in extra_levels:
    if c not in levels:
      levels.append(c)

  summaries = []
  out_prefix.parent.mkdir(parents=True, exist_ok=True)

  for lvl in levels:
    conf_col = f"{lvl}_conf" if f"{lvl}_conf" in df.columns else None
    summary, freq, conf_hist = compute_level_stats(df, lvl, conf_col)
    summaries.append(summary)

    if freq is not None:
      freq_path = Path(f"{out_prefix}.{lvl}.label_frequencies.csv")
      freq.to_csv(freq_path, index=False)

      # Top-K file
      topk_path = Path(f"{out_prefix}.{lvl}.top{top_k}.csv")
      freq.head(top_k).to_csv(topk_path, index=False)

    if conf_hist is not None:
      hist_path = Path(f"{out_prefix}.{lvl}.confidence_histogram.csv")
      conf_hist.to_csv(hist_path, index=False)

  summary_df = pd.DataFrame(summaries)
  summary_path = out_prefix.with_suffix(".summary.csv")
  summary_df.to_csv(summary_path, index=False)

  print(f"Loaded {input_csv} (n={len(df):,})")
  print(f"Wrote summary: {summary_path}")
  for lvl in levels:
    print(f" • Labels: {out_prefix}.{lvl}.label_frequencies.csv")
    if f"{lvl}_conf" in df.columns:
      print(f" • Conf hist: {out_prefix}.{lvl}.confidence_histogram.csv")

  # Pretty print condensed view
  view_cols = [
    "level","n_total","n_blank","pct_blank","n_nonblank","n_unique_labels",
    "conf_col","conf_count","conf_missing","conf_mean","conf_p10","conf_p50","conf_p90",
    "conf_min","conf_max"
  ]
  with pd.option_context("display.max_columns", None, "display.width", 180):
    print("\n=== Summary (per level) ===")
    print(summary_df[[c for c in view_cols if c in summary_df.columns]])

if __name__ == "__main__":
  main()