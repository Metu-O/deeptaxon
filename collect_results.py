#!/usr/bin/env python3
"""
make_figures.py — Generate publication‑ready figures from your 16S→Taxonomy→AMR pipeline outputs.

Inputs (choose what you have):
 • Predictions CSV from Script 4 (e.g., taxonomy_predictions.csv)
 • Stats prefix from Script 5 (e.g., ./stats/taxonomy → loads taxonomy.summary.csv and per‑level files)
 • Joined AMR CSV from Script 6 (e.g., joined_predictions_amr.csv)

Outputs:
 • PNG figures and CSVs in --out_dir (default ./figures)

Notes:
 • Uses only matplotlib (no seaborn). One chart per figure. No explicit colors.
 • Figures limit to top‑K categories to keep plots readable.
 • Robust to missing files: will compute from predictions.csv where stats files are absent.
"""

import argparse
import os
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# Utilities
# ----------------------------
def load_config(path: Path) -> Dict:
  with open(path, "r") as f:
    return json.load(f)

def ensure_dir(p: Path) -> None:
  p.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, path: Path) -> None:
  ensure_dir(path.parent)
  fig.savefig(path, bbox_inches="tight", dpi=150)
  plt.close(fig)


def parse_thresholds(thr_str: str) -> List[float]:
  parts = [t.strip() for t in thr_str.split(",") if t.strip()]
  out: List[float] = []
  for p in parts:
    try:
      out.append(float(p))
    except ValueError:
      print(f"[warn] Skipping invalid threshold '{p}'", file=sys.stderr)
  out = sorted({t for t in out if 0.0 <= t <= 1.0})
  return out or [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


# ----------------------------
# Loaders
# ----------------------------

def load_predictions(pred_csv: Optional[Path]) -> Optional[pd.DataFrame]:
  if not pred_csv:
    return None
  if not pred_csv.exists():
    print(f"[warn] predictions CSV not found: {pred_csv}")
    return None
  df = pd.read_csv(pred_csv)
  # Normalize level columns for convenience
  # Ensure lowercase level column names if present (kingdom..species)
  df.columns = [c.lower() for c in df.columns]
  return df


def load_stats_prefix(stats_prefix: Optional[Path]) -> Dict[str, Path]:
  files: Dict[str, Path] = {}
  if not stats_prefix:
    return files
  # Known per‑level companions created by Script 5
  for lvl in ["kingdom", "phylum", "class", "order", "family", "genus", "species"]:
    hist = stats_prefix.parent / f"{stats_prefix.name}.{lvl}.confidence_histogram.csv"
    freq = stats_prefix.parent / f"{stats_prefix.name}.{lvl}.label_frequencies.csv"
    topk = None # not strictly needed; we can compute from freq
    if hist.exists():
      files[f"{lvl}_hist"] = hist
    if freq.exists():
      files[f"{lvl}_freq"] = freq
  # Global summary (optional)
  summary = stats_prefix.with_suffix(".summary.csv")
  if summary.exists():
    files["summary"] = summary
  return files


def load_amr(amr_csv: Optional[Path]) -> Optional[pd.DataFrame]:
  if not amr_csv:
    return None
  if not amr_csv.exists():
    print(f"[warn] AMR CSV not found: {amr_csv}")
    return None
  df = pd.read_csv(amr_csv)
  df.columns = [c.strip() for c in df.columns]
  return df


# ----------------------------
# Figure builders
# ----------------------------


def figure_conf_hist(level: str, hist_df: Optional[pd.DataFrame], pred_df: Optional[pd.DataFrame], out_dir: Path) -> Optional[Path]:
  """Plot confidence histogram for a level using Script 5 histogram if available, else compute from predictions."""
  if hist_df is None:
    if pred_df is None:
      return None
    conf_col = f"{level}_conf"
    if conf_col not in pred_df.columns:
      return None
    x = pd.to_numeric(pred_df[conf_col], errors="coerce").dropna().clip(0, 1)
    if x.empty:
      return None
    counts, edges = np.histogram(x.values, bins=np.linspace(0, 1, 21))
    hist_df = pd.DataFrame({
      "bin_left": edges[:-1],
      "bin_right": edges[1:],
      "count": counts
    })
    denom = max(int(x.size), 1)
    hist_df["percent"] = (hist_df["count"] * 100.0 / denom)
  # Plot
  fig = plt.figure()
  centers = (hist_df["bin_left"] + hist_df["bin_right"]) / 2.0
  plt.bar(centers, hist_df["percent"].values, width=0.05, align="center")
  plt.xlabel(f"{level.title()} confidence")
  plt.ylabel("Percent of reads")
  plt.title(f"Confidence distribution — {level.title()}")
  out_path = out_dir / f"conf_hist_{level}.png"
  save_fig(fig, out_path)
  return out_path


def figure_topk_labels(level: str, freq_df: Optional[pd.DataFrame], pred_df: Optional[pd.DataFrame], out_dir: Path, top_k: int) -> Optional[Path]:
  """Bar chart of top‑K labels at a given taxonomy level."""
  if freq_df is None:
    if pred_df is None or level not in pred_df.columns:
      return None
    lbl = pred_df[level].dropna().astype(str)
    if lbl.empty:
      return None
    vc = lbl.value_counts().head(top_k)
    freq_df = pd.DataFrame({"label": vc.index, "count": vc.values})
  else:
    # Expect columns: label, count (Script 5)
    freq_df = freq_df.copy()
    # Some files may contain all labels; reduce to top_k
    freq_df = freq_df.sort_values("count", ascending=False).head(top_k)
  if freq_df.empty:
    return None
  fig = plt.figure()
  plt.barh(range(len(freq_df)), freq_df["count"].values)
  plt.yticks(range(len(freq_df)), freq_df["label"].values)
  plt.xlabel("Count of reads")
  plt.title(f"Top {len(freq_df)} {level.title()} labels")
  plt.gca().invert_yaxis()
  out_path = out_dir / f"top{len(freq_df)}_{level}_labels.png"
  save_fig(fig, out_path)
  return out_path


def figure_yield_vs_threshold(amr_df: Optional[pd.DataFrame], thresholds: List[float], out_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
  """Plots read‑level and sample‑level AMR positivity vs species_conf threshold using AMR_any."""
  if amr_df is None or "AMR_any" not in amr_df.columns:
    return None, None
  # Find confidence column (species_conf preferred)
  conf_col = None
  for c in ["species_conf", "Species_conf", "species_confidence", "species_probability"]:
    if c in amr_df.columns:
      conf_col = c
      break
  if conf_col is None:
    print("[warn] No species confidence column found in AMR CSV; using threshold‑agnostic AMR_any.")
    # Build flat lines at the AMR_any rate
    rate_reads = float(amr_df["AMR_any"].fillna(False).mean()) * 100.0
    by_sample = None
    if "sample-id" in amr_df.columns:
      by_sample = amr_df.groupby("sample-id")["AMR_any"].any().mean() * 100.0
    # Plot simple constants
    fig1 = plt.figure()
    plt.plot(thresholds, [rate_reads]*len(thresholds))
    plt.xlabel("Species confidence threshold")
    plt.ylabel("% reads flagged (AMR_any)")
    plt.title("AMR positivity vs threshold (reads)")
    p1 = out_dir / "amr_yield_vs_threshold_reads.png"
    save_fig(fig1, p1)
    p2 = None
    if by_sample is not None:
      fig2 = plt.figure()
      plt.plot(thresholds, [by_sample]*len(thresholds))
      plt.xlabel("Species confidence threshold")
      plt.ylabel("% samples with ≥1 AMR‑flagged read")
      plt.title("AMR positivity vs threshold (samples)")
      p2 = out_dir / "amr_yield_vs_threshold_samples.png"
      save_fig(fig2, p2)
    return p1, p2

  # Threshold‑dependent case
  reads_rates: List[float] = []
  sample_rates: List[float] = []
  has_samples = "sample-id" in amr_df.columns
  for t in thresholds:
    m = amr_df["AMR_any"].fillna(False) & (pd.to_numeric(amr_df[conf_col], errors="coerce") >= t)
    reads_rates.append(float(m.mean()) * 100.0)
    if has_samples:
      sample_rates.append(float(amr_df.assign(_flag=m).groupby("sample-id")["_flag"].any().mean()) * 100.0)
  # Plot reads
  fig1 = plt.figure()
  plt.plot(thresholds, reads_rates, marker="o")
  plt.xlabel("Species confidence threshold")
  plt.ylabel("% reads flagged (AMR_any & conf≥t)")
  plt.title("AMR positivity vs threshold (reads)")
  p1 = out_dir / "amr_yield_vs_threshold_reads.png"
  save_fig(fig1, p1)
  # Plot samples
  p2 = None
  if has_samples:
    fig2 = plt.figure()
    plt.plot(thresholds, sample_rates, marker="o")
    plt.xlabel("Species confidence threshold")
    plt.ylabel("% samples with ≥1 AMR‑flagged read")
    plt.title("AMR positivity vs threshold (samples)")
    p2 = out_dir / "amr_yield_vs_threshold_samples.png"
    save_fig(fig2, p2)
  return p1, p2


def figure_drug_class_heatmap(amr_df: Optional[pd.DataFrame], out_dir: Path, top_species: int, top_classes: int, threshold: float) -> Optional[Path]:
  if amr_df is None:
    return None
  if "AMR_any" not in amr_df.columns:
    return None
  df = amr_df.copy()
  # Try to filter by confidence if available
  conf_col = None
  for c in ["species_conf", "Species_conf", "species_confidence", "species_probability"]:
    if c in df.columns:
      conf_col = c
      break
  if conf_col is not None:
    df = df[pd.to_numeric(df[conf_col], errors="coerce") >= threshold]
  df = df[df["AMR_any"].fillna(False)]
  if df.empty:
    return None
  # Columns
  species_col = None
  for c in ["species_norm", "species", "Species"]:
    if c in df.columns:
      species_col = c
      break
  drug_col = None
  for c in ["Drug_Class", "drug_class", "DRUG_CLASS"]:
    if c in df.columns:
      drug_col = c
      break
  if species_col is None or drug_col is None:
    return None
  # Expand multiple classes per row (semicolon‑separated)
  exploded = df.assign(**{drug_col: df[drug_col].astype(str).str.split("; ")}).explode(drug_col)
  exploded[drug_col] = exploded[drug_col].str.strip()
  exploded = exploded[exploded[drug_col] != ""]
  if exploded.empty:
    return None
  # Top categories
  top_sp = exploded[species_col].value_counts().head(top_species).index.tolist()
  top_dc = exploded[drug_col].value_counts().head(top_classes).index.tolist()
  sub = exploded[exploded[species_col].isin(top_sp) & exploded[drug_col].isin(top_dc)]
  if sub.empty:
    return None
  # Pivot counts of reads (could also do unique samples)
  piv = (sub
     .groupby([species_col, drug_col])
     .size()
     .unstack(fill_value=0)
     .reindex(index=top_sp, columns=top_dc))
  # Plot heatmap
  fig = plt.figure()
  plt.imshow(piv.values, aspect="auto")
  plt.yticks(range(len(piv.index)), piv.index)
  plt.xticks(range(len(piv.columns)), piv.columns, rotation=45, ha="right")
  plt.xlabel("Drug class")
  plt.ylabel("Species")
  plt.title(f"AMR signal — Top {len(top_sp)} species × Top {len(top_dc)} drug classes\n(conf ≥ {threshold})")
  out_path = out_dir / f"amr_heatmap_species_x_drugclass_confge{str(threshold).replace('.', '')}.png"
  save_fig(fig, out_path)
  return out_path


def figure_top_drug_classes(amr_df: Optional[pd.DataFrame], out_dir: Path, threshold: float, top_k: int) -> Optional[Path]:
  if amr_df is None or "AMR_any" not in amr_df.columns:
    return None
  df = amr_df.copy()
  conf_col = None
  for c in ["species_conf", "Species_conf", "species_confidence", "species_probability"]:
    if c in df.columns:
      conf_col = c
      break
  if conf_col is not None:
    df = df[pd.to_numeric(df[conf_col], errors="coerce") >= threshold]
  df = df[df["AMR_any"].fillna(False)]
  if df.empty:
    return None
  drug_col = None
  for c in ["Drug_Class", "drug_class", "DRUG_CLASS"]:
    if c in df.columns:
      drug_col = c
      break
  if drug_col is None:
    return None
  expl = df.assign(**{drug_col: df[drug_col].astype(str).str.split("; ")}).explode(drug_col)
  expl[drug_col] = expl[drug_col].str.strip()
  expl = expl[expl[drug_col] != ""]
  if expl.empty:
    return None
  vc = expl[drug_col].value_counts().head(top_k)
  fig = plt.figure()
  plt.barh(range(len(vc)), vc.values)
  plt.yticks(range(len(vc)), vc.index)
  plt.xlabel("Flagged reads")
  plt.title(f"Top {len(vc)} drug classes (conf ≥ {threshold})")
  plt.gca().invert_yaxis()
  out_path = out_dir / f"top{len(vc)}_drug_classes_confge{str(threshold).replace('.', '')}.png"
  save_fig(fig, out_path)
  return out_path


def shannon_diversity(counts: np.ndarray) -> float:
  counts = counts.astype(float)
  total = counts.sum()
  if total <= 0:
    return 0.0
  p = counts / total
  # add small epsilon to avoid log(0)
  return float(-(p * np.log(p + 1e-12)).sum())


def write_sample_summary(amr_df: Optional[pd.DataFrame], pred_df: Optional[pd.DataFrame], out_dir: Path, threshold: float) -> Optional[Path]:
  """Create per-sample summary CSV with AMR yield, diversity, and top species."""
  if amr_df is None and pred_df is None:
    return None
  # Prefer AMR CSV for AMR metrics; fall back to predictions for species diversity
  summary_rows = []
  have_amr = amr_df is not None and "AMR_any" in amr_df.columns and "sample-id" in amr_df.columns
  have_pred = pred_df is not None and "sample-id" in (pred_df.columns if pred_df is not None else [])

  # Build AMR-based stats
  amr_stats = None
  if have_amr:
    df = amr_df.copy()
    conf_col = None
    for c in ["species_conf", "Species_conf", "species_confidence", "species_probability"]:
      if c in df.columns:
        conf_col = c
        break
    if conf_col is not None:
      df["_flag"] = df["AMR_any"].fillna(False) & (pd.to_numeric(df[conf_col], errors="coerce") >= threshold)
    else:
      df["_flag"] = df["AMR_any"].fillna(False)
    grp = df.groupby("sample-id")
    amr_stats = grp["_flag"].agg(["sum", "count"]).rename(columns={"sum": "amr_flagged_reads", "count": "n_reads"})
    amr_stats["pct_flagged_reads"] = (amr_stats["amr_flagged_reads"] * 100.0 / amr_stats["n_reads"]).astype(float)
    # collect unique drug classes per sample
    drug_col = None
    for c in ["Drug_Class", "drug_class", "DRUG_CLASS"]:
      if c in df.columns:
        drug_col = c
        break
    if drug_col is not None:
      expl = df[df["_flag"]].assign(**{drug_col: df[drug_col].astype(str).str.split("; ")}).explode(drug_col)
      expl[drug_col] = expl[drug_col].str.strip()
      expl = expl[expl[drug_col] != ""]
      classes = expl.groupby("sample-id")[drug_col].apply(lambda s: "; ".join(sorted(set(s))))
      amr_stats["drug_classes_present"] = classes
    else:
      amr_stats["drug_classes_present"] = ""

  # Build species diversity from predictions (if available)
  div_stats = None
  if have_pred:
    dfp = pred_df.copy()
    if "species" in dfp.columns:
      grp2 = dfp.groupby("sample-id")["species"].apply(lambda s: s.dropna().astype(str))
      # compute counts per sample
      rows = []
      for sid, series in grp2.items():
        vc = series.value_counts()
        H = shannon_diversity(vc.values)
        top_species = ", ".join(vc.head(5).index.tolist())
        rows.append({"sample-id": sid, "n_species": int(vc.size), "shannon": H, "top_species": top_species})
      div_stats = pd.DataFrame(rows).set_index("sample-id")

  # Merge
  if amr_stats is None and div_stats is None:
    return None
  if amr_stats is None:
    out = div_stats
  elif div_stats is None:
    out = amr_stats
  else:
    out = amr_stats.join(div_stats, how="outer")
  out_path = out_dir / "sample_summary.csv"
  out.sort_index().to_csv(out_path)
  return out_path


def figure_sample_amr_rate_histogram(amr_df: Optional[pd.DataFrame], out_dir: Path, threshold: float) -> Optional[Path]:
  if amr_df is None or "AMR_any" not in amr_df.columns or "sample-id" not in amr_df.columns:
    return None
  df = amr_df.copy()
  conf_col = None
  for c in ["species_conf", "Species_conf", "species_confidence", "species_probability"]:
    if c in df.columns:
      conf_col = c
      break
  if conf_col is not None:
    df["_flag"] = df["AMR_any"].fillna(False) & (pd.to_numeric(df[conf_col], errors="coerce") >= threshold)
  else:
    df["_flag"] = df["AMR_any"].fillna(False)
  rates = df.groupby("sample-id")["_flag"].mean() * 100.0
  fig = plt.figure()
  plt.hist(rates.values, bins=20)
  plt.xlabel("% reads flagged per sample")
  plt.ylabel("Number of samples")
  plt.title(f"Distribution of AMR positivity across samples (conf ≥ {threshold})")
  out_path = out_dir / f"sample_amr_rate_hist_confge{str(threshold).replace('.', '')}.png"
  save_fig(fig, out_path)
  return out_path


def figure_sample_amr_heatmap(amr_df: Optional[pd.DataFrame], out_dir: Path, top_samples: int, top_drug_classes: int, threshold: float) -> Optional[Path]:
  if amr_df is None or "AMR_any" not in amr_df.columns or "sample-id" not in amr_df.columns:
    return None
  df = amr_df.copy()
  conf_col = None
  for c in ["species_conf", "Species_conf", "species_confidence", "species_probability"]:
    if c in df.columns:
      conf_col = c
      break
  if conf_col is not None:
    df = df[pd.to_numeric(df[conf_col], errors="coerce") >= threshold]
  df = df[df["AMR_any"].fillna(False)]
  if df.empty:
    return None
  drug_col = None
  for c in ["Drug_Class", "drug_class", "DRUG_CLASS"]:
    if c in df.columns:
      drug_col = c
      break
  if drug_col is None:
    return None
  expl = df.assign(**{drug_col: df[drug_col].astype(str).str.split("; ")}).explode(drug_col)
  expl[drug_col] = expl[drug_col].str.strip()
  expl = expl[(expl[drug_col] != "")]
  if expl.empty:
    return None
  # Top samples and classes
  top_samp = expl["sample-id"].value_counts().head(top_samples).index.tolist()
  top_dc = expl[drug_col].value_counts().head(top_drug_classes).index.tolist()
  sub = expl[expl["sample-id"].isin(top_samp) & expl[drug_col].isin(top_dc)].copy()
  # binary present/absent per sample×class
  sub["present"] = True
  piv = sub.pivot_table(index="sample-id", columns=drug_col, values="present", aggfunc="any", fill_value=False)
  piv = piv.reindex(index=top_samp, columns=top_dc)
  fig = plt.figure()
  plt.imshow(piv.values.astype(int), aspect="auto")
  plt.yticks(range(len(piv.index)), piv.index)
  plt.xticks(range(len(piv.columns)), piv.columns, rotation=45, ha="right")
  plt.xlabel("Drug class")
  plt.ylabel("Sample")
  plt.title(f"Per-sample AMR class presence (top {len(top_samp)} samples × top {len(top_dc)} classes)(conf ≥ {threshold})")
  out_path = out_dir / f"sample_x_drugclass_presence_confge{str(threshold).replace('.', '')}.png"
  save_fig(fig, out_path)
  return out_path


def figure_sample_species_stacked_bar(pred_df: Optional[pd.DataFrame], out_dir: Path, top_samples: int, top_species: int) -> Optional[Path]:
  if pred_df is None or "sample-id" not in pred_df.columns or "species" not in pred_df.columns:
    return None
  df = pred_df.copy()
  # Limit to top samples by read count
  top_samp = df["sample-id"].value_counts().head(top_samples).index.tolist()
  sub = df[df["sample-id"].isin(top_samp)]
  # Top species overall to keep legend readable
  top_sp = sub["species"].value_counts().head(top_species).index.tolist()
  sub = sub[sub["species"].isin(top_sp)]
  if sub.empty:
    return None
  piv = (sub.groupby(["sample-id", "species"]).size().unstack(fill_value=0).reindex(index=top_samp, columns=top_sp))
  # Plot stacked bars (defaults colors; not explicitly set)
  fig = plt.figure()
  bottom = np.zeros(len(piv.index))
  for sp in piv.columns:
    plt.bar(range(len(piv.index)), piv[sp].values, bottom=bottom, label=sp)
    bottom += piv[sp].values
  plt.xticks(range(len(piv.index)), piv.index, rotation=45, ha="right")
  plt.ylabel("Reads")
  plt.title(f"Per-sample species composition (top {len(top_samp)} samples × top {len(top_sp)} species)")
  plt.legend(loc="best", fontsize="small", ncol=2)
  out_path = out_dir / "sample_species_composition.png"
  save_fig(fig, out_path)
  return out_path


# ----------------------------
# Results summary (numbers for the paper)
# ----------------------------

def load_eval_json(path: Optional[Path]) -> Optional[dict]:
  if not path:
    return None
  if not path.exists():
    print(f"[warn] eval JSON not found: {path}")
    return None
  try:
    return json.loads(Path(path).read_text())
  except Exception as e:
    print(f"[warn] failed to parse eval JSON {path}: {e}")
    return None


def percentile(a: np.ndarray, q: float) -> float:
  if a.size == 0:
    return float("nan")
  return float(np.percentile(a, q))


def species_conf_stats(pred_df: Optional[pd.DataFrame]) -> Optional[dict]:
  if pred_df is None or "species_conf" not in pred_df.columns:
    return None
  x = pd.to_numeric(pred_df["species_conf"], errors="coerce").dropna()
  if x.empty:
    return None
  return {
    "count": int(x.size),
    "mean": float(x.mean()),
    "p50": percentile(x.values, 50),
    "p90": percentile(x.values, 90),
    "min": float(x.min()),
    "max": float(x.max()),
  }


def offload_table(pred_df: Optional[pd.DataFrame], thresholds: List[float]) -> Optional[List[dict]]:
  if pred_df is None or "species_conf" not in pred_df.columns:
    return None
  x = pd.to_numeric(pred_df["species_conf"], errors="coerce")
  out = []
  n = max(len(x), 1)
  for t in thresholds:
    m = x >= t
    out.append({"threshold": t, "offload_pct": float(m.mean()) * 100.0, "n_offloaded": int(m.sum()), "n_total": int(len(x))})
  return out


def amr_yield_tables(amr_df: Optional[pd.DataFrame], thresholds: List[float]) -> Tuple[Optional[List[dict]], Optional[List[dict]]]:
  if amr_df is None or "AMR_any" not in amr_df.columns:
    return None, None
  # detect confidence column
  conf_col = None
  for c in ["species_conf", "Species_conf", "species_confidence", "species_probability"]:
    if c in amr_df.columns:
      conf_col = c
      break
  reads_rows: List[dict] = []
  sample_rows: List[dict] = []
  has_samples = "sample-id" in amr_df.columns
  if conf_col is None:
    # threshold-agnostic
    rate_reads = float(amr_df["AMR_any"].fillna(False).mean()) * 100.0
    reads_rows.append({"threshold": None, "reads_pct": rate_reads})
    if has_samples:
      sample_rows.append({
        "threshold": None,
        "samples_pct": float(amr_df.groupby("sample-id")["AMR_any"].any().mean()) * 100.0,
      })
    return reads_rows, sample_rows if sample_rows else None
  # threshold-aware
  sc = pd.to_numeric(amr_df[conf_col], errors="coerce")
  for t in thresholds:
    mask = amr_df["AMR_any"].fillna(False) & (sc >= t)
    reads_rows.append({"threshold": t, "reads_pct": float(mask.mean()) * 100.0, "n_flagged": int(mask.sum()), "n_total": int(len(mask))})
    if has_samples:
      per_sample = amr_df.assign(_flag=mask).groupby("sample-id")["_flag"].any()
      sample_rows.append({"threshold": t, "samples_pct": float(per_sample.mean()) * 100.0, "n_flagged_samples": int(per_sample.sum()), "n_samples": int(per_sample.size)})
  return reads_rows, sample_rows if sample_rows else None


def top_species_table(pred_df: Optional[pd.DataFrame], k: int = 10) -> Optional[List[dict]]:
  if pred_df is None or "species" not in pred_df.columns:
    return None
  vc = pred_df["species"].dropna().astype(str).value_counts().head(k)
  return [{"species": str(s), "count": int(c)} for s, c in vc.items()]


def top_drug_classes_table(amr_df: Optional[pd.DataFrame], threshold: float, k: int = 10) -> Optional[List[dict]]:
  if amr_df is None or "AMR_any" not in amr_df.columns:
    return None
  df = amr_df.copy()
  conf_col = None
  for c in ["species_conf", "Species_conf", "species_confidence", "species_probability"]:
    if c in df.columns:
      conf_col = c
      break
  if conf_col is not None:
    df = df[pd.to_numeric(df[conf_col], errors="coerce") >= threshold]
  df = df[df["AMR_any"].fillna(False)]
  if df.empty:
    return None
  drug_col = None
  for c in ["Drug_Class", "drug_class", "DRUG_CLASS"]:
    if c in df.columns:
      drug_col = c
      break
  if drug_col is None:
    return None
  expl = df.assign(**{drug_col: df[drug_col].astype(str).str.split("; ")}).explode(drug_col)
  expl[drug_col] = expl[drug_col].str.strip()
  expl = expl[expl[drug_col] != ""]
  vc = expl[drug_col].value_counts().head(k)
  return [{"drug_class": str(dc), "count": int(c)} for dc, c in vc.items()]


def species_blank_from_summary(stats_files: Dict[str, Path]) -> Optional[dict]:
  p = stats_files.get("summary")
  if not p:
    return None
  try:
    df = pd.read_csv(p)
  except Exception as e:
    print(f"[warn] could not read stats summary: {e}")
    return None
  # Find species row
  if "level" not in df.columns:
    return None
  row = df[df["level"].str.lower() == "species"].copy()
  if row.empty:
    return None
  r = row.iloc[0]
  return {
    "n_total": int(r.get("n_total", 0)),
    "n_blank": int(r.get("n_blank", 0)),
    "pct_blank": float(r.get("pct_blank", 0.0)),
    "n_unique_labels": int(r.get("n_unique_labels", 0)),
    "conf_mean": (float(r.get("conf_mean")) if "conf_mean" in row.columns else None),
    "conf_p50": (float(r.get("conf_p50")) if "conf_p50" in row.columns else None),
    "conf_p90": (float(r.get("conf_p90")) if "conf_p90" in row.columns else None),
  }


def write_results_summary(out_dir: Path,
             pred_df: Optional[pd.DataFrame],
             amr_df: Optional[pd.DataFrame],
             stats_files: Dict[str, Path],
             thresholds: List[float],
             heatmap_threshold: float,
             eval_json: Optional[dict] = None,
             run_wall_seconds: Optional[float] = None,
             hardware: str = "",
             cost_per_sample: Optional[float] = None) -> Path:
  ensure_dir(out_dir)
  summary: dict = {"generated_by": "make_figures.py", "version": 1}

  # Totals
  if pred_df is not None:
    summary["total_reads"] = int(len(pred_df))
    if "sample-id" in pred_df.columns:
      summary["total_samples"] = int(pred_df["sample-id"].nunique())
  # Offload & confidences
  summary["offload"] = offload_table(pred_df, thresholds)
  summary["species_conf_stats"] = species_conf_stats(pred_df)

  # AMR yields
  reads_yield, sample_yield = amr_yield_tables(amr_df, thresholds)
  summary["amr_yield_reads"] = reads_yield
  summary["amr_yield_samples"] = sample_yield

  # Top lists
  summary["top_species"] = top_species_table(pred_df, k=10)
  summary["top_drug_classes_conf_ge"] = {str(heatmap_threshold): top_drug_classes_table(amr_df, heatmap_threshold, k=10)}

  # Stats summary (species blanks, unique labels)
  summary["species_level_qc"] = species_blank_from_summary(stats_files)

  # Eval JSON (optional, from Script 3 or other tools)
  if eval_json is not None:
    summary["eval"] = eval_json

  # Write JSON and a human-readable TXT
  json_path = out_dir/"results_summary.json"
  Path(json_path).write_text(json.dumps(summary, indent=2))

  txt_path = out_dir/"results_summary.txt"
  
  with open(txt_path, "w") as f:
    f.write("RESULTS SUMMARY\n")
    f.write("================\n")
    if "total_reads" in summary:
      f.write(f"Total reads: {summary['total_reads']:,}\n")
    if summary.get("total_samples") is not None:
      f.write(f"Total samples: {summary['total_samples']:,}\n")
    if summary.get("species_conf_stats"):
      s = summary["species_conf_stats"]
      f.write(f"Species confidence — mean: {s['mean']:.3f}, p50: {s['p50']:.3f}, p90: {s['p90']:.3f}\n")
    if summary.get("species_level_qc"):
      qc = summary["species_level_qc"]
      f.write(f"Species QC — blanks: {qc['pct_blank']:.2f}% ({qc['n_blank']:,}/{qc['n_total']:,}), unique species: {qc['n_unique_labels']:,}\n")
    if summary.get("offload"):
      f.write("\nOffload vs threshold (species_conf):\n")
      for row in summary["offload"]:
        f.write(f" t={row['threshold']:.2f}: {row['offload_pct']:.2f}% ({row['n_offloaded']:,}/{row['n_total']:,})\n")
    if summary.get("amr_yield_reads"):
      f.write("AMR read-level positivity vs threshold:\n")
      for row in summary["amr_yield_reads"]:
        t = row.get("threshold")
        tstr = f"t={t:.2f}" if t is not None else "t=NA"
        f.write(f" {tstr}: {row['reads_pct']:.2f}%\n")
        if "n_flagged" in row:
          f.write(f" ({row['n_flagged']:,}/{row['n_total']:,})\n")
        f.write("")
    if summary.get("amr_yield_samples"):
      f.write("AMR sample-level positivity vs threshold:\n")
      for row in summary["amr_yield_samples"]:
        t = row.get("threshold")
        tstr = f"t={t:.2f}" if t is not None else "t=NA"
        f.write(f" {tstr}: {row['samples_pct']:.2f}%\n")
        if "n_flagged_samples" in row:
          f.write(f" ({row['n_flagged_samples']:,}/{row['n_samples']:,})\n")
        f.write("")
    if summary.get("top_species"):
      f.write("Top species (reads):\n")
      for r in summary["top_species"]:
        f.write(f" {r['species']}: {r['count']:,}\n")
    if summary.get("top_drug_classes_conf_ge"):
      f.write("Top drug classes (AMR, conf≥heatmap_threshold):\n")
      rows = list(summary["top_drug_classes_conf_ge"].values())[0] or []
      for r in rows:
        f.write(f" {r['drug_class']}: {r['count']:,}\n")
    if summary.get("eval"):
      f.write("Eval JSON present — include species accuracy/macro-F1 from training eval in manuscript.\n")

  # Also echo to stdout for copy/paste
  print("[RESULTS] Wrote results_summary.json and results_summary.txt with key numbers for the paper")
  return txt_path


# ----------------------------
# Main
# ----------------------------

def main():
  ap = argparse.ArgumentParser(description="Generate figures for the 16S→Taxonomy→AMR pipeline")
  ap.add_argument("--config", type=Path, default=Path("configs.json"), help="Path to configs.json")
  args = ap.parse_args()

  cfg = load_config(args.config)
  results_cfg = cfg.get("results", {})

  out_dir = Path(results_cfg.get("out_dir", ""))
  predictions = Path(results_cfg.get("predictions", ""))
  stats_prefix = Path(results_cfg.get("predictions", ""))
  amr = Path(results_cfg.get("amr", ""))
  run_thresholds = results_cfg.get("thresholds", "")
  top_k = results_cfg.get("top_k", "")
  eval_json = Path(results_cfg.get("eval_json", ""))
  heatmap_threshold = results_cfg.get("heatmap_threshold", "")
  top_species = results_cfg.get("top_species", "")
  top_drug_classes = results_cfg.get("top_drug_classes", "")

  ensure_dir(out_dir)

  pred_df = load_predictions(predictions)
  stats_files = load_stats_prefix(stats_prefix)
  amr_df = load_amr(amr)

  thresholds = parse_thresholds(run_thresholds)

  produced: List[Path] = []

  # A) Confidence histograms & Top‑K labels per level
  levels = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]
  for lvl in levels:
    hist_df = None
    if f"{lvl}_hist" in stats_files:
      try:
        hist_df = pd.read_csv(stats_files[f"{lvl}_hist"])
      except Exception as e:
        print(f"[warn] Could not read histogram for {lvl}: {e}")
    p = figure_conf_hist(lvl, hist_df, pred_df, out_dir)
    if p is not None:
      produced.append(p)
    # Top‑K labels
    freq_df = None
    if f"{lvl}_freq" in stats_files:
      try:
        freq_df = pd.read_csv(stats_files[f"{lvl}_freq"])
      except Exception as e:
        print(f"[warn] Could not read label frequencies for {lvl}: {e}")
    p = figure_topk_labels(lvl, freq_df, pred_df, out_dir, top_k)
    if p is not None:
      produced.append(p)

  # B) Yield vs threshold (reads and samples)
  p_reads, p_samples = figure_yield_vs_threshold(amr_df, thresholds, out_dir)
  if p_reads:
    produced.append(p_reads)
  if p_samples:
    produced.append(p_samples)

  # C) Drug‑class heatmap & top drug classes
  p = figure_drug_class_heatmap(amr_df, out_dir, top_species, top_drug_classes, heatmap_threshold)
  if p is not None:
    produced.append(p)
  p = figure_top_drug_classes(amr_df, out_dir, heatmap_threshold, top_k)
  if p is not None:
    produced.append(p)

  # D) Simple README for provenance
  readme = out_dir / "README.txt"
  with open(readme, "w") as f:
    f.write("Generated figures:\n")
    for path in produced:
      f.write(f" - {path.name}\n")
    f.write("\nInputs provided:\n")
    f.write(f" predictions: {predictions}\n")
    f.write(f" stats_prefix: {stats_prefix}\n")
    f.write(f" amr: {amr}\n")
    f.write(f" thresholds: {thresholds}\n")
    f.write(f" heatmap_threshold: {heatmap_threshold}\n")
  print(f"[OK] Wrote {len(produced)} figure(s) to {out_dir}")

  # E) Results summary
  eval_data = load_eval_json(eval_json)
  write_results_summary(out_dir,
             pred_df,
             amr_df,
             stats_files,
             thresholds,
             heatmap_threshold,
             eval_json=eval_data)


if __name__ == "__main__":
  main()