#!/usr/bin/env python3
import argparse, json, os, sys, math
from typing import Dict, List, Set, Tuple
import pandas as pd

# ---------------------------- Utilities ---------------------------- #

def die(msg: str):
  print(f"[error] {msg}", file=sys.stderr)
  sys.exit(1)

def ensure_dir(path: str):
  if not os.path.isdir(path):
    os.makedirs(path, exist_ok=True)

def split_multi(cell) -> List[str]:
  """Split a cell that may contain semicolon-separated values into clean tokens."""
  if cell is None or (isinstance(cell, float) and math.isnan(cell)):
    return []
  s = str(cell).strip()
  if not s:
    return []
  # Accept ; or , as separators; normalize to ;
  s = s.replace(",", ";")
  toks = [t.strip() for t in s.split(";")]
  return [t for t in toks if t]

def shannon_index(counts: List[float]) -> float:
  """Shannon diversity index H' over a list of counts."""
  total = float(sum(counts))
  if total <= 0:
    return 0.0
  H = 0.0
  for c in counts:
    if c > 0:
      p = c / total
      H -= p * math.log(p + 1e-15)
  return H

def to_float_series(s: pd.Series) -> pd.Series:
  return pd.to_numeric(s, errors="coerce").fillna(0.0)

# ---------------------------- Config ---------------------------- #

def load_cfg(path: str) -> Dict:
  try:
    with open(path, "r") as f:
      cfg = json.load(f)
  except Exception as e:
    die(f"Failed to read config: {e}")

  if "amr_stats" not in cfg or not isinstance(cfg["amr_stats"], dict):
    die("config.json must contain a 'stats' object.")

  st = cfg["amr_stats"]
  required = ["input", "out_dir", "sample_col", "species_col"]
  for k in required:
    if k not in st:
      die(f"Missing required setting 'amr_stats.{k}' in config.json")

  # Defaults
  st.setdefault("flag_col", "amr_flagged")
  st.setdefault("abundance_col", None)
  st.setdefault("score_col", None)

  st.setdefault("amr_cols", {})
  st["amr_cols"].setdefault("drug_class", "Drug_Class")
  st["amr_cols"].setdefault("amr_gene", "AMR_Gene")
  st["amr_cols"].setdefault("antibiotics", "Antibiotics")
  st["amr_cols"].setdefault("mechanism", "Resistance_Mechanism")

  return st

# ---------------------------- Core Stats ---------------------------- #

def compute_stats(df: pd.DataFrame, cfg: Dict) -> Dict[str, pd.DataFrame]:
  """
  Returns dict of DataFrames to write:
   - sample_summary
   - sample_drugclass_presence
   - sample_gene_presence
   - sample_taxa_amr (detailed table of AMR-flagged taxa per sample)
  """
  sample_col  = cfg["sample_col"]
  species_col = cfg["species_col"]
  flag_col   = cfg["flag_col"]
  abundance_col= cfg.get("abundance_col")
  score_col  = cfg.get("score_col")

  amr_cols = cfg["amr_cols"]
  col_drug = amr_cols["drug_class"]
  col_gene = amr_cols["amr_gene"]
  col_abx = amr_cols["antibiotics"]
  col_mech = amr_cols["mechanism"]

  # Validate required columns
  for col in [sample_col, species_col]:
    if col not in df.columns:
      die(f"Column '{col}' not found in input CSV.")

  if flag_col not in df.columns:
    # If missing, treat any row that has ANY amr risk column as AMR
    print(f"[warn] Flag column '{flag_col}' not found; computing from risk columns.", file=sys.stderr)
    risk_exists = pd.Series(False, index=df.index)
    for c in [col_drug, col_gene, col_abx, col_mech]:
      if c in df.columns:
        risk_exists = risk_exists | (df[c].astype(str).str.strip() != "")
    df["__amr_any__"] = risk_exists
    flag_col = "__amr_any__"

  # Prepare abundance if present
  if abundance_col and abundance_col in df.columns:
    df["_abund_"] = to_float_series(df[abundance_col])
  else:
    df["_abund_"] = 1.0 # equal weight if no abundance provided
    abundance_col = None # for summaries

  # Make sure risk columns exist (even if empty)
  for c in [col_drug, col_gene, col_abx, col_mech]:
    if c not in df.columns:
      df[c] = ""

  # ---------- Detailed taxa table (AMR-flagged rows only) ----------
  taxa_amr = df[df[flag_col] == True].copy()

  # ---------- Build exploded tables ----------
  # Explode genes and drug classes (presence matrices later)
  def explode_multi(df_in: pd.DataFrame, colname: str) -> pd.DataFrame:
    tmp = df_in[[sample_col, colname, "_abund_", species_col]].copy()
    tmp[colname] = tmp[colname].apply(split_multi)
    tmp = tmp.explode(colname)
    tmp = tmp[tmp[colname].notna() & (tmp[colname] != "")]
    return tmp

  genes_exp = explode_multi(taxa_amr, col_gene)
  drugs_exp = explode_multi(taxa_amr, col_drug)

  # ---------- Per-sample counts ----------
  # Total taxa detected (distinct species in sample)
  taxa_total = df.groupby(sample_col)[species_col].nunique().rename("taxa_detected")

  # AMR-linked taxa (distinct species with any AMR flag)
  taxa_amr_counts = taxa_amr.groupby(sample_col)[species_col].nunique().rename("amr_linked_taxa")

  # Total AMR hits (row-level, could be > taxa due to multiple rows per species)
  amr_hits = taxa_amr.groupby(sample_col).size().rename("amr_hits")

  # Unique AMR genes per sample
  if not genes_exp.empty:
    genes_unique_counts = genes_exp.groupby(sample_col)[col_gene].nunique().rename("unique_amr_genes")
  else:
    genes_unique_counts = pd.Series(0, index=taxa_total.index, name="unique_amr_genes")

  # Unique drug classes per sample
  if not drugs_exp.empty:
    drugs_unique_counts = drugs_exp.groupby(sample_col)[col_drug].nunique().rename("unique_drug_classes")
  else:
    drugs_unique_counts = pd.Series(0, index=taxa_total.index, name="unique_drug_classes")

  # Fraction of abundance in AMR-linked taxa
  abund_total = df.groupby(sample_col)["_abund_"].sum().rename("_abund_total")
  abund_amr  = taxa_amr.groupby(sample_col)["_abund_"].sum().rename("_abund_amr")
  abund_frac = (abund_amr / abund_total).fillna(0.0).rename("amr_abundance_fraction")

  # Shannon diversity over AMR genes (by abundance sum per gene)
  if not genes_exp.empty:
    gene_abund = genes_exp.groupby([sample_col, col_gene])["_abund_"].sum().reset_index()
    shannon_by_sample = (
      gene_abund.groupby(sample_col)["_abund_"]
      .apply(lambda s: shannon_index(list(s.values)))
      .rename("amr_gene_shannon")
    )
  else:
    shannon_by_sample = pd.Series(0.0, index=taxa_total.index, name="amr_gene_shannon")

  # Compile sample summary
  sample_summary = pd.concat([
    taxa_total,
    taxa_amr_counts.reindex(taxa_total.index).fillna(0).astype(int),
    amr_hits.reindex(taxa_total.index).fillna(0).astype(int),
    genes_unique_counts.reindex(taxa_total.index).fillna(0).astype(int),
    drugs_unique_counts.reindex(taxa_total.index).fillna(0).astype(int),
    abund_frac.reindex(taxa_total.index).fillna(0.0),
    shannon_by_sample.reindex(taxa_total.index).fillna(0.0)
  ], axis=1).reset_index()

  # ---------- Presence matrices ----------
  # Binary presence (>=1) per sample x drug class / AMR gene
  if not drugs_exp.empty:
    drug_presence = (drugs_exp
      .assign(val=1)
      .pivot_table(index=sample_col, columns=col_drug, values="val", aggfunc="max", fill_value=0)
      .sort_index(axis=1))
  else:
    drug_presence = pd.DataFrame(index=sorted(df[sample_col].unique()))

  if not genes_exp.empty:
    gene_presence = (genes_exp
      .assign(val=1)
      .pivot_table(index=sample_col, columns=col_gene, values="val", aggfunc="max", fill_value=0)
      .sort_index(axis=1))
  else:
    gene_presence = pd.DataFrame(index=sorted(df[sample_col].unique()))

  # ---------- Weighted summaries ----------
  # Abundance-weighted contribution per drug class
  if not drugs_exp.empty:
    drug_weighted = (drugs_exp
      .groupby([sample_col, col_drug])["_abund_"].sum()
      .reset_index()
      .pivot(index=sample_col, columns=col_drug, values="_abund_")
      .fillna(0.0)
      .sort_index(axis=1))
  else:
    drug_weighted = pd.DataFrame(index=sorted(df[sample_col].unique()))

  # Detailed taxa AMR table (helpful for reporting)
  taxa_cols = [sample_col, species_col, "_abund_", col_gene, col_drug, col_abx, col_mech]
  taxa_cols = [c for c in taxa_cols if c in taxa_amr.columns]
  taxa_amr_out = taxa_amr[taxa_cols].copy()
  if "_abund_" in taxa_amr_out.columns:
    if abundance_col is None:
      taxa_amr_out.rename(columns={"_abund_":"weight"}, inplace=True)
    else:
      taxa_amr_out.rename(columns={"_abund_": abundance_col}, inplace=True)

  return {
    "sample_summary": sample_summary,
    "sample_drugclass_presence": drug_presence.reset_index(),
    "sample_gene_presence": gene_presence.reset_index(),
    "sample_drugclass_weighted": drug_weighted.reset_index(),
    "sample_taxa_amr": taxa_amr_out.reset_index(drop=True)
  }

# ---------------------------- Main ---------------------------- #

def main():
  ap = argparse.ArgumentParser(description="Per-sample AMR statistics from merged 16S+AMR CSV using a JSON config.")
  ap.add_argument("--config", required=True, help="Path to config.json containing a 'amr_stats' section.")
  args = ap.parse_args()

  cfg = load_cfg(args.config)
  ensure_dir(cfg["out_dir"])

  # Load input
  try:
    df = pd.read_csv(cfg["input"])
  except Exception as e:
    die(f"Failed to read input CSV '{cfg['input']}': {e}")

  outputs = compute_stats(df, cfg)

  # Write outputs
  paths = {}
  for name, table in outputs.items():
    out_path = os.path.join(cfg["out_dir"], f"{name}.csv")
    table.to_csv(out_path, index=False)
    paths[name] = out_path

  # Console summary
  print("[OK] Wrote outputs:")
  for k, p in paths.items():
    print(f" - {k}: {p}")

if __name__ == "__main__":
  main()