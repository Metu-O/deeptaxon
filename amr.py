#!/usr/bin/env python3
import argparse, json, sys
import pandas as pd
from typing import Dict, List

def clean_tax_species(raw):
  """
  Extract species name from values like 's__Escherichia_coli' or pass-through plain names.
  Returns lower-cased 'genus species' (no underscores) or None if unclassified/empty.
  """
  if not isinstance(raw, str):
    return None
  val = raw.strip()
  if val.startswith("s__"):
    val = val[3:]
  if not val or val.lower() in {"", "unclassified", "unidentified", "na", "none"}:
    return None
  return val.replace("_", " ").strip().lower()

def norm_taxon_name(raw):
  """
  Normalize a taxon string from AMR tables (e.g., 'Escherichia coli' or variants).
  Returns lower-cased 'genus species' with spaces, underscores removed.
  """
  if not isinstance(raw, str):
    return None
  s = raw.strip().replace("_", " ")
  # keep only first two words if longer strings appear (genus species)
  parts = [p for p in s.split() if p]
  if len(parts) >= 2:
    s = f"{parts[0]} {parts[1]}"
  return s.lower() if s else None

def load_cfg(path: str) -> Dict:
  try:
    with open(path, "r") as f:
      cfg = json.load(f)
  except Exception as e:
    print(f"[error] Failed to read config: {e}", file=sys.stderr)
    sys.exit(1)

  if "amr" not in cfg or not isinstance(cfg["amr"], dict):
    print("[error] config.json must contain an 'amr' object", file=sys.stderr)
    sys.exit(1)

  amr = cfg["amr"]

  required = ["predictions", "species_col", "out", "amr_csvs"]
  for k in required:
    if k not in amr:
      print(f"[error] Missing required setting 'amr.{k}' in config.json", file=sys.stderr)
      sys.exit(1)

  if not isinstance(amr["amr_csvs"], list) or not amr["amr_csvs"]:
    print("[error] 'amr.amr_csvs' must be a non-empty list of CSV paths.", file=sys.stderr)
    sys.exit(1)

  # Optional keys (defaults)
  amr.setdefault("score_col", None)
  amr.setdefault("conf", 0.0)
  amr.setdefault("only_flagged_rows", False)

  # AMR CSV column mapping defaults
  amr.setdefault("amr_cols", {})
  amr["amr_cols"].setdefault("taxon", "Taxon")
  amr["amr_cols"].setdefault("risk_cols", ["Drug_Class", "AMR_Gene", "Antibiotics", "Resistance_Mechanism"])

  return amr

def read_and_aggregate_amr(amr_csvs: List[str], taxon_col: str, risk_cols: List[str]) -> pd.DataFrame:
  """
  Read multiple AMR CSVs, normalize taxon names, aggregate unique risk values per species.
  Returns a DataFrame keyed by 'species_norm' with aggregated risk columns and an 'AMR_any' boolean.
  """
  frames = []
  for p in amr_csvs:
    try:
      df = pd.read_csv(p)
    except Exception as e:
      print(f"[error] Failed to read AMR CSV '{p}': {e}", file=sys.stderr)
      sys.exit(1)

    if taxon_col not in df.columns:
      print(f"[error] AMR CSV '{p}' missing required taxon column '{taxon_col}'", file=sys.stderr)
      sys.exit(1)

    # Keep only columns we need (if missing, fill empty)
    cols_present = [c for c in risk_cols if c in df.columns]
    for c in risk_cols:
      if c not in df.columns:
        df[c] = ""

    keep_cols = [taxon_col] + risk_cols
    df = df[keep_cols].copy()

    # Normalize taxon to 'genus species' lower-case
    df["species_norm"] = df[taxon_col].apply(norm_taxon_name)
    df = df[df["species_norm"].notna() & (df["species_norm"] != "")]
    frames.append(df)

  if not frames:
    return pd.DataFrame(columns=["species_norm"] + risk_cols + ["AMR_any"]).set_index("species_norm")

  amr_all = pd.concat(frames, ignore_index=True)

  # Aggregate unique non-empty values per species_norm for each risk column
  def agg_unique(series: pd.Series) -> str:
    vals = sorted({str(x).strip() for x in series if str(x).strip()})
    return "; ".join(vals)

  grouped = amr_all.groupby("species_norm", as_index=True)
  out = pd.DataFrame(index=grouped.size().index)

  for rc in risk_cols:
    out[rc] = grouped[rc].apply(agg_unique)

  # Flag if any risk column has content
  out["AMR_any"] = out[risk_cols].apply(lambda r: any(bool(str(x).strip()) for x in r), axis=1)

  return out

def main():
  ap = argparse.ArgumentParser(description="Join 16S predictions with AMR risk from one or many AMR CSVs.")
  ap.add_argument("--config", required=True, help="Path to config.json (with 'amr' section).")
  args = ap.parse_args()

  amr_cfg = load_cfg(args.config)

  # Load predictions
  try:
    pred = pd.read_csv(amr_cfg["predictions"])
  except Exception as e:
    print(f"[error] Failed to read predictions CSV '{amr_cfg['predictions']}': {e}", file=sys.stderr)
    sys.exit(1)

  if amr_cfg["species_col"] not in pred.columns:
    print(f"[error] Species column '{amr_cfg['species_col']}' not found in predictions", file=sys.stderr)
    sys.exit(1)

  # Normalize species in predictions
  pred = pred.copy()
  pred["species_norm"] = pred[amr_cfg["species_col"]].apply(clean_tax_species)

  # Build AMR map from multiple CSVs
  taxon_col = amr_cfg["amr_cols"]["taxon"]
  risk_cols = amr_cfg["amr_cols"]["risk_cols"]

  amr_map = read_and_aggregate_amr(amr_cfg["amr_csvs"], taxon_col, risk_cols)

  # Left-join predictions with AMR info on normalized species
  merged = pred.merge(amr_map, how="left", left_on="species_norm", right_index=True)

  # If no risk columns existed in AMR, ensure they exist for downstream logic
  for c in risk_cols:
    if c not in merged.columns:
      merged[c] = ""

  # Compute flagged
  has_any_amr = merged["AMR_any"].fillna(False)

  if amr_cfg["score_col"] and amr_cfg["score_col"] in merged.columns:
    scores = pd.to_numeric(merged[amr_cfg["score_col"]], errors="coerce")
    merged["amr_flagged"] = (scores >= float(amr_cfg["conf"])) & has_any_amr
  else:
    merged["amr_flagged"] = has_any_amr

  out_df = merged[merged["amr_flagged"]].copy() if amr_cfg["only_flagged_rows"] else merged
  out_df.to_csv(amr_cfg["out"], index=False)

  hits = int(merged["amr_flagged"].sum())
  total = len(merged)
  print(f"[OK] Wrote {amr_cfg['out']} | Flagged {hits}/{total} rows as AMR-linked")

if __name__ == "__main__":
  main()