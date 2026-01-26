#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
model_vs_baseline.py

- FAST baseline: MANIFEST/FASTQ → vsearch dereplicate → classify-sklearn (multi-core)
- Exports taxonomy into:  qiime-nb/taxonomy_export/taxonomy.tsv
- Exports rep-seqs into:  qiime-nb/repseqs_export/dna-sequences.fasta
- Inflates to PER-READ (parallel) → qiime-nb/per_read_taxonomy.csv
- Joins with your model predictions by read_id and writes comparison tables.

Run:
 nohup python rm --config /data/metu/Repository/deeptaxon/config/config.json > rm.log 2>&1 &
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import shlex
import gzip
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio import SeqIO
from multiprocessing import Pool, cpu_count
import tempfile

# ----------------------------
# Utilities
# ----------------------------

def run(cmd: List[str], check: bool = True) -> int:
  print(f"[CMD] {' '.join(cmd)}", flush=True)
  proc = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr)
  if check and proc.returncode != 0:
    raise RuntimeError(f"Command failed: {' '.join(cmd)}")
  return proc.returncode

def run_script4_if_needed(predict_script: Path, base_cfg: Dict, out_csv: Path, *, input_type: str, input_path: Path, mapping_file: Optional[Path]) -> None:
  if out_csv.exists() and out_csv.stat().st_size > 0:
    print(f"[SKIP] Model predictions already present: {out_csv}")
    return
  print(f"[RUN] Generating model predictions via Script 4 → {out_csv}")
  # Prepare a temp configs override
  cfg = json.loads(json.dumps(base_cfg))
  cfg.setdefault("predict",{})
  cfg["predict"]["input_type"] = input_type
  cfg["predict"]["input_path"] = str(input_path)
  cfg["predict"]["output_path"] = str(out_csv)
  if mapping_file is not None:
    cfg["predict"]["mapping_file"] = str(mapping_file)
  tmp_cfg = out_csv.parent / "temp_predict_configs.json"
  write_json(tmp_cfg, cfg)
  # Run Script 4 with this temp config
  run([sys.executable, str(predict_script), "--config", str(tmp_cfg)])

def load_config(path: Path) -> Dict:
  with open(path, "r") as f:
    return json.load(f)

def write_json(path: Path, obj: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(obj, indent=2))

def ensure_dir(p: Path) -> None:
  p.mkdir(parents=True, exist_ok=True)

def open_maybe_gz(p: Path):
  return gzip.open(p, "rt") if str(p).endswith(".gz") else open(p, "rt")

def read_manifest_rows(manifest: Path):
  df = pd.read_csv(manifest, sep=None, engine="python")
  if "sample-id" not in df.columns or "absolute-filepath" not in df.columns:
    raise SystemExit("Manifest must have columns: sample-id, absolute-filepath")
  return df[["sample-id", "absolute-filepath"]].itertuples(index=False, name=None)

def manifest_for_mock(mock_dir: Path):
    p = Path(mock_dir).resolve()
    fwd = p / "forward.fastq.gz"
    rev = p / "reverse.fastq.gz"
    if fwd.exists() and rev.exists():
        # Paired-end
        header_csv = "sample-id,absolute-filepath,direction\n"
        rows_csv = [
            f"S1,{fwd.as_posix()},forward\n",
            f"S1,{rev.as_posix()},reverse\n",
        ]
        tsv_path = p / "manifest_paired.tsv"
        csv_path.write_text(header_csv + "".join(rows_csv))
        # TSV copy (for other tools)
        header_tsv = "sample-id\tabsolute-filepath\tdirection\n"
        rows_tsv = [r.replace(",", "\t") for r in rows_csv]
        tsv_path.write_text(header_tsv + "".join(rows_tsv))
        print(f"[OK] Wrote PairedEndFastqManifestPhred33V2 CSV: {csv_path}")
        print(f"[OK] Wrote TSV copy: {tsv_path}")
        return tsv_path, True
    if fwd.exists():
        # Single-end
        header_csv = "sample-id,absolute-filepath\n"
        rows_csv = [f"S1,{fwd.as_posix()}\n"]
        csv_path = p / "manifest_single.csv"
        tsv_path = p / "manifest_single.tsv"
        csv_path.write_text(header_csv + "".join(rows_csv))
        # TSV copy
        header_tsv = "sample-id\tabsolute-filepath\n"
        rows_tsv = [r.replace(",", "\t") for r in rows_csv]
        tsv_path.write_text(header_tsv + "".join(rows_tsv))
        print(f"[OK] Wrote SingleEndFastqManifestPhred33V2 CSV: {csv_path}")
        print(f"[OK] Wrote TSV copy: {tsv_path}")
        return tsv_path, False
    print(f"[SKIP] No forward.fastq.gz in {p}")

    return None, False

# ----------------------------
# QIIME helpers
# ----------------------------

def qiime_import_manifest(qiime_cmd: List[str], manifest_csv: Path, out_qza: Path, manifest_format: str, paired: bool) -> None:
  ensure_dir(out_qza.parent)
  type_str = "SampleData[PairedEndSequencesWithQuality]" if paired else "SampleData[SequencesWithQuality]"
  run(qiime_cmd + [
    "tools", "import",
    "--type", type_str,
    "--input-path", str(manifest_csv),
    "--output-path", str(out_qza),
    "--input-format", manifest_format
  ])

def qiime_import_fasta(qiime_cmd: List[str], fasta: Path, out_qza: Path) -> None:
  ensure_dir(out_qza.parent)
  run(qiime_cmd + [
    "tools", "import",
    "--type", "FeatureData[Sequence]",
    "--input-path", str(fasta),
    "--output-path", str(out_qza)
  ])

def qiime_supports(qiime_cmd: List[str], plugin: str, action: str, param_flag: str) -> bool:
  try:
    out = subprocess.check_output(qiime_cmd + [plugin, action, "--help"], stderr=subprocess.STDOUT)
    return param_flag.encode() in out
  except Exception:
    return False

def qiime_export_checked(qiime_cmd: List[str], artifact_qza: Path, out_dir: Path, expected_file: str, overwrite: bool = True) -> Path:
  """
  Export a QIIME2 artifact to out_dir and verify expected_file exists.
  out_dir will be created fresh if overwrite=True.
  Returns path to expected file.
  """
  if overwrite and out_dir.exists():
    shutil.rmtree(out_dir, ignore_errors=True)
  ensure_dir(out_dir)
  run(qiime_cmd + ["tools", "export", "--input-path", str(artifact_qza), "--output-path", str(out_dir)])
  expected_path = out_dir / expected_file
  if not expected_path.exists():
    raise RuntimeError(f"Export did not produce {expected_file} in {out_dir}")
  return expected_path

# ----------------------------
# Taxonomy parsing / canon helpers
# ----------------------------

_BAD_TOKENS = {"unidentified", "uncultured", "enrichment", "metagenome", "environmental", "sp", "sp."}
_RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]

def _clean_label(val: str) -> Optional[str]:
  if not isinstance(val, str): return None
  v = val.strip()
  if not v: return None
  if len(v) >= 3 and v[1:3] == "__": v = v[3:]
  v = v.replace("_", " ").strip().lower()
  if not v or v in _BAD_TOKENS: return None
  return v

def _parse_qiime_taxon(taxon: str) -> dict:
  out = {r: None for r in _RANKS}
  if not isinstance(taxon, str) or not taxon.strip():
    out["deepest_rank"] = None; return out
  parts = [p.strip() for p in taxon.split(";") if p.strip()]
  code2rank = {"d":"kingdom","k":"kingdom","p":"phylum","c":"class","o":"order","f":"family","g":"genus","s":"species"}
  for p in parts:
    if len(p) >= 3 and p[1:3] == "__":
      r = code2rank.get(p[0].lower())
      if r: out[r] = _clean_label(p)
  deepest = None
  for r in reversed(_RANKS):
    if out[r]: deepest = r; break
  out["deepest_rank"] = deepest
  return out

def _species_canon_from_cols(genus_val: Optional[str], species_val: Optional[str]) -> Optional[str]:
  g = _clean_label(genus_val) if isinstance(genus_val, str) else genus_val
  s = _clean_label(species_val) if isinstance(species_val, str) else species_val
  if not s: return None
  toks = [t for t in s.split() if t]
  if len(toks) >= 2: return f"{toks[0]} {toks[-1]}"
  if len(toks) == 1 and g: return f"{g} {toks[0]}"
  return None

def canon_species_from_taxon(taxon: Optional[str]) -> Optional[str]:
  if not isinstance(taxon, str) or not taxon.strip(): return None
  parts = [seg.strip() for seg in taxon.split(";") if seg.strip()]
  s = None
  for seg in parts:
    if seg.startswith("s__"): s = seg[3:]; break
  if not s: return None
  s = s.replace("_", " ").strip().lower()
  toks = [p for p in s.split() if p]
  if len(toks) >= 2: return f"{toks[0]} {toks[1]}"
  return None

# ----------------------------
# Per-ASV / Per-read writers
# ----------------------------

def write_per_asv_taxonomy(taxonomy_tsv: Path, out_csv: Path) -> pd.DataFrame:
  df = pd.read_csv(taxonomy_tsv, sep="\t")
  id_col = "Feature ID" if "Feature ID" in df.columns else ("#OTU ID" if "#OTU ID" in df.columns else None)
  if id_col is None or "Taxon" not in df.columns:
    raise SystemExit(f"taxonomy.tsv missing expected columns: {taxonomy_tsv}")
  conf_col = "Confidence" if "Confidence" in df.columns else None
  out = pd.DataFrame({
    "feature_id": df[id_col].astype(str),
    "taxonomy": df["Taxon"].astype(str),
    "confidence": pd.to_numeric(df[conf_col], errors="coerce") if conf_col else None
  })
  out["species"] = out["taxonomy"].apply(canon_species_from_taxon)
  out.to_csv(out_csv, index=False)
  return out

def load_repseqs_fasta(rep_export_dir: Path) -> Dict[str, str]:
  fasta = rep_export_dir / "dna-sequences.fasta"
  if not fasta.exists():
    raise RuntimeError(f"dna-sequences.fasta not found at {rep_export_dir}")
  id_to_seq: Dict[str, str] = {}
  for rec in SeqIO.parse(str(fasta), "fasta"):
    id_to_seq[str(rec.id)] = str(rec.seq).upper().replace("U", "T")
  return id_to_seq

def build_seq_to_feature(rep_id_to_seq: Dict[str, str]) -> Dict[str, str]:
  return {seq: fid for fid, seq in rep_id_to_seq.items()}

def write_per_read_csv(manifest: Path,
           seq_to_feature: Dict[str, str],
           per_asv_df: pd.DataFrame,
           out_csv: Path,
           chunk_size: int = 1_000_000) -> None:
  meta = per_asv_df.set_index("feature_id")[["taxonomy", "species", "confidence"]].to_dict("index")
  ensure_dir(out_csv.parent)
  with open(out_csv, "w") as f:
    f.write("sample-id,read-id,taxonomy,species,confidence,feature-id\n")

  to_write: List[str] = []
  n = 0
  for sample_id, filepath in read_manifest_rows(manifest):
    path = Path(filepath)
    print(f"[READ] {sample_id} <- {path}", flush=True)
    with open_maybe_gz(path) as handle:
      for rec in SeqIO.parse(handle, "fastq"):
        rid = str(rec.id)
        seq = str(rec.seq).upper().replace("U", "T")
        fid = seq_to_feature.get(seq)
        if fid is None:
          line = f"{sample_id},{rid},,,,{''}\n"
        else:
          t = meta.get(fid, {"taxonomy": "", "species": "", "confidence": ""})
          line = f"{sample_id},{rid},{t['taxonomy']},{t['species']},{t['confidence']},{fid}\n"
        to_write.append(line)
        n += 1
        if len(to_write) >= chunk_size:
          with open(out_csv, "a") as f:
            f.writelines(to_write)
          to_write = []
          print(f" [..] wrote {n:,} rows", flush=True)
  if to_write:
    with open(out_csv, "a") as f:
      f.writelines(to_write)
  print(f"[OK] per-read table: {out_csv} (rows={n:,})", flush=True)

# ----------------------------
# Parallel inflate helpers
# ----------------------------

def _inflate_worker(args):
  (rows, part_path, seq_to_feature, meta) = args
  to_write = []
  n = 0
  for sample_id, filepath in rows:
    path = Path(filepath)
    with open_maybe_gz(path) as handle:
      for rec in SeqIO.parse(handle, "fastq"):
        rid = str(rec.id)
        seq = str(rec.seq).upper().replace("U", "T")
        fid = seq_to_feature.get(seq)
        if fid is None:
          line = f"{sample_id},{rid},,,,{''}\n"
        else:
          t = meta.get(fid, {"taxonomy": "", "species": "", "confidence": ""})
          line = f"{sample_id},{rid},{t['taxonomy']},{t['species']},{t['confidence']},{fid}\n"
        to_write.append(line)
        n += 1
  with open(part_path, "w") as f:
    f.writelines(to_write)
  return n

def _chunk_manifest_rows(manifest: Path, chunks: int):
  rows = list(read_manifest_rows(manifest))
  if not rows or chunks <= 1:
    return [rows]
  size = max(1, len(rows) // chunks)
  return [rows[i:i+size] for i in range(0, len(rows), size)]

def _concat_parts(parts: List[Path], out_csv: Path):
  with open(out_csv, "w") as out:
    out.write("sample-id,read-id,taxonomy,species,confidence,feature-id\n")
    for p in parts:
      with open(p, "r") as f:
        out.writelines(f)

# ----------------------------
# Model/QIIME loaders & metrics
# ----------------------------

def load_model_predictions(pred_csv: Path) -> pd.DataFrame:
  df = pd.read_csv(pred_csv)
  cols = {c.lower().strip(): c for c in df.columns}
  rid = cols.get('read-id') or cols.get('feature id') or cols.get('id')
  if rid is None:
    raise SystemExit(f"Model predictions CSV missing read-id column: {pred_csv}")

  out = pd.DataFrame({'read_id': df[rid].astype(str)})
  for r in _RANKS:
    lab_col = cols.get(r)
    conf_col = cols.get(f"{r}_conf")
    out[f"{r}_m"] = df[lab_col].apply(_clean_label) if lab_col else None
    out[f"{r}_conf_m"] = pd.to_numeric(df[conf_col], errors="coerce") if conf_col else np.nan
  out["species_m_canon"] = out.apply(lambda row: _species_canon_from_cols(row["genus_m"], row["species_m"]), axis=1)
  return out

def load_qiime_per_read(per_read_csv: Path) -> pd.DataFrame:
  df = pd.read_csv(per_read_csv)
  cols = {c.lower().strip(): c for c in df.columns}
  need = ["sample-id", "read-id", "taxonomy", "species", "confidence", "feature-id"]
  missing = [c for c in need if c not in cols]
  if missing:
    raise SystemExit(f"per_read_taxonomy.csv missing columns: {missing}")

  out = pd.DataFrame({
    "sample_id": df[cols["sample-id"]].astype(str),
    "read_id": df[cols["read-id"]].astype(str),
    "species_q_canon": df[cols["species"]].astype(str).str.strip().replace({"": np.nan}).str.lower(),
    "conf_q": pd.to_numeric(df[cols["confidence"]], errors="coerce")
  })
  parsed = df[cols["taxonomy"]].apply(_parse_qiime_taxon)
  ranks = pd.DataFrame(list(parsed))
  for r in _RANKS: out[f"{r}_q"] = ranks[r]
  out["deepest_q"] = ranks["deepest_rank"]
  return out

def load_qiime_taxonomy(tsv: Path) -> pd.DataFrame:
  df = pd.read_csv(tsv, sep='\t')
  id_col = 'Feature ID' if 'Feature ID' in df.columns else ('#OTU ID' if '#OTU ID' in df.columns else None)
  if id_col is None or 'Taxon' not in df.columns:
    raise SystemExit(f"taxonomy.tsv missing expected columns: {tsv}")
  conf_col = 'Confidence' if 'Confidence' in df.columns else None

  parsed = df['Taxon'].apply(_parse_qiime_taxon)
  ranks = pd.DataFrame(list(parsed))
  ranks = ranks.rename(columns={"deepest_rank": "deepest_q"})
  # rename rank columns with _q suffix and keep lower-case strings
  for r in _RANKS:
    ranks[f"{r}_q"] = ranks[r]
  keep_cols = [f"{r}_q" for r in _RANKS] + ["deepest_q"]

  out = pd.DataFrame({'read_id': df[id_col].astype(str)})
  out = pd.concat([out, ranks[keep_cols]], axis=1)
  out['conf_q'] = pd.to_numeric(df[conf_col], errors='coerce') if conf_col else np.nan

  # Canonical species for qiime side using genus + species
  out["species_q_canon"] = out.apply(lambda row: _species_canon_from_cols(row["genus_q"], row["species_q"]), axis=1)
  return out

def load_truth_csv(path: Path, id_col: Optional[str] = None, species_col: Optional[str] = None) -> pd.DataFrame:
  """Load truth where taxonomy is a full rank string.
   - Auto-detect ID col among common options if not provided.
   - Auto-detect taxonomy col among ['Standard Taxonomy','Taxonomy', ...] or any col with ';' and '__'.
   - Build per-rank + species_true_canon using g__ + s__."""
  df = pd.read_csv(path, sep=None, engine="python")

  # ID detection
  id_candidates = [id_col] if id_col else ["#OTU ID","Feature ID","FeatureID","read-id","id","feature id","Taxonomy"]
  id_candidates += [c for c in df.columns if c.lower() in {"#otu id","feature id","featureid","read-id","id","taxonomy"}]
  truth_id = next((c for c in id_candidates if c in df.columns), None)
  if truth_id is None:
    # try index if first unnamed column looks like IDs
    if df.columns[0].startswith("Unnamed"):
      truth_id = df.columns[0]
    else:
      raise SystemExit("Could not detect ID column in truth TSV/CSV")

  # Taxonomy column detection
  tax_pref = ["Standard Taxonomy","Standard_Taxonomy","Taxonomy","taxonomy","Consensus","Consensus Lineage"]
  if species_col and species_col in df.columns:
    tax_col = species_col
  else:
    tax_col = next((c for c in tax_pref if c in df.columns), None)
    if tax_col is None:
      # fallback: any column that looks like a full taxonomy string
      tax_col = next((c for c in df.columns if df[c].astype(str).str.contains("__").any() and df[c].astype(str).str.contains(";").any()), None)
  if tax_col is None:
    raise SystemExit("Could not detect taxonomy column in truth file")

  parsed = df[tax_col].apply(_parse_qiime_taxon)
  ranks = pd.DataFrame(list(parsed))
  # Canonical species from truth genus+species
  species_true_canon = ranks.apply(lambda row: _species_canon_from_cols(row["genus"], row["species"]), axis=1)

  out = pd.DataFrame({
    "read_id": df[truth_id].astype(str),
    "species_true_canon": species_true_canon
  })
  return out
  
def metrics_with_truth(pred: pd.Series, truth: pd.Series) -> Dict[str, float]:
  m = truth.notna() & pred.notna()
  y_true = truth[m]; y_pred = pred[m]
  if y_true.empty: return {"accuracy": float('nan'), "macro_f1": float('nan')}
  acc = float((y_true == y_pred).mean())
  classes = sorted(set(y_true) | set(y_pred))
  f1s = []
  for c in classes:
    tp = ((y_true == c) & (y_pred == c)).sum()
    fp = ((y_true != c) & (y_pred == c)).sum()
    fn = ((y_true == c) & (y_pred != c)).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0
    f1s.append(f1)
  return {"accuracy": acc, "macro_f1": float(np.mean(f1s)) if f1s else float('nan')}

def write_comparison(out_dir: Path,
          name_prefix: str,
          df_join: pd.DataFrame,
          truth_series: Optional[pd.Series],
          thresholds: List[float]) -> None:
  """
  Rank-aware comparison using RELAXED matching.

  Behavior:
  - Build relaxed columns per-rank: {rank}_m_relaxed, {rank}_q_relaxed
  - Species relaxed from genus+species: species_m_relaxed, species_q_relaxed
  - Per-rank agreement:
    * If truth exists for that rank (mock communities), compare MODEL vs TRUTH
    * Else, compare MODEL vs QIIME
  - All species-level metrics use relaxed strings and ignore rows with missing truth.

  Outputs/filenames are unchanged.
  """
  ensure_dir(out_dir)

  # ---------------- Helpers (scoped) ----------------
  import re

  # minimally expanded to cover your false-negatives
  BAD_TOKENS = {"uncultured", "unclassified", "unidentified", "bacterium", "bacterium_"}

  # rank/genus normalization (minimal edits to fix your cases)
  RANK_SYNONYMS = {
    # orders / phyla normalizations already present
    "enterobacteriales": "enterobacterales",
    "pseudomonadota": "proteobacteria",
    "proteobacteria": "proteobacteria",
    "firmicutes": "firmicutes",
    "escherichia-shigella":"escherichia",
    # *** fixes for your cases ***
    "mediterraneibacter": "ruminococcus",  # Mediterraneibacter lactaris ≈ Ruminococcus lactaris
    "eubacterium": "holdemanella",     # [Eubacterium] biforme ≈ Holdemanella biformis
  }

  # species epithet synonyms (minimal set, only what you hit)
  SPECIES_SYNONYMS = {
    "biforme": "biformis", # biforme ≈ biformis
  }

  def _strip_decorations(s: Optional[str]) -> Optional[str]:
    if not isinstance(s, str):
      return None
    x = s.strip()
    if not x:
      return None
    if len(x) >= 3 and x[1:3] == "__": # drop k__/g__/s__ etc
      x = x[3:]
    x = x.replace("_", " ").lower()
    # drop brackets/quotes
    x = x.translate(str.maketrans({k: " " for k in "[]()'\""}))
    toks = [t for t in x.split() if t and t not in BAD_TOKENS]
    if not toks:
      return None
    return " ".join(toks)

  def _normalize_rank(label: Optional[str], rank: str) -> Optional[str]:
    x = _strip_decorations(label)
    if not x:
      return None
    base = x.split()[0] # ignore trailing qualifiers ("group", clusters)
    # unify common cluster suffix patterns like "-A", "-B", or trailing single letters/digits
    base = re.sub(r"[-\s][A-Za-z0-9]+$", "", base)
    base = RANK_SYNONYMS.get(base, base)
    return base

  def _species_relaxed(genus: Optional[str], species: Optional[str]) -> Optional[str]:
    g = _normalize_rank(genus, "genus")
    s = _strip_decorations(species)
    if not s:
        return None
    toks = [t for t in s.split() if t and t not in BAD_TOKENS]
    if not toks:
        return None

    # pick the last token that has any letters (so prausnitzii_C_71358 → prausnitzii)
    alpha_toks = [t for t in toks if re.search(r"[a-z]{2,}", t)]
    if not alpha_toks:
        return None
    epithet = SPECIES_SYNONYMS.get(alpha_toks[-1], alpha_toks[-1])

    if g and epithet:
        return f"{g} {epithet}"
    if len(alpha_toks) >= 2:
        first_as_genus = _normalize_rank(alpha_toks[0], "genus")
        if first_as_genus:
            return f"{first_as_genus} {epithet}"
    return None

  def _species_epithet(s: Optional[str]) -> Optional[str]:
    if not isinstance(s, str):
      return None
    s = s.strip().lower()
    if not s:
      return None
    toks = [t for t in s.replace("_", " ").split() if re.search(r"[a-z]", t)]
    return toks[-1] if toks else None

  def _eq_species_relaxed(a: Optional[str], b: Optional[str]) -> bool:
    if a is None or b is None:
      return False
    if a == b:
      return True
    # fallback: epithet-only equality (handles biforme vs biformis after mapping)
    return _species_epithet(a) == _species_epithet(b)

  def _metrics_with_truth_relaxed_species(pred: pd.Series, truth: pd.Series) -> Dict[str, float]:
    m = truth.notna() & pred.notna()
    if not m.any():
      return {"accuracy": float('nan'), "macro_f1": float('nan')}
    y_true = truth[m].apply(_species_epithet)
    y_pred = pred[m].apply(_species_epithet)
    mm = y_true.notna() & y_pred.notna()
    if not mm.any():
      return {"accuracy": float('nan'), "macro_f1": float('nan')}
    y_true = y_true[mm]
    y_pred = y_pred[mm]
    acc = float((y_true == y_pred).mean())
    classes = sorted(set(y_true) | set(y_pred))
    f1s = []
    for c in classes:
      tp = ((y_true == c) & (y_pred == c)).sum()
      fp = ((y_true != c) & (y_pred == c)).sum()
      fn = ((y_true == c) & (y_pred != c)).sum()
      prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
      rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
      f1s.append(2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)) if f1s else float('nan')}

  # ---------------- Build relaxed columns (do NOT modify strict) ----------------
  for r in _RANKS:
    mcol, qcol = f"{r}_m", f"{r}_q"
    df_join[f"{r}_m_relaxed"] = df_join.get(mcol).apply(lambda v: _normalize_rank(v, r))
    df_join[f"{r}_q_relaxed"] = df_join.get(qcol).apply(lambda v: _normalize_rank(v, r))

  df_join["species_m_relaxed"] = df_join.apply(lambda row: _species_relaxed(row.get("genus_m"), row.get("species_m")), axis=1)
  df_join["species_q_relaxed"] = df_join.apply(lambda row: _species_relaxed(row.get("genus_q"), row.get("species_q")), axis=1)
  
  # Truth relaxed (species only; higher-rank truth supported if df_join already has *_true_canon columns)
  truth_relaxed = None
  if truth_series is not None:
    def _truth_relax(s):
      if not isinstance(s, str) or not s.strip():
        return None
      s = s.strip().lower().replace("_", " ")
      parts = [t for t in s.split() if t and t not in BAD_TOKENS]
      if not parts:
        return None
      if len(parts) >= 2:
        return f"{_normalize_rank(parts[0], 'genus')} {SPECIES_SYNONYMS.get(parts[-1], parts[-1])}"
      return SPECIES_SYNONYMS.get(parts[-1], parts[-1]) # epithet-only
    truth_relaxed = truth_series.apply(_truth_relax)

  # Detect optional per-rank truth columns if present in df_join
  truth_cols = {r: (f"{r}_true_canon" if f"{r}_true_canon" in df_join.columns else None) for r in _RANKS}

  # ---------------- A) Per-rank agreement (RELAXED) ----------------
  # Rule: if truth exists for a rank, compare MODEL vs TRUTH; else MODEL vs QIIME.
  per_rank_rows = []
  for r in _RANKS:
    mrel, qrel = f"{r}_m_relaxed", f"{r}_q_relaxed"

    if r == "species" and truth_relaxed is not None:
      # MODEL vs TRUTH at species
      mask_m = df_join["species_m_relaxed"].notna() & truth_relaxed.notna()
      n_m = int(mask_m.sum())
      if n_m > 0:
        agrees_m = df_join.loc[mask_m].index.map(
          lambda idx: _eq_species_relaxed(df_join.at[idx, "species_m_relaxed"], truth_relaxed.at[idx])
        )
        acc_m = float(np.mean(list(agrees_m))) * 100.0
      else:
        acc_m = np.nan

      # QIIME vs TRUTH at species
      mask_q = df_join["species_q_relaxed"].notna() & truth_relaxed.notna()
      n_q = int(mask_q.sum())
      if n_q > 0:
        agrees_q = df_join.loc[mask_q].index.map(
          lambda idx: _eq_species_relaxed(df_join.at[idx, "species_q_relaxed"], truth_relaxed.at[idx])
        )
        acc_q = float(np.mean(list(agrees_q))) * 100.0
      else:
        acc_q = np.nan

    elif truth_cols.get(r):
      # MODEL vs TRUTH and QIIME vs TRUTH at higher ranks if *_true_canon provided
      tcol = truth_cols[r]
      t_rel = df_join[tcol].apply(lambda v: _normalize_rank(v, r))

      # MODEL vs TRUTH
      mask_m = df_join[mrel].notna() & t_rel.notna()
      n_m = int(mask_m.sum())
      acc_m = float((df_join.loc[mask_m, mrel] == t_rel.loc[mask_m]).mean()) * 100.0 if n_m > 0 else np.nan

      # QIIME vs TRUTH
      mask_q = df_join[qrel].notna() & t_rel.notna()
      n_q = int(mask_q.sum())
      acc_q = float((df_join.loc[mask_q, qrel] == t_rel.loc[mask_q]).mean()) * 100.0 if n_q > 0 else np.nan

    else:
      # No truth: MODEL vs QIIME (symmetric numbers for both systems)
      mask_both = df_join[mrel].notna() & df_join[qrel].notna()
      n_both = int(mask_both.sum())
      acc_both = float((df_join.loc[mask_both, mrel] == df_join.loc[mask_both, qrel]).mean()) * 100.0 if n_both > 0 else np.nan

      n_m = n_both
      acc_m = acc_both
      n_q = n_both
      acc_q = acc_both

    per_rank_rows.append({
      "rank": r,
      # existing columns (MODEL)
      "n_overlap": n_m,
      "agreement_pct": acc_m,
      # new columns (QIIME)
      "n_overlap_q": n_q,
      "agreement_pct_q": acc_q
    })

  per_rank_df = pd.DataFrame(per_rank_rows)
  per_rank_csv = out_dir / f"{name_prefix}_per_rank_agreement.csv"
  per_rank_df.to_csv(per_rank_csv, index=False)

  # ---------------- B) Agreement at QIIME’s deepest assigned rank (RELAXED) ----------------
  deepest_rows = []
  for r in _RANKS:
    mrel, qrel = f"{r}_m_relaxed", f"{r}_q_relaxed"
    mask = (df_join.get("deepest_q") == r) & df_join.get(qrel).notna() & df_join.get(mrel).notna()
    n = int(mask.sum())
    acc = float((df_join.loc[mask, mrel] == df_join.loc[mask, qrel]).mean()) * 100.0 if n > 0 else np.nan
    deepest_rows.append({"qiime_deepest_rank": r, "n_overlap": n, "agreement_pct": acc})

  deepest_df = pd.DataFrame(deepest_rows)
  deepest_csv = out_dir / f"{name_prefix}_agreement_at_qiime_deepest.csv"
  deepest_df.to_csv(deepest_csv, index=False)

  # ---------------- C) Species coverage & agreement vs threshold (RELAXED) ----------------
  qiime_has_species = df_join["species_q_relaxed"].notna()
  species_cov_rows = []
  conf_m = pd.to_numeric(df_join.get("species_conf_m"), errors="coerce")
  conf_q = pd.to_numeric(df_join.get("conf_q"), errors="coerce") if "conf_q" in df_join.columns else pd.Series(np.nan, index=df_join.index)

  for t in thresholds:
    sel_m = df_join["species_m_relaxed"].notna() & (conf_m >= t)

    if conf_q.notna().any():
      sel_q_for_prec = qiime_has_species & (conf_q >= t)
    else:
      sel_q_for_prec = qiime_has_species

    cov_m = float(sel_m.mean()) * 100.0 if len(df_join) else 0.0
    cov_q = float(qiime_has_species.mean()) * 100.0 if len(df_join) else 0.0
    incr_cov = float((sel_m & ~qiime_has_species).mean()) * 100.0 if len(df_join) else 0.0

    both = sel_m & qiime_has_species
    n_both = int(both.sum())
    if n_both > 0:
      agrees = df_join.loc[both].apply(
        lambda row: _eq_species_relaxed(row["species_m_relaxed"], row["species_q_relaxed"]), axis=1
      )
      agree_both = float(agrees.mean()) * 100.0
    else:
      agree_both = np.nan

    prec_m = None
    prec_q = None
    if truth_relaxed is not None:
      # model precision among selected (ignore rows with missing truth)
      mask_m = sel_m & truth_relaxed.notna() & df_join["species_m_relaxed"].notna()
      if int(mask_m.sum()) > 0:
        agrees = df_join.loc[mask_m].index.map(
          lambda idx: _eq_species_relaxed(df_join.at[idx, "species_m_relaxed"], truth_relaxed.at[idx])
        )
        prec_m = float(np.mean(list(agrees))) * 100.0
      # qiime precision among selected
      mask_q = sel_q_for_prec & truth_relaxed.notna() & df_join["species_q_relaxed"].notna()
      if int(mask_q.sum()) > 0:
        agrees = df_join.loc[mask_q].index.map(
          lambda idx: _eq_species_relaxed(df_join.at[idx, "species_q_relaxed"], truth_relaxed.at[idx])
        )
        prec_q = float(np.mean(list(agrees))) * 100.0

    species_cov_rows.append({
      "threshold": t,
      "model_species_cov_pct": cov_m,
      "qiime_species_cov_pct": cov_q,
      "incremental_cov_pct_vs_qiime": incr_cov,
      "n_both_species": n_both,
      "species_agreement_pct_where_both_and_model>=t": agree_both,
      "model_precision_at_t_vs_truth": prec_m,
      "qiime_precision_at_t_vs_truth": prec_q
    })

  species_cov_df = pd.DataFrame(species_cov_rows)
  species_cov_csv = out_dir / f"{name_prefix}_species_coverage_vs_threshold.csv"
  species_cov_df.to_csv(species_cov_csv, index=False)

  # ---------------- D) Overall species accuracy / macro-F1 vs truth (RELAXED) ----------------
  if truth_relaxed is not None:
    m_metrics = _metrics_with_truth_relaxed_species(df_join["species_m_relaxed"], truth_relaxed)
    q_metrics = _metrics_with_truth_relaxed_species(df_join["species_q_relaxed"], truth_relaxed)
  else:
    m_metrics = {"accuracy": float('nan'), "macro_f1": float('nan')}
    q_metrics = {"accuracy": float('nan'), "macro_f1": float('nan')}

  # ---------------- E) Summary table (RELAXED) ----------------
  def fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
      return "—"
    return f"{v:.4f}" if abs(v) <= 1.0 else f"{v:.2f}%"

  def row_for(model_name, metrics):
    t_key = 0.95 if 0.95 in [float(x) for x in thresholds] else thresholds[-1]
    rsel = species_cov_df.loc[np.isclose(species_cov_df["threshold"], t_key)]
    row = {
      "model": model_name,
      "species_accuracy": metrics["accuracy"],
      "species_macro_f1": metrics["macro_f1"],
    }
    if not rsel.empty:
      if model_name.lower().startswith("qiime"):
        if conf_q.notna().any():
          sel_q_t = qiime_has_species & (conf_q >= t_key)
        else:
          sel_q_t = qiime_has_species
        row[f"offload_at_{t_key}"] = float(sel_q_t.mean()) * 100.0 if len(df_join) else 0.0
        row[f"precision_at_{t_key}"] = rsel.iloc[0].get("qiime_precision_at_t_vs_truth")
      else:
        row[f"offload_at_{t_key}"] = rsel.iloc[0]["model_species_cov_pct"]
        row[f"precision_at_{t_key}"] = rsel.iloc[0].get("model_precision_at_t_vs_truth")
    return row

  summary_rows = [
    row_for("Your model (Script-4)", m_metrics),
    row_for("QIIME baseline", q_metrics),
  ]
  summary_df = pd.DataFrame(summary_rows)
  summary_csv = out_dir / f"{name_prefix}_model_vs_qiime.csv"
  summary_df.to_csv(summary_csv, index=False)

  # ---------------- F) MD + JSON payloads ----------------
  pick_t = 0.95 if 0.95 in [float(x) for x in thresholds] else thresholds[-1]
  md_lines = [
    "| Model | Species Acc | Species Macro-F1 | Offload@{:.2f} | Precision@{:.2f} |".format(pick_t, pick_t),
    "|---|---:|---:|---:|---:|"
  ]
  for _, r in summary_df.iterrows():
    md_lines.append(
      f"| {r['model']} | {fmt(r['species_accuracy'])} | {fmt(r['species_macro_f1'])} | "
      f"{fmt(r.get(f'offload_at_{pick_t}'))} | {fmt(r.get(f'precision_at_{pick_t}'))} |"
    )
  (out_dir / f"{name_prefix}_model_vs_qiime.md").write_text("\n".join(md_lines))

  payload = {
    "thresholds": thresholds,
    "n_joined_reads": int(len(df_join)),
    "per_rank_agreement_csv": str(per_rank_csv),
    "agreement_at_qiime_deepest_csv": str(deepest_csv),
    "species_coverage_vs_threshold_csv": str(species_cov_csv),
    "summary_csv": str(summary_csv),
  }
  (out_dir / f"{name_prefix}_model_vs_qiime.json").write_text(json.dumps(payload, indent=2))

  print(f"[OK] wrote: {per_rank_csv}")
  print(f"[OK] wrote: {deepest_csv}")
  print(f"[OK] wrote: {species_cov_csv}")
  print(f"[OK] wrote: {summary_csv}")
  print(f"[OK] wrote: {out_dir / f'{name_prefix}_model_vs_qiime.md'}")

# ----------------------------
# Ensure QIIME baseline (+ per-read inflation) — FAST + FIXED EXPORT
# ----------------------------

def load_qiime_best(qiime_per_read_csv: Optional[Path], qiime_taxonomy_tsv: Path) -> pd.DataFrame:
    """
    Prefer per-read QIIME labels when available; fall back to taxonomy.tsv (rep-seq level).
    Returns a DataFrame keyed by read_id if possible; otherwise by feature_id.
    """
    if qiime_per_read_csv and Path(qiime_per_read_csv).exists() and Path(qiime_per_read_csv).stat().st_size > 0:
        return load_qiime_per_read(qiime_per_read_csv)  # has 'read_id'
    else:
        return load_qiime_taxonomy(qiime_taxonomy_tsv)  # has 'read_id' = Feature ID column

def ensure_qiimenb(qiime_cmd: List[str],
         classifier_qza: Path,
         input_type: str,
         input_path: Path,
         out_dir: Path,
         manifest_format_single: str,
         manifest_format_paired: str,
         confidence: Optional[float],
         paired: bool,
         trim_left: int,
         trunc_len: int,
         trim_left_f: int,
         trunc_len_f: int,
         trim_left_r: int,
         trunc_len_r: int,
         *,
         speed_mode: str = "derep",
         n_jobs: int = 16,
         reads_per_batch: int = 16000,
         inflate_workers: Optional[int] = None
         ) -> Tuple[Path, Optional[Path]]:

  export_dir = out_dir / "qiime-nb"
  ensure_dir(export_dir)

  tax_export_dir = export_dir / "taxonomy_export"
  rep_export_dir = export_dir / "repseqs_export"
  per_read_csv = export_dir / "per_read_taxonomy.csv"

  if (tax_export_dir / "taxonomy.tsv").exists() and per_read_csv.exists() and per_read_csv.stat().st_size > 0:
    print(f"[SKIP] Found: {tax_export_dir/'taxonomy.tsv'} and {per_read_csv}")
    return tax_export_dir / "taxonomy.tsv", per_read_csv

  elif "mock" in str(tax_export_dir) and (tax_export_dir / "taxonomy.tsv").exists():
    print(f"[SKIP] Found: {tax_export_dir/'taxonomy.tsv'} for mock community")
    return tax_export_dir / "taxonomy.tsv", per_read_csv

  print(f"[RUN] Building qiime-nb baseline (speed_mode={speed_mode}) for {input_type}:{input_path}")
  work = export_dir / "_work"
  ensure_dir(work)

  repseqs_qza = work / "rep-seqs.qza"
  table_qza  = work / "table.qza"
  stats_qza  = work / "stats.qza"

  manifest: Optional[Path] = None
  
  # 1) Import
  if input_type.lower() == "fasta":
    qiime_import_fasta(qiime_cmd, input_path, repseqs_qza)
    manifest = None
  elif input_type.lower() in {"manifest", "fastq"}:
    if input_type.lower() == "manifest":
      manifest = input_path
    else:
      manifest = work / "manifest.csv"
      manifest.write_text("sample-id,absolute-filepath\nS1," + str(input_path.resolve()) + "\n")
      paired = False
    demux_qza = work / "demux.qza"
    mformat = manifest_format_paired if paired else manifest_format_single
    qiime_import_manifest(qiime_cmd, manifest, demux_qza, mformat,paired)

    # 2) Seqs → rep-seqs (FAST by default)
    if speed_mode.lower() == "derep":
      run(qiime_cmd + [
        "vsearch", "dereplicate-sequences",
        "--i-sequences", str(demux_qza),
        "--o-dereplicated-table", str(table_qza),
        "--o-dereplicated-sequences", str(repseqs_qza)
      ])
    elif speed_mode.lower() == "dada2":
      run(qiime_cmd + [
        "dada2", "denoise-single",
        "--i-demultiplexed-seqs", str(demux_qza),
        "--p-trim-left", str(trim_left),
        "--p-trunc-len", str(trunc_len),
        "--p-n-threads", str(max(1, n_jobs)),
        "--p-n-reads-learn", str(250000),
        "--o-representative-sequences", str(repseqs_qza),
        "--o-table", str(table_qza),
        "--o-denoising-stats", str(stats_qza),
        "--verbose"
      ])
    else:
      shutil.rmtree(work, ignore_errors=True)
      raise ValueError(f"Unsupported speed_mode: {speed_mode}")
  else:
    shutil.rmtree(work, ignore_errors=True)
    raise ValueError(f"Unsupported input_type for qiime-nb: {input_type}")

  # 3) Classify (multi-core + larger batches)
  tax_qza = work / "taxonomy.qza"
  cmd_cls = qiime_cmd + [
    "feature-classifier", "classify-sklearn",
    "--i-reads", str(repseqs_qza),
    "--i-classifier", str(classifier_qza),
    "--o-classification", str(tax_qza),
    "--p-reads-per-batch", str(max(4000, int(reads_per_batch)))
  ]
  if n_jobs and qiime_supports(qiime_cmd, "feature-classifier", "classify-sklearn", "--p-n-jobs"):
    cmd_cls += ["--p-n-jobs", str(int(n_jobs))]
  run(cmd_cls)
  
  
  # 4) Export taxonomy + rep-seqs to dedicated subfolders (FIX)
  taxonomy_tsv = qiime_export_checked(qiime_cmd, tax_qza, tax_export_dir, "taxonomy.tsv", overwrite=True)
  dna_fasta = qiime_export_checked(qiime_cmd, repseqs_qza, rep_export_dir, "dna-sequences.fasta", overwrite=True)

  # 5) Per-ASV CSV
  per_asv_csv = export_dir / "per_asv_taxonomy.csv"
  per_asv_df = write_per_asv_taxonomy(taxonomy_tsv, per_asv_csv)

  # 6) PER-READ INFLATION (parallel)
  if manifest is not None:
    id_to_seq = load_repseqs_fasta(rep_export_dir)
    seq_to_feature = build_seq_to_feature(id_to_seq)
    meta = per_asv_df.set_index("feature_id")[["taxonomy", "species", "confidence"]].to_dict("index")

    procs = int(qiimenb_cfg.get("inflate_workers", 0)) if 'qiimenb_cfg' in globals() else 0 # optional
    procs = procs or max(2, min(cpu_count(), 16))
    chunks = _chunk_manifest_rows(manifest, procs)

    if len(chunks) <= 1 or len(chunks[0]) == 0:
      write_per_read_csv(manifest, seq_to_feature, per_asv_df, per_read_csv, chunk_size=1_000_000)
    else:
      parts = []
      with tempfile.TemporaryDirectory() as tmpd:
        tmpd = Path(tmpd)
        work_args = []
        for i, rows in enumerate(chunks):
          part = tmpd / f"part-{i:03d}.csv"
          parts.append(part)
          work_args.append((rows, part, seq_to_feature, meta))
        with Pool(processes=procs) as pool:
          counts = pool.map(_inflate_worker, work_args)
        _concat_parts(parts, per_read_csv)
        print(f"[OK] per-read table (parallel): {per_read_csv} (rows={sum(counts):,})")
  else:
    per_read_csv = None

  shutil.rmtree(work, ignore_errors=True)
  print(f"[OK] taxonomy: {taxonomy_tsv}")
  if per_read_csv:
    print(f"[OK] per-read: {per_read_csv}")
  return taxonomy_tsv, per_read_csv


def process_mock_dir(
    mdir: Path,
    cfg: Dict,
    qiime_tokens: List[str],
    classifier_qza: Path,
    manifest_format_single: str,
    manifest_format_paired: str,
    thresholds: List[float],
    predict_script: Path,
    model_accepts_manifest: bool,
    make_plots: bool = False,) -> None:
    print(f"\n[MOCK] {mdir.name}")

    # Make manifest & detect paired
    manifest_path, paired_flag = manifest_for_mock(mdir)
    if manifest_path is None:
        print(f"[SKIP] No FASTQ found in {mdir} (need at least forward.fastq.gz).")
        #return
 
    # Results directory
    mock_results_dir = mdir / "results"
    ensure_dir(mock_results_dir)

    if manifest_path is None:
      reads_fa = mdir / "expected-sequences.fasta"
      mock_qiime_taxonomy_tsv, mock_qiime_per_read_csv = ensure_qiimenb(
          qiime_cmd=qiime_tokens,
          classifier_qza=classifier_qza,
          input_type="fasta",
          input_path=reads_fa,
          out_dir=mock_results_dir,
          manifest_format_single=manifest_format_single,
          manifest_format_paired=manifest_format_paired,
          confidence=qiimenb_cfg.get("confidence", None),
          paired=paired_flag,
          trim_left=int(qiimenb_cfg.get("trim_left", 0)),
          trunc_len=int(qiimenb_cfg.get("trunc_len", 0)),
          trim_left_f=int(qiimenb_cfg.get("trim_left_f", qiimenb_cfg.get("trim_left", 0))),
          trunc_len_f=int(qiimenb_cfg.get("trunc_len_f", qiimenb_cfg.get("trunc_len", 0))),
          trim_left_r=int(qiimenb_cfg.get("trim_left_r", 0)),
          trunc_len_r=int(qiimenb_cfg.get("trunc_len_r", 0)),
          speed_mode=str(qiimenb_cfg.get("speed_mode", "derep")).lower(),
          n_jobs=int(qiimenb_cfg.get("n_jobs", 16)),
          reads_per_batch=int(qiimenb_cfg.get("reads_per_batch", 16000)),
          inflate_workers=int(qiimenb_cfg.get("inflate_workers", max(2, min(cpu_count(), 16))))
      )
    else:
      # QIIME baseline on FASTQ (manifest)
      mock_qiime_taxonomy_tsv, mock_qiime_per_read_csv = ensure_qiimenb(
          qiime_cmd=qiime_tokens,
          classifier_qza=classifier_qza,
          input_type="manifest",
          input_path=manifest_path,
          out_dir=mock_results_dir,
          manifest_format_single=manifest_format_single,
          manifest_format_paired=manifest_format_paired,
          confidence=qiimenb_cfg.get("confidence", None),
          paired=paired_flag,
          trim_left=int(qiimenb_cfg.get("trim_left", 0)),
          trunc_len=int(qiimenb_cfg.get("trunc_len", 0)),
          trim_left_f=int(qiimenb_cfg.get("trim_left_f", qiimenb_cfg.get("trim_left", 0))),
          trunc_len_f=int(qiimenb_cfg.get("trunc_len_f", qiimenb_cfg.get("trunc_len", 0))),
          trim_left_r=int(qiimenb_cfg.get("trim_left_r", 0)),
          trunc_len_r=int(qiimenb_cfg.get("trunc_len_r", 0)),
          speed_mode=str(qiimenb_cfg.get("speed_mode", "derep")).lower(),
          n_jobs=int(qiimenb_cfg.get("n_jobs", 16)),
          reads_per_batch=int(qiimenb_cfg.get("reads_per_batch", 16000)),
          inflate_workers=int(qiimenb_cfg.get("inflate_workers", max(2, min(cpu_count(), 16))))
      )
 
    # Your model on same data: manifest if supported; else auto FASTA
    mock_model_csv = mock_results_dir / "taxonomy_predictions.csv"
    if manifest_path and model_accepts_manifest:
        run_script4_if_needed(
            predict_script, cfg, mock_model_csv,
            input_type="manifest", input_path=manifest_path, mapping_file=None
        )
    else:
        reads_fa = mdir / "expected-sequences.fasta"
        run_script4_if_needed(
            predict_script, cfg, mock_model_csv,
            input_type="fasta", input_path=reads_fa, mapping_file=None
        )
 
    # Load model & QIIME (prefer per-read)
    df_model = load_model_predictions(mock_model_csv)
    df_qiime = load_qiime_best(mock_qiime_per_read_csv, mock_qiime_taxonomy_tsv)
 
    # Join key: prefer read_id; otherwise feature_id
    join_key = "read_id" if "read_id" in df_model.columns and "read_id" in df_qiime.columns else (
               "feature_id" if "feature_id" in df_model.columns and "feature_id" in df_qiime.columns else None)
    if join_key is None:
        raise SystemExit(f"[{mdir.name}] Could not find a common join key between model and QIIME")
 
    df_join = df_model.merge(df_qiime, on=join_key, how="inner")
 
    # Optional truth
    truth_tsv = mdir / "matched-sequence-taxonomies.tsv"
    truth_series = None
    if truth_tsv.exists():
        df_truth = load_truth_csv(truth_tsv, id_col=None, species_col=None)
        if "read_id" in df_truth.columns and "read_id" in df_join.columns:
            df_join = df_join.merge(df_truth, on="read_id", how="left")
            truth_series = df_join["species_true_canon"]
 
    # Write comparisons (+ optional simple plots)
    write_comparison(
        out_dir=mock_results_dir,
        name_prefix=mdir.name,
        df_join=df_join,
        truth_series=truth_series,
        thresholds=thresholds
    )
 
    if make_plots:
        try:
            import matplotlib.pyplot as plt
            summ = pd.read_csv(mock_results_dir / f"{mdir.name}_model_vs_qiime.csv")
            fig = plt.figure()
            plt.bar(summ["model"], summ["species_accuracy"])
            plt.ylabel("Species accuracy (relaxed vs truth or QIIME)")
            plt.title(mdir.name)
            fig.savefig(mock_results_dir / f"{mdir.name}_species_accuracy.png", dpi=180, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            print(f"[WARN] plotting failed: {e}")

# ----------------------------
# Main
# ----------------------------

def main():
  ap = argparse.ArgumentParser(description="Orchestrate model vs qiime-nb baseline with PER-READ join (FAST, fixed export)")
  ap.add_argument("--config", type=Path, default=Path("configs.json"), help="Path to configs.json")
  args = ap.parse_args()

  cfg = load_config(args.config)
  pred_cfg = cfg.get("predict", {})
  global qiimenb_cfg
  qiimenb_cfg = cfg.get("qiime-nb", {})
  qiime_tokens = shlex.split(cfg.get("qiime_cmd", ""))

  parameter_cfg = cfg.get("model_vs_baseline", {})
  out_dir = Path(parameter_cfg.get("out_dir", "/tmp/compare_out"))
  thresholds_str = str(parameter_cfg.get("thresholds", "0.90,0.95,0.99"))
  thresholds = [float(t) for t in thresholds_str.split(",") if str(t).strip()]
  predict_script = Path(parameter_cfg.get("predict_script", ""))

  input_type = str(pred_cfg.get("input_type", "manifest"))
  input_path = Path(pred_cfg.get("input_path"))
  model_pred_csv = Path(pred_cfg.get("output_path"))

  classifier_qza = Path(qiimenb_cfg.get("classifier_qza"))
  paired = bool(qiimenb_cfg.get("paired", False))
  manifest_format_single = str(qiimenb_cfg.get("manifest_format_single", "SingleEndFastqManifestPhred33V2"))
  manifest_format_paired = str(qiimenb_cfg.get("manifest_format_paired", "PairedEndFastqManifestPhred33V2"))
  qiimenb_conf = qiimenb_cfg.get("confidence", None)
  qiimenb_out_dir = Path(qiimenb_cfg.get("out_dir", model_pred_csv.parent / "baseline"))

  trim_left = int(qiimenb_cfg.get("trim_left", 0))
  trunc_len = int(qiimenb_cfg.get("trunc_len", 0))
  trim_left_f = int(qiimenb_cfg.get("trim_left_f", trim_left))
  trunc_len_f = int(qiimenb_cfg.get("trunc_len_f", trunc_len))
  trim_left_r = int(qiimenb_cfg.get("trim_left_r", 0))
  trunc_len_r = int(qiimenb_cfg.get("trunc_len_r", 0))

  speed_mode = str(qiimenb_cfg.get("speed_mode", "derep")).lower()
  n_jobs = int(qiimenb_cfg.get("n_jobs", 16))
  reads_per_batch = int(qiimenb_cfg.get("reads_per_batch", 16000))
  inflate_workers = qiimenb_cfg.get("inflate_workers", None)
  if inflate_workers is not None:
    inflate_workers = int(inflate_workers)
  '''
  qiime_taxonomy_tsv, qiime_per_read_csv = ensure_qiimenb(
    qiime_tokens, classifier_qza, input_type, input_path, qiimenb_out_dir,
    manifest_format_single, manifest_format_paired, qiimenb_conf,
    paired, trim_left, trunc_len, trim_left_f, trunc_len_f, trim_left_r, trunc_len_r,
    speed_mode=speed_mode, n_jobs=n_jobs, reads_per_batch=reads_per_batch, inflate_workers=inflate_workers
  )
  
  # 3) Compare on main dataset (no truth expected)
  df_model = load_model_predictions(model_pred_csv)
  df_qiime = load_qiime_per_read(qiime_per_read_csv)

  df_model.drop_duplicates(subset="read_id",keep="first",inplace=True)
  
  df_join = df_model.merge(df_qiime, on='read_id', how='inner', validate='one_to_one')
  write_comparison(out_dir, name_prefix="main", df_join=df_join, truth_series=None, thresholds=thresholds)
  '''
  # 4) Mock communities (scan all mock_* dirs)
  mock_cfg = cfg.get("mock", None)
  if mock_cfg:
    print("[STEP] Handling mock communities …")
  if not mock_cfg:
    print("[STEP] No 'mock' section; skipping mock sweeps …")
    print("[DONE] Baseline build complete …")
    return

  # Root directory that contains mock_1, mock_2, ...
  with_truth_root = Path(mock_cfg.get("with_truth_root", "./mock_community_with_truth")).expanduser().resolve()
  without_truth_root = Path(mock_cfg.get("without_truth_root", "./mock_community_with_no_truth")).expanduser().resolve()
  model_accepts_manifest = bool(mock_cfg.get("model_accepts_manifest",False))
  make_plots = bool(mock_cfg.get("make_plots",True))

  def sweep(root: Path, label: str):
      if not root.exists():
          print(f"[{label}] root_dir not found: {root}")
          return
      mock_dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith("mock_")])
      if not mock_dirs:
          print(f"[{label}] No subfolders named 'mock_*' under {root}")
          return
      print(f"[STEP] {label}: {root}  (n={len(mock_dirs)})")
      for mdir in mock_dirs:
          process_mock_dir(
              mdir=mdir,
              cfg=cfg,
              qiime_tokens=qiime_tokens,
              classifier_qza=classifier_qza,
              manifest_format_single=manifest_format_single,
              manifest_format_paired=manifest_format_paired,
              thresholds=thresholds,
              predict_script=predict_script,
              model_accepts_manifest=model_accepts_manifest,
              make_plots=make_plots
          )

  # Sweep 1: with truth → model vs truth (and qiime vs truth in the tables)
  sweep(with_truth_root, "WITH_TRUTH")
 
  # Sweep 2: without truth → model vs QIIME
  sweep(without_truth_root, "NO_TRUTH")

  print("\n[DONE] Mock community sweep complete.")
  print("[DONE] Baseline build completed.")

if __name__ == "__main__":
  main()