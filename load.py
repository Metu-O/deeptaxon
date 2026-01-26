#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Export QIIME2 artifacts, clean taxonomy (dropping unresolved/placeholder species),
and optionally augment sequences. Writes a single combined CSV.y
"""

import os
import re
import json
import argparse
import subprocess
import random
import pandas as pd
from Bio import SeqIO
from typing import Dict, List
import shlex
import sys

# -------------------- Regex & Filters --------------------

# Anything matching these keywords (any rank) will be excluded early.
BAD_TAXON_KEYWORDS = re.compile(
  r'(uncultured|unclassified|unidentified|bacterium_|metagenome)',
  flags=re.IGNORECASE
)

# Entire line exclusion at any rank.
EXCLUDE_TAXON_RX = re.compile(
  r'(chloroplast|mitochondria|eukaryota|unassigned)',
  flags=re.IGNORECASE
)

NONALNUM_RX = re.compile(r'[^a-z0-9]+')

UNRESOLVED_TOKENS = {
  'uncultured', 'unclassified', 'unidentified', 'bacterium_enrichment', 'metagenome'
}

RANK_PREFIX_RX = re.compile(r'^\s*([dkpcofgsDKPCOFGS])\s*__\s*')
 
def canonicalize_rank_piece(piece: str) -> str:
  """
  Turns 'K__Bacteria', 'k__Bacteria', 'D__Bacteria' into 'k__bacteria'
  (domain d__ -> k__ cosmetic mapping preserved).
  """
  if piece is None:
    return ""
  s = str(piece).strip()
  if not s:
    return ""
 
  # Split prefix (letter__) from name
  m = RANK_PREFIX_RX.match(s)
  if m:
    prefix = m.group(1).lower()
    name = s[m.end():].strip()
  else:
    # no prefix; treat as name-only (rare)
    prefix = ""
    name = s
 
  # map d__ -> k__ (your existing cosmetic rule)
  if prefix == "d":
    prefix = "k"
 
  # normalize name case: force lower (so Candidatus variants collapse)
  name = re.sub(r"\s+", " ", name).strip().lower()
 
  # rebuild
  if prefix:
    return f"{prefix}__{name}"
  return name
 
def canonicalize_taxon_string(taxon: str) -> str:
  """
  Canonicalize full taxon string: normalize rank prefix case and name case
  for each rank, preserve ';' separators, pad/truncate to whatever exists.
  """
  parts = [p.strip() for p in str(taxon).split(';')]
  parts = [canonicalize_rank_piece(p) for p in parts]
  return ';'.join(parts)

def _normalize_for_test(s: str) -> str:
  s = s.lower().strip()
  # Strip SILVA-style prefix "s__"
  if s.startswith('s__'):
    s = s[3:]
  # Neutralize underscores, slashes, dots, etc. so word tests behave
  s = NONALNUM_RX.sub(' ', s)
  return re.sub(r'\s+', ' ', s).strip()

def _is_unresolved_species(s: str) -> bool:
  if not s:
    return True
  s_norm = _normalize_for_test(s)
  if not s_norm:
    return True

  tokens = set(s_norm.split())

  # sp, sp2, sp010672925, etc.
  if any(t == 'sp' or (t.startswith('sp') and t[2:].isdigit()) for t in tokens):
    return True

  # Generic placeholders anywhere
  if tokens & UNRESOLVED_TOKENS:
    return True

  # Greek-letter proteobacteria descriptors
  if re.search(r'\b(alpha|beta|gamma|delta|epsilon)\s*proteobacter', s_norm):
    return True

  # Names that literally end with "proteobacterium"
  if re.search(r'proteobacterium$', s_norm):
    return True

  return False

def _is_empty_species(label: str) -> bool:
  if not label:
    return True
  if label.startswith("s__"):
    return(label[3:].strip() == "")
  return False

def _is_empty_rank(label: str) -> bool:
  if not label:
    return True
  s = str(label).strip()
  if not s:
    return True
  if "__" in s:
    return s.split("__", 1)[1].strip() == ""
  return False

 
# -------------------- Utilities --------------------

def run(cmd: List[str], check: bool = True) -> int:
  print(f"[CMD] {' '.join(cmd)}")
  proc = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr)
  if check and proc.returncode != 0:
    raise RuntimeError(f"Command failed: {' '.join(cmd)}")
  return proc.returncode

def load_config(path: str) -> dict:
  with open(path, 'r') as f:
    return json.load(f)

def export_qza_files(qiime_cmd: List[str], seqs_qza: str, tax_qza: str, seqs_out: str, tax_out: str):
  print(f"[Export] {os.path.basename(seqs_qza)} and taxonomy ...")
  os.makedirs(seqs_out, exist_ok=True)
  os.makedirs(tax_out, exist_ok=True)

  cmd1 = qiime_cmd + ["tools", "export", "--input-path", seqs_qza, "--output-path", seqs_out]
  run(cmd1)

  cmd2 = qiime_cmd + ["tools", "export", "--input-path", tax_qza, "--output-path", tax_out]
  run(cmd2)

# -------------------- Core Cleaning --------------------

def _split_taxon(taxon: str) -> List[str]:
  # Expect k__...;p__...;c__...;o__...;f__...;g__...;s__...
  parts = [t.strip() for t in str(taxon).split(';')]
  return parts

def _get_species_field(taxon: str) -> str:
  parts = _split_taxon(taxon)
  if not parts:
    return ""
  return parts[-1] # last rank

def clean_taxonomy_df(
  taxonomy_df: pd.DataFrame,
  seq_dict: Dict[str, str],
  source: str,
  min_per_species: int = 10
) -> pd.DataFrame:
  print(f"[{source}] Merging sequences with taxonomy...")
  taxonomy_df['sequence'] = taxonomy_df['Feature ID'].map(seq_dict)
  before_map = len(taxonomy_df)
  taxonomy_df.dropna(subset=['sequence'], inplace=True)
  print(f"[{source}] {len(taxonomy_df)}/{before_map} sequences matched with taxonomy")
  # Cosmetic normalize: d__ → k__
  taxonomy_df['Taxon'] = taxonomy_df['Taxon'].astype(str).apply(canonicalize_taxon_string)
  # Split to ranks (pad to 7)
  parts = taxonomy_df['Taxon'].str.split(';', expand=True)
  while parts.shape[1] < 7:
    parts[parts.shape[1]] = None
  parts = parts.iloc[:, :7]
  parts.columns = ['k', 'p', 'c', 'o', 'f', 'g', 's']
  taxonomy_df = pd.concat([taxonomy_df, parts], axis=1)
  # Convenience columns
  taxonomy_df['Genus']   = taxonomy_df['g'].fillna('').astype(str).str.strip()
  taxonomy_df['Species'] = taxonomy_df['s'].fillna('').astype(str).str.strip()
 
  # ---------------- Flags (never drop here) ----------------
  # Entire-line exclusions at any rank
  taxonomy_df['exclude_all'] = taxonomy_df['Taxon'].str.contains(EXCLUDE_TAXON_RX, na=False)
  # “Bad keywords” anywhere (uncultured/unclassified/…)
  taxonomy_df['bad_any_rank'] = taxonomy_df['Taxon'].str.contains(BAD_TAXON_KEYWORDS, na=False)
  # Complete taxonomy k→s (exactly 6 semicolons)
  taxonomy_df['complete_taxonomy'] = taxonomy_df['Taxon'].str.count(';').fillna(0).astype(int) == 6
  # Species unresolved/placeholder
  taxonomy_df['unresolved_species'] = taxonomy_df['Species'].apply(_is_unresolved_species)
  # Empty ranks (Species/Genus convenience)
  taxonomy_df['empty_species'] = taxonomy_df['Species'].apply(_is_empty_rank)
  taxonomy_df['empty_genus']   = taxonomy_df['Genus'].apply(_is_empty_rank)
  # Species min-count computed on species-level candidates
  candidates_sp = (
      ~taxonomy_df['exclude_all'] &
      ~taxonomy_df['bad_any_rank'] &
      taxonomy_df['complete_taxonomy'] &
      ~taxonomy_df['unresolved_species'] &
      ~taxonomy_df['empty_species']
  )

  sp_counts = taxonomy_df.loc[candidates_sp, 'Species'].value_counts()
  valid_species = set(sp_counts[sp_counts >= min_per_species].index)
  taxonomy_df['meets_min_per_species'] = taxonomy_df['Species'].isin(valid_species)
 
  # Final level-specific usability flags (you can add more later for family/order/etc.)
  taxonomy_df['usable_species'] = (
      candidates_sp & taxonomy_df['meets_min_per_species']
  )

  taxonomy_df['usable_genus'] = (
      ~taxonomy_df['exclude_all'] &
      ~taxonomy_df['bad_any_rank'] &
      ~taxonomy_df['empty_genus']
  )
  taxonomy_df['source'] = source

  # Logging only
  print(f"[{source}] exclude_all: {taxonomy_df['exclude_all'].sum()}")
  print(f"[{source}] bad_any_rank: {taxonomy_df['bad_any_rank'].sum()}")
  print(f"[{source}] complete_taxonomy: {taxonomy_df['complete_taxonomy'].sum()}/{len(taxonomy_df)}")
  print(f"[{source}] unresolved_species: {taxonomy_df['unresolved_species'].sum()}")
  print(f"[{source}] usable_species rows: {taxonomy_df['usable_species'].sum()} "
        f"across {taxonomy_df.loc[taxonomy_df['usable_species'], 'Species'].nunique()} species")
  print(f"[{source}] usable_genus rows: {taxonomy_df['usable_genus'].sum()} "
        f"across {taxonomy_df.loc[taxonomy_df['usable_genus'], 'Genus'].nunique()} genera")
  return taxonomy_df


def clean_taxonomy_df_ori(
  taxonomy_df: pd.DataFrame,
  seq_dict: Dict[str, str],
  source: str,
  min_per_species: int = 10
) -> pd.DataFrame:
  print(f"[{source}] Merging sequences with taxonomy...")
  # Map sequences by 'Feature ID'
  taxonomy_df['sequence'] = taxonomy_df['Feature ID'].map(seq_dict)
  before_map = len(taxonomy_df)
  taxonomy_df.dropna(subset=['sequence'], inplace=True)
  print(f"[{source}] {len(taxonomy_df)}/{before_map} sequences matched with taxonomy")

  # Keep only complete taxonomy (k→s = 7 fields)
  before_complete = len(taxonomy_df)
  taxonomy_df = taxonomy_df[taxonomy_df['Taxon'].str.count(';') == 6].copy()
  print(f"[{source}] Dropped {before_complete - len(taxonomy_df)} due to incomplete ranks")

  # Broad taxonomy filters at ANY rank
  mask_bad = taxonomy_df['Taxon'].str.contains(BAD_TAXON_KEYWORDS) | taxonomy_df['Taxon'].str.contains(EXCLUDE_TAXON_RX)
  before_bad = len(taxonomy_df)
  taxonomy_df = taxonomy_df[~mask_bad].copy()
  print(f"[{source}] Dropped {before_bad - len(taxonomy_df)} rows due to broad taxonomy filters")

  # Normalize kingdom prefix d__ → k__ (cosmetic)
  taxonomy_df['Taxon'] = taxonomy_df['Taxon'].astype(str).apply(canonicalize_taxon_string)

  # Derive Species = last rank text
  taxonomy_df['Species'] = taxonomy_df['Taxon'].apply(_get_species_field).astype(str).str.strip()

  # Remove unresolved/placeholder species BEFORE counting/augment
  before_unres = len(taxonomy_df)
  taxonomy_df = taxonomy_df[~taxonomy_df['Species'].apply(_is_unresolved_species)].copy()
  print(f"[{source}] Dropped {before_unres - len(taxonomy_df)} unresolved/placeholder species rows")

  # Enforce minimum examples per species
  species_counts = taxonomy_df['Species'].value_counts()
  valid_species = species_counts[species_counts >= min_per_species].index
  before_min = len(taxonomy_df)
  taxonomy_df = taxonomy_df[taxonomy_df['Species'].isin(valid_species)].copy()
  print(f"[{source}] Dropped {before_min - len(taxonomy_df)} rows for min_per_species >= {min_per_species}")

  taxonomy_df['source'] = source
  print(f"[{source}] Final: {len(taxonomy_df)} entries across {taxonomy_df['Species'].nunique()} species")
  return taxonomy_df

def load_qza_dataset(fasta_path: str, taxonomy_path: str, source: str, min_per_species: int) -> pd.DataFrame:
  taxonomy_df = pd.read_csv(taxonomy_path, sep='\t')
  seq_records = list(SeqIO.parse(fasta_path, 'fasta'))
  seq_dict = {rec.id: str(rec.seq).upper().replace('U', 'T') for rec in seq_records}
  return clean_taxonomy_df(taxonomy_df, seq_dict, source, min_per_species=min_per_species)

# -------------------- Augmentation --------------------

def augment_sequences(df: pd.DataFrame, mutate_rate: float = 0.01, add_reverse_complement: bool = True) -> pd.DataFrame:
  if (not mutate_rate or mutate_rate <= 0) and not add_reverse_complement:
    print("[Augment] Skipped (no ops requested).")
    return df

  print("[Augment] Augmenting sequences...")

  def mutate(seq: str, rate: float) -> str:
    bases = ['A', 'C', 'G', 'T']
    out = []
    rnd = random.random
    choice = random.choice
    for s in seq:
      if s not in bases:
        out.append('N')
        continue
      if rnd() < rate:
        out.append(choice([b for b in bases if b != s]))
      else:
        out.append(s)
    return ''.join(out)

  def revcomp(seq: str) -> str:
    comp = str.maketrans('ACGTN', 'TGCAN')
    return seq.translate(comp)[::-1]

  augmented_rows = []

  if mutate_rate and mutate_rate > 0:
    for _, row in df.iterrows():
      original = row.copy()
      original['sequence'] = mutate(row['sequence'], mutate_rate)
      original['Species'] = f"{row['Species']}_mutated"
      augmented_rows.append(original)

  if add_reverse_complement:
    for _, row in df.iterrows():
      rev = row.copy()
      rev['sequence'] = revcomp(row['sequence'])
      rev['Species'] = f"{row['Species']}_revcomp"
      augmented_rows.append(rev)

  df_aug = pd.DataFrame(augmented_rows) if augmented_rows else pd.DataFrame(columns=df.columns)
  print(f"[Augment] Added {len(df_aug)} augmented entries")
  return pd.concat([df, df_aug], ignore_index=True)

# -------------------- Main --------------------

def main():
  parser = argparse.ArgumentParser(description="Export and combine QZA datasets with taxonomy cleaning.")
  parser.add_argument("--config", default="configs.json", help="Path to configs.json")
  args = parser.parse_args()

  random.seed(42)

  cfg = load_config(args.config)
  qiime_tokens = shlex.split(cfg.get("qiime_cmd", ""))

  datasets = cfg["datasets"]
  export_root = cfg["export_root"]
  combined_csv = cfg["combined_csv"]

  aug_cfg = cfg.get("augment", {})
  mutate_rate = aug_cfg.get("mutate_rate", 0.01)
  add_rc = aug_cfg.get("add_reverse_complement", True)
  min_per_species = aug_cfg.get("min_per_species", 10)

  all_dfs: List[pd.DataFrame] = []

  for ds in datasets:
    name = ds["name"]
    seq_out = os.path.join(export_root, name, "sequences")
    tax_out = os.path.join(export_root, name, "taxonomy")

    export_qza_files(qiime_tokens, ds["seqs_qza"], ds["tax_qza"], seq_out, tax_out)

    fasta_file = os.path.join(seq_out, "dna-sequences.fasta")
    taxonomy_file = os.path.join(tax_out, "taxonomy.tsv")

    df = load_qza_dataset(fasta_file, taxonomy_file, name, min_per_species=min_per_species)
    df = df[df["usable_species"]].copy() ###remove this to keep s__ (empty species rows)
    all_dfs.append(df)

  if not all_dfs:
    raise SystemExit("[ERR] No datasets loaded. Check config paths.")

  combined_df = pd.concat(all_dfs, ignore_index=True)
  print(f"[Combine] Combined: {len(combined_df)} sequences from {combined_df['source'].nunique()} sources")

  combined_df = augment_sequences(combined_df, mutate_rate=mutate_rate, add_reverse_complement=add_rc)

  os.makedirs(os.path.dirname(combined_csv), exist_ok=True)
  combined_df.to_csv(combined_csv, index=False)
  print(f"[Save] Wrote combined dataset to {combined_csv}")

  # Quick sanity: show any remaining s__-prefixed species (should be none/few)
  mask_empty = combined_df['Species'].apply(_is_empty_species)
  if mask_empty.any():
    print("\n[Warn] s__-prefixed species still present (inspect & tighten rules if needed):")
    print(combined_df.loc[mask_empty, 'Species'].value_counts().head(20))
  else:
    print("\n[OK] No empty s__ species detected")

if __name__ == "__main__":
  main()