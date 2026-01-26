import os, json, argparse, joblib
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from itertools import product
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_config(path: str) -> dict:
  with open(path) as f:
    return json.load(f)

def build_vocab_kmers(k):
  return {''.join(p): i for i, p in enumerate(product('ACGT', repeat=k))}

def get_kmer_counts(seq, k):
  return Counter([seq[i:i+k] for i in range(len(seq) - k + 1)])

def vectorize_kmers(seq, vocab_index, k):
  vec = np.zeros(len(vocab_index), dtype=np.float32)
  for kmer, count in get_kmer_counts(seq, k).items():
    idx = vocab_index.get(kmer)
    if idx is not None:
      vec[idx] = count
  return vec

def build_children_maps_with_encoders(df, tax_levels, encoders):
  """
  Builds parent->child ID maps using LabelEncoder integer IDs.
  Output:
    children["Kingdom"]["Phylum"][k_id] = [p_ids...]
    children["Phylum"]["Class"][p_id]   = [c_ids...]
    ...
  """
  # pairs of adjacent levels
  edges = list(zip(tax_levels[:-1], tax_levels[1:]))
 
  children = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
 
  for parent_lvl, child_lvl in edges:
    parent_le = encoders[parent_lvl]
    child_le  = encoders[child_lvl]
 
    # Transform columns to integer IDs
    parent_ids = parent_le.transform(df[parent_lvl])
    child_ids  = child_le.transform(df[child_lvl])
 
    for pid, cid in zip(parent_ids, child_ids):
      children[parent_lvl][child_lvl][int(pid)].add(int(cid))
 
  # sets -> sorted lists
  out = {}
  for parent_lvl in children:
    out[parent_lvl] = {}
    for child_lvl in children[parent_lvl]:
      out[parent_lvl][child_lvl] = {str(pid): sorted(list(cset))
                                   for pid, cset in children[parent_lvl][child_lvl].items()}
  return out

def main():
  parser = argparse.ArgumentParser(description="Preprocess sequences.")
  parser.add_argument("--config", default="configs.json", help="Path to configs.json")
  args = parser.parse_args()

  cfg = load_config(args.config)
  pre_cfg = cfg["preprocess"]
  input_csv = cfg["combined_csv"]
  output_dir = pre_cfg["preprocessed_dir"]
  k = pre_cfg["k"]
  seq_len = pre_cfg["seq_len"]
  test_size = pre_cfg["test_size"]
  val_size = pre_cfg["val_size"]
  random_state = pre_cfg["random_state"]

  os.makedirs(output_dir, exist_ok=True)

  # Load data
  df = pd.read_csv(input_csv)
  df['sequence'] = df['sequence'].str.upper().str.replace(r'[^ACGT]', 'N', regex=True)
  df['sequence'] = df['sequence'].apply(lambda x: x[:seq_len].ljust(seq_len, 'N'))

  # Extract taxonomy levels
  tax_levels = ['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']
  df[tax_levels] = df['Taxon'].str.split(';', expand=True).iloc[:, :7].apply(lambda x: x.str.strip())
 
  # ---------------- Use export flags to keep training clean ----------------
  target_level = pre_cfg.get("target_level", "Species").strip().lower()
  min_per_species_cfg = int(pre_cfg.get("min_per_species", 10))  # used only if flags missing

  # Prefer using flags produced in export. If absent, fall back to a conservative local rule.
  if target_level == "species":
    if "usable_species" in df.columns:
      before = len(df)
      df = df[(df["usable_species"] == True)].copy()
      print(f"[Pre] Applied flag usable_species: kept {len(df)}/{before} rows")
    else:
      # Fallback (if you re-run on an older CSV without flags)
      EXCLUDE_TAXON_RX = re.compile(r'(chloroplast|mitochondria|eukaryota|unassigned)', flags=re.IGNORECASE)
      BAD_TAXON_KEYWORDS = re.compile(r'(uncultured|unclassified|unidentified|bacterium_|metagenome|endosymbiont_of)', flags=re.IGNORECASE)
      def _empty(s): 
        s = "" if not isinstance(s,str) else s.strip()
        return (s == "") or ("__" in s and s.split("__",1)[1].strip() == "")
      def _unres(s): 
        if not isinstance(s,str) or not s.strip(): return True
        sn = s.lower().strip()
        if sn.startswith("s__"): sn = sn[3:].strip()
        return bool(re.search(r'\bsp(\d+)?\b', sn) or
                    re.search(r'(uncultured|unclassified|unidentified|bacterium_)', sn) or
                    re.search(r'(alpha|beta|gamma|delta|epsilon)\s*proteobacter', sn) or
                    re.search(r'proteobacterium$', sn))
      mask = (
        ~df['Taxon'].str.contains(EXCLUDE_TAXON_RX, na=False) &
        ~df['Taxon'].str.contains(BAD_TAXON_KEYWORDS, na=False) &
        (df['Taxon'].str.count(';').fillna(0).astype(int) == 6) &
        (~df['Species'].apply(_empty)) &
        (~df['Species'].apply(_unres))
      )
      # enforce min-per-species
      counts = df.loc[mask, 'Species'].value_counts()
      valid_sp = set(counts[counts >= min_per_species_cfg].index)
      before = len(df)
      df = df[mask & df['Species'].isin(valid_sp)].copy()
      print(f"[Pre] Applied local species filter: kept {len(df)}/{before} rows")

    target_col = "Species"

  elif target_level == "genus":
    if "usable_genus" in df.columns:
      before = len(df)
      df = df[(df["usable_genus"] == True)].copy()
      print(f"[Pre] Applied flag usable_genus: kept {len(df)}/{before} rows")
    else:
      def _empty(s):
        s = "" if not isinstance(s,str) else s.strip()
        return (s == "") or ("__" in s and s.split("__",1)[1].strip() == "")
      EXCLUDE_TAXON_RX = re.compile(r'(chloroplast|mitochondria|eukaryota|unassigned|metagenome)', flags=re.IGNORECASE)
      BAD_TAXON_KEYWORDS = re.compile(r'(uncultured|unclassified|unidentified|bacterium_|metagenome)', flags=re.IGNORECASE)
      mask = (
        ~df['Taxon'].str.contains(EXCLUDE_TAXON_RX, na=False) &
        ~df['Taxon'].str.contains(BAD_TAXON_KEYWORDS, na=False) &
        (~df['Genus'].apply(_empty))
      )
      before = len(df)
      df = df[mask].copy()
      print(f"[Pre] Applied local genus filter: kept {len(df)}/{before} rows")

    target_col = "Genus"

  else:
    # Fallback: just require the chosen column to be non-empty
    target_col = target_level.capitalize()
    if target_col not in df.columns:
      print(f"[Pre] Unknown target_level '{target_level}', defaulting to Species")
      target_col = "Species"
  # ---------------- Use export flags to keep training clean ----------------

  # K-mer vocabulary + vectorization
  vocab_index = build_vocab_kmers(k)
  print("Vectorizing sequences...")
  X = np.array([vectorize_kmers(seq, vocab_index, k) for seq in df['sequence']])

  # Split
  X_train, X_temp, df_train, df_temp = train_test_split(
    X, df, test_size=(test_size + val_size), stratify=df[target_col], random_state=random_state
  )
  val_fraction = val_size / (test_size + val_size)
  X_val, X_test, df_val, df_test = train_test_split(
    X_temp, df_temp, test_size=1 - val_fraction, stratify=df_temp[target_col], random_state=random_state
  )

  # Encode labels
  config = {"k": k, "seq_len": seq_len, "vector_len": X.shape[1], "taxonomic_levels": [], "num_classes": {}}
  encoders = {}
  for lvl in tax_levels:
    le = LabelEncoder()
    le.fit(df[lvl])
    encoders[lvl] = le

    y_train = le.transform(df_train[lvl])
    y_val = le.transform(df_val[lvl])
    y_test = le.transform(df_test[lvl])
    np.save(os.path.join(output_dir, f"y_train_{lvl.lower()}.npy"), y_train)
    np.save(os.path.join(output_dir, f"y_val_{lvl.lower()}.npy"), y_val)
    np.save(os.path.join(output_dir, f"y_test_{lvl.lower()}.npy"), y_test)
    joblib.dump(le, os.path.join(output_dir, f"label_encoder_{lvl.lower()}.pkl"))

    config["taxonomic_levels"].append(lvl)
    config["num_classes"][lvl] = len(le.classes_)

  # Build & save hierarchy constraints (parent -> allowed children IDs)
  children_maps = build_children_maps_with_encoders(df, tax_levels, encoders)
  
  with open(os.path.join(output_dir, "children_maps.json"), "w") as f:
    json.dump(children_maps, f, indent=2)
  
  print("[Pre] Saved children_maps.json for hierarchy-constrained decoding.")

  # Save inputs + config
  np.save(os.path.join(output_dir, "X_train.npy"), X_train)
  np.save(os.path.join(output_dir, "X_val.npy"), X_val)
  np.save(os.path.join(output_dir, "X_test.npy"), X_test)
  with open(os.path.join(output_dir, "vocab_index.json"), "w") as f:
    json.dump({kmer: int(idx) for kmer, idx in vocab_index.items()}, f)
  with open(os.path.join(output_dir, "taxonomy_config.json"), "w") as f:
    json.dump(config, f, indent=2)

  print("Hierarchical preprocessing complete.")

if __name__ == "__main__":
  main()