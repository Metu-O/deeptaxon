#!/usr/bin/env python3
# -*- coding: utf-8 -*-
 
import os, json, argparse, joblib, re
import numpy as np
from tensorflow.keras.models import load_model
 
# -------------------- preprocessing (match training) --------------------
 
def load_config(path: str) -> dict:
  with open(path) as f:
    return json.load(f)
 
def load_vocab_index(vocab_path: str) -> dict:
  with open(vocab_path) as f:
    d = json.load(f)
  # json keys are kmers, values indices
  return {k: int(v) for k, v in d.items()}
 
def normalize_seq(seq: str, seq_len: int) -> str:
  s = (seq or "").upper().strip()
  s = re.sub(r'[^ACGT]', 'N', s)
  s = s[:seq_len].ljust(seq_len, 'N')
  return s
 
def vectorize_kmers(seq: str, vocab_index: dict, k: int) -> np.ndarray:
  vec = np.zeros(len(vocab_index), dtype=np.float32)
  # count kmers
  for i in range(len(seq) - k + 1):
    kmer = seq[i:i+k]
    idx = vocab_index.get(kmer)
    if idx is not None:
      vec[idx] += 1.0
  return vec
 
# -------------------- decoding --------------------
 
def load_taxonomy_assets(data_dir: str):
  with open(os.path.join(data_dir, "taxonomy_config.json")) as f:
    tax_cfg = json.load(f)
  tax_levels = tax_cfg["taxonomic_levels"]
 
  encoders = {}
  for lvl in tax_levels:
    encoders[lvl] = joblib.load(os.path.join(data_dir, f"label_encoder_{lvl.lower()}.pkl"))
 
  vocab_index = load_vocab_index(os.path.join(data_dir, "vocab_index.json"))
 
  # NEW: load hierarchy constraints
  children_path = os.path.join(data_dir, "children_maps.json")
  children_maps = None
  if os.path.exists(children_path):
    with open(children_path) as f:
      children_maps = json.load(f)
  else:
    print("[Warn] children_maps.json not found. Predictions will be unconstrained.")
 
  return tax_levels, encoders, vocab_index, tax_cfg, children_maps

def constrained_argmax(probs, allowed_ids):
  if not allowed_ids:
    j = int(np.argmax(probs))
    return j, float(probs[j]), float(probs[j])
 
  allowed = np.array(allowed_ids, dtype=int)
  best_id = int(allowed[np.argmax(probs[allowed])])
 
  raw_prob = float(probs[best_id])
 
  denom = float(probs[allowed].sum())
  cond_prob = raw_prob / denom if denom > 0 else 0.0
 
  return best_id, raw_prob, cond_prob
 
def decode_hierarchy(preds, tax_levels, encoders, children_maps):
  """
  preds: list of arrays, one per level, shape (1, num_classes)
  returns dict lvl -> {"label": ..., "prob": ..., "cond_prob": ..., "id": ...}
  """
  out = {}
 
  # If no constraints file, fall back to independent argmax
  if not children_maps:
    for i, lvl in enumerate(tax_levels):
      probs = preds[i][0]
      j = int(np.argmax(probs))
      p = float(probs[j])
      out[lvl] = {
        "id": j,
        "label": encoders[lvl].inverse_transform([j])[0],
        "prob": p,
        "cond_prob": p,  # same when unconstrained
      }
    return out
 
  prev_lvl = None
  prev_id = None
 
  for i, lvl in enumerate(tax_levels):
    probs = preds[i][0]
 
    if prev_lvl is None:
      # top level unconstrained
      j = int(np.argmax(probs))
      p = float(probs[j])
      out[lvl] = {
        "id": j,
        "label": encoders[lvl].inverse_transform([j])[0],
        "prob": p,
        "cond_prob": p,  # same because unconstrained
      }
      prev_lvl, prev_id = lvl, j
      continue
 
    allowed = children_maps.get(prev_lvl, {}).get(lvl, {}).get(str(prev_id), [])
 
    # Strongly recommended: stop if no valid children (keeps lineage valid)
    if not allowed:
      break
 
    j, raw_p, cond_p = constrained_argmax(probs, allowed)
    out[lvl] = {
      "id": j,
      "label": encoders[lvl].inverse_transform([j])[0],
      "prob": raw_p,
      "cond_prob": cond_p,
    }
    prev_lvl, prev_id = lvl, j
 
  return out


 
def predict_one_sequence(model, tax_levels, encoders, vocab_index, seq: str, k: int, seq_len: int, topn: int = 5, children_maps=None):
  s = normalize_seq(seq, seq_len)
  x = vectorize_kmers(s, vocab_index, k)
  X = np.expand_dims(x, axis=0)
 
  preds = model.predict(X, verbose=0)  # list per level
 
  # NEW: hierarchy-consistent best path
  best_path = decode_hierarchy(preds, tax_levels, encoders, children_maps)
 
  # keep your original top-N per level if you still want it
  topn_out = {}
  for i, lvl in enumerate(tax_levels):
    probs = preds[i][0]
    top_idx = np.argsort(probs)[::-1][:topn]
    topn_out[lvl] = [
      {"label": encoders[lvl].inverse_transform([int(j)])[0], "prob": float(probs[j])}
      for j in top_idx
    ]
 
  return best_path, topn_out
 
def read_fasta(path: str):
  seqs = []
  header = None
  buf = []
  with open(path) as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      if line.startswith(">"):
        if header is not None and buf:
          seqs.append((header, "".join(buf)))
        header = line[1:].strip() or "seq"
        buf = []
      else:
        buf.append(line)
  if header is not None and buf:
    seqs.append((header, "".join(buf)))
  return seqs
 
# -------------------- main --------------------
 
def main():
  ap = argparse.ArgumentParser(description="Quick hierarchical prediction for one or more sequences.")
  ap.add_argument("--config", default="configs.json")
  ap.add_argument("--seq", default=None, help="Single raw sequence string (ACGT...)")
  ap.add_argument("--fasta", default=None, help="FASTA file with one or more sequences")
  ap.add_argument("--topn", type=int, default=5)
  args = ap.parse_args()
 
  cfg = load_config(args.config)
  data_dir = cfg["preprocess"]["preprocessed_dir"]
  model_path = cfg["train"]["model_output_path"]
 
  # IMPORTANT: these must match training
  k = int(cfg["preprocess"]["k"])
  seq_len = int(cfg["preprocess"]["seq_len"])
 
  tax_levels, encoders, vocab_index, tax_cfg, children_maps = load_taxonomy_assets(data_dir)
  model = load_model(model_path)
 
  if not args.seq and not args.fasta:
    raise SystemExit("Provide --seq 'ACGT...' or --fasta path.fasta")
 
  if args.seq:
    best_path, topn_res = predict_one_sequence(model, tax_levels, encoders, vocab_index, args.seq, k, seq_len, topn=args.topn, children_maps=children_maps)
    print("\n=== Prediction (single sequence) ===")
    for lvl in tax_levels:
      best = best_path[lvl]
      print(f"{lvl:>8}: {best['label']}  (p={best['prob']:.4f}) (cond_p={best['cond_prob']:.4f})")
    #print("\nTop-N per level:")
    #print(json.dumps(res, indent=2))
 
  if args.fasta:
    seqs = read_fasta(args.fasta)
    print(f"\nLoaded {len(seqs)} sequences from {args.fasta}")
    for name, seq in seqs:
      best_path, topn_res = predict_one_sequence(model, tax_levels, encoders, vocab_index, seq, k, seq_len, topn=args.topn, children_maps=children_maps)
      print(f"\n=== {name} ===")
      for lvl in tax_levels:
        best = best_path[lvl]
        print(f"{lvl:>8}: {best['label']}  (p={best['prob']:.4f})")
 
if __name__ == "__main__":
  main()