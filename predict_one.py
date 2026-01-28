#!/usr/bin/env python3
# -*- coding: utf-8 -*-
 
import os, json, argparse, joblib, re
import numpy as np
from tensorflow.keras.models import load_model
from pathlib import Path

 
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
  for i in range(len(seq) - k + 1):
    kmer = seq[i:i+k]
    idx = vocab_index.get(kmer)
    if idx is not None:
      vec[idx] += 1.0
  return vec

def resolve_cfg_paths(cfg: dict, cfg_path: str) -> dict:
  base = Path(cfg_path).resolve().parent  # directory containing the config file
 
  def _abs(p):
    if not p:
      return p
    p = Path(p)
    return str(p if p.is_absolute() else (base / p).resolve())
 
  cfg = dict(cfg)  # shallow copy
 
  cfg["preprocess"] = dict(cfg.get("preprocess", {}))
  cfg["train"] = dict(cfg.get("train", {}))
 
  cfg["preprocess"]["preprocessed_dir"] = _abs(cfg["preprocess"].get("preprocessed_dir"))
  cfg["train"]["model_output_path"] = _abs(cfg["train"].get("model_output_path"))
 
  return cfg
 
# -------------------- decoding --------------------
 
def load_taxonomy_assets(data_dir: str):
  with open(os.path.join(data_dir, "taxonomy_config.json")) as f:
    tax_cfg = json.load(f)
  tax_levels = tax_cfg["taxonomic_levels"]
 
  encoders = {}
  for lvl in tax_levels:
    encoders[lvl] = joblib.load(os.path.join(data_dir, f"label_encoder_{lvl.lower()}.pkl"))
 
  vocab_index = load_vocab_index(os.path.join(data_dir, "vocab_index.json"))
 
  children_path = os.path.join(data_dir, "children_maps.json")
  children_maps = None
  if os.path.exists(children_path):
    with open(children_path) as f:
      children_maps = json.load(f)
  else:
    print("[Warn] children_maps.json not found. Constrained decoding will fall back to unconstrained.")
 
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
 
def decode_unconstrained(preds, tax_levels, encoders):
  """
  preds: list of arrays, one per level, shape (1, num_classes)
  returns dict lvl -> {"label": ..., "prob": ..., "id": ...}
  """
  out = {}
  for i, lvl in enumerate(tax_levels):
    probs = preds[i][0]
    j = int(np.argmax(probs))
    p = float(probs[j])
    out[lvl] = {
      "id": j,
      "label": encoders[lvl].inverse_transform([j])[0],
      "prob": p,
    }
  return out
 
def decode_constrained(preds, tax_levels, encoders, children_maps):
  """
  Constrained best path. If children_maps missing -> falls back to unconstrained.
 
  returns dict lvl -> {"label": ..., "prob": ..., "cond_prob": ..., "id": ...}
  Note:
    - prob = raw softmax for chosen label
    - cond_prob = prob normalized among allowed children at that step
  """
  # If no constraints file, fall back to independent argmax
  if not children_maps:
    out_uc = decode_unconstrained(preds, tax_levels, encoders)
    out = {}
    for lvl in tax_levels:
      out[lvl] = {**out_uc[lvl], "cond_prob": out_uc[lvl]["prob"]}
    return out
 
  out = {}
  prev_lvl = None
  prev_id = None
 
  for i, lvl in enumerate(tax_levels):
    probs = preds[i][0]
 
    if prev_lvl is None:
      j = int(np.argmax(probs))
      p = float(probs[j])
      out[lvl] = {
        "id": j,
        "label": encoders[lvl].inverse_transform([j])[0],
        "prob": p,
        "cond_prob": p,
      }
      prev_lvl, prev_id = lvl, j
      continue
 
    allowed = children_maps.get(prev_lvl, {}).get(lvl, {}).get(str(prev_id), [])
 
    # stop to keep lineage valid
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
 
# -------------------- predict one --------------------
 
def predict_one_sequence(model, tax_levels, encoders, vocab_index, seq: str, k: int, seq_len: int, topn: int = 5, children_maps=None):
  s = normalize_seq(seq, seq_len)
  x = vectorize_kmers(s, vocab_index, k)
  X = np.expand_dims(x, axis=0)
 
  preds = model.predict(X, verbose=0)
  if not isinstance(preds, list):
    preds = [preds]
 
  unconstrained = decode_unconstrained(preds, tax_levels, encoders)
  constrained = decode_constrained(preds, tax_levels, encoders, children_maps)
 
  # Optional: top-N per level (raw, unconstrained ranking)
  topn_out = {}
  for i, lvl in enumerate(tax_levels):
    probs = preds[i][0]
    top_idx = np.argsort(probs)[::-1][:topn]
    topn_out[lvl] = [
      {"label": encoders[lvl].inverse_transform([int(j)])[0], "prob": float(probs[j])}
      for j in top_idx
    ]
 
  return unconstrained, constrained, topn_out
 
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
 
def fmt_line(levels, res, include_cond=False):
  lines = []
  for lvl in levels:
    if lvl not in res:
      break
    if include_cond:
      lines.append(f"{lvl:>8}: {res[lvl]['label']}  (p={res[lvl]['prob']:.4f}) (cond_p={res[lvl]['cond_prob']:.4f})")
    else:
      lines.append(f"{lvl:>8}: {res[lvl]['label']}  (p={res[lvl]['prob']:.4f})")
  return "\n".join(lines)
 
# -------------------- main --------------------
 
def main():
  REPO_ROOT = Path(__file__).resolve().parent  # if predict_one.py is at repo root
  DEFAULT_CONFIG = REPO_ROOT / "config" / "demo.json"

  ap = argparse.ArgumentParser(description="Predict taxonomy for one or more sequences (reports unconstrained + constrained).")
  ap.add_argument(
    "--config",
    default=str(DEFAULT_CONFIG),
    help="Path to config JSON (defaults to repo config/demo.json)"
    )
  ap.add_argument("--seq", default=None, help="Single raw sequence string (ACGT...)")
  ap.add_argument("--fasta", default=None, help="FASTA file with one or more sequences")
  ap.add_argument("--topn", type=int, default=5)
  ap.add_argument("--show_topn", action="store_true", help="Print top-N per level (unconstrained ranking)")
  args = ap.parse_args()
 
  cfg = load_config(args.config)
  cfg = resolve_cfg_paths(cfg, args.config)
  data_dir = cfg["preprocess"]["preprocessed_dir"]
  model_path = cfg["train"]["model_output_path"]
 
  # IMPORTANT: these must match training
  k = int(cfg["preprocess"]["k"])
  seq_len = int(cfg["preprocess"]["seq_len"])
 
  tax_levels, encoders, vocab_index, tax_cfg, children_maps = load_taxonomy_assets(data_dir)
  model = load_model(model_path)
 
  if not args.seq and not args.fasta:
    raise SystemExit("Provide --seq 'ACGT...' or --fasta path.fasta")
 
  def run_one(name: str, seq: str):
    uc, cc, topn_res = predict_one_sequence(
      model, tax_levels, encoders, vocab_index, seq, k, seq_len,
      topn=args.topn, children_maps=children_maps
    )
 
    print(f"\n=== {name} ===")
    print("\n[Unconstrained]")
    print(fmt_line(tax_levels, uc, include_cond=False))
 
    print("\n[Constrained]")
    # constrained may stop early if no valid children; that's expected
    print(fmt_line(tax_levels, cc, include_cond=True))
 
    # show where constrained stops (if it does)
    if len(cc.keys()) < len(tax_levels):
      stopped_at = tax_levels[len(cc.keys())] if len(cc.keys()) < len(tax_levels) else "NA"
      print(f"\n[Note] Constrained decoding stopped early at level: {stopped_at} (no valid children found)")
 
    if args.show_topn:
      print("\n[Top-N per level (unconstrained ranking)]")
      print(json.dumps(topn_res, indent=2))
 
  if args.seq:
    run_one("single_sequence", args.seq)
 
  if args.fasta:
    seqs = read_fasta(args.fasta)
    print(f"\nLoaded {len(seqs)} sequences from {args.fasta}")
    for name, seq in seqs:
      run_one(name, seq)
 
if __name__ == "__main__":
  main()

  
  '''python predict_one.py --config /data/metu/Repository/deeptaxon/config/config.json --seq AGAGC '''