#!/usr/bin/env python3
import os
import gzip
import json
import csv
import joblib
import argparse
import numpy as np
import pandas as pd
from collections import Counter
from tensorflow.keras.models import load_model
from Bio import SeqIO
from typing import Dict, List, Tuple, Iterable, Callable, Any, Optional

# ---------------------------
# Utilities
# ---------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)

def load_mapping(mapping_file: Optional[str]) -> Dict[str, str]:
    if not mapping_file:
        return {}
    df = pd.read_csv(mapping_file, sep='\t')
    # Expecting columns '#OTU ID' and 'sample_id'
    return dict(zip(df['#OTU ID'], df['sample_id']))

def clean_seq(seq: str) -> str:
    s = seq.upper().replace("U", "T")
    # Replace non-ACGT with N
    return ''.join([c if c in "ACGT" else 'N' for c in s])

def get_kmer_counts(seq: str, k: int) -> Counter:
    return Counter([seq[i:i+k] for i in range(len(seq) - k + 1)])

def vectorize_sequence(seq: str, vocab_index: Dict[str, int], k: int, seq_len: int) -> np.ndarray:
    seq = clean_seq(seq)
    seq = seq[:seq_len].ljust(seq_len, 'N')
    vec = np.zeros(len(vocab_index), dtype=np.float32)
    for kmer, count in get_kmer_counts(seq, k).items():
        idx = vocab_index.get(kmer)
        if idx is not None:
            vec[idx] = count
    return vec

def vectorize_batch(seqs: List[str], vocab_index: Dict[str, int], k: int, seq_len: int, n_jobs: int = 0) -> np.ndarray:
    """Return shape = (batch, vocab_size). n_jobs>0 uses multiprocessing for k-mer counting."""
    # Simple fast path first (no multiprocessing). Often fastest due to low overhead.
    if n_jobs <= 0:
        out = np.zeros((len(seqs), len(vocab_index)), dtype=np.float32)
        for i, s in enumerate(seqs):
            out[i] = vectorize_sequence(s, vocab_index, k, seq_len)
        return out

    # Optional: multiprocessing for CPU-bound k-mer counting. Helps if k is big / vocab is large.
    from multiprocessing import Pool
    args = [(s, vocab_index, k, seq_len) for s in seqs]
    with Pool(processes=n_jobs) as pool:
        rows = pool.starmap(vectorize_sequence, args, chunksize=max(1, len(seqs)//(4*n_jobs)))
    return np.stack(rows, axis=0)

def batched(iterable: Iterable[Any], batch_size: int) -> Iterable[List[Any]]:
    buf = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf

# ---------------------------
# Hierarchy constraints (children_maps.json)
# ---------------------------

def load_children_maps(data_dir: str) -> Optional[dict]:
    path = os.path.join(data_dir, "children_maps.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    print("[Warn] children_maps.json not found. Predictions will be unconstrained.")
    return None

def constrained_argmax(probs: np.ndarray, allowed_ids: List[int]) -> Tuple[int, float, float]:
    """
    probs: shape (C,)
    allowed_ids: list of allowed class IDs for this level given parent
    returns: (best_id, raw_prob, cond_prob)
      raw_prob  = probs[best_id]
      cond_prob = raw_prob / sum(probs[allowed_ids])
    """
    if not allowed_ids:
        j = int(np.argmax(probs))
        p = float(probs[j])
        return j, p, p

    allowed = np.asarray(allowed_ids, dtype=int)
    best_id = int(allowed[np.argmax(probs[allowed])])
    raw_prob = float(probs[best_id])

    denom = float(probs[allowed].sum())
    cond_prob = raw_prob / denom if denom > 0 else 0.0
    return best_id, raw_prob, cond_prob

def decode_unconstrained_for_one_sample(
    probs_per_level: List[np.ndarray],
    levels: List[str],
) -> Tuple[List[int], List[float]]:
    """
    Unconstrained per-level argmax.
    returns:
      ids    = chosen class id per level
      raw_ps = raw softmax prob for chosen id
    """
    ids, raw_ps = [], []
    for li, lvl in enumerate(levels):
        probs = probs_per_level[li]
        j = int(np.argmax(probs))
        p = float(probs[j])
        ids.append(j); raw_ps.append(p)
    return ids, raw_ps

def decode_hierarchy_for_one_sample(
    probs_per_level: List[np.ndarray],
    levels: List[str],
    children_maps: Optional[dict]
) -> Tuple[List[int], List[float], List[float]]:
    """
    probs_per_level: list of arrays (C_lvl,) in SAME order as levels
    returns:
      ids      = chosen class id per level (may stop early if no valid children)
      raw_ps   = raw softmax prob for chosen id
      cond_ps  = conditional prob among allowed children
    """
    ids, raw_ps, cond_ps = [], [], []

    prev_lvl = None
    prev_id = None

    for li, lvl in enumerate(levels):
        probs = probs_per_level[li]

        if (children_maps is None) or (prev_lvl is None):
            j = int(np.argmax(probs))
            p = float(probs[j])
            ids.append(j); raw_ps.append(p); cond_ps.append(p)
            prev_lvl, prev_id = lvl, j
            continue

        allowed = children_maps.get(prev_lvl, {}).get(lvl, {}).get(str(prev_id), [])
        if not allowed:
            # stop to avoid invalid lineage
            break

        j, p, cp = constrained_argmax(probs, allowed)
        ids.append(j); raw_ps.append(p); cond_ps.append(cp)
        prev_lvl, prev_id = lvl, j

    return ids, raw_ps, cond_ps

# ---------------------------
# Predictor builder
# ---------------------------

def build_predictors(cfg) -> Tuple[
    Callable[[np.ndarray], List[Dict[str, Tuple[str, float]]]],
    Callable[[np.ndarray], List[Dict[str, Tuple[str, float]]]],
    List[str],
    Dict[str,int],
    int,
    int,
    Dict[str, List[str]],
    bool
]:
    """
    Returns:
      predict_batch_unconstrained(vectors) -> list of per-read dict {lvl: (label, conf)}
      predict_batch_constrained(vectors)   -> list of per-read dict {lvl: (label, conf)}  (only if children_maps exists)
      levels, vocab_index, k, seq_len, classes, has_children_maps
    """
    pre_cfg = cfg["preprocess"]
    pred_cfg = cfg["predict"]

    data_dir = pre_cfg["preprocessed_dir"]
    model_path = pred_cfg["model_path"]

    with open(os.path.join(data_dir, "taxonomy_config.json")) as f:
        config = json.load(f)
    with open(os.path.join(data_dir, "vocab_index.json")) as f:
        vocab_index = json.load(f)

    k = config["k"]
    seq_len = config["seq_len"]
    taxonomic_levels = config["taxonomic_levels"]
    children_maps = load_children_maps(data_dir)
    has_children_maps = children_maps is not None

    # Load encoders once; replace inverse_transform with direct classes_ lookup
    label_encoders = {
        lvl: joblib.load(os.path.join(data_dir, f"label_encoder_{lvl.lower()}.pkl"))
        for lvl in taxonomic_levels
    }
    classes = {lvl: enc.classes_.tolist() for lvl, enc in label_encoders.items()}

    model = load_model(model_path)

    def predict_batch_unconstrained(vectors: np.ndarray) -> List[Dict[str, Tuple[str, float]]]:
        preds = model.predict(vectors, verbose=0)  # list of arrays [B, C_lvl]
        if not isinstance(preds, list):
            preds = [preds]

        B = vectors.shape[0]
        out: List[Dict[str, Tuple[str, float]]] = []

        for i in range(B):
            probs_per_level = [preds[li][i] for li in range(len(taxonomic_levels))]
            chosen_ids, raw_ps = decode_unconstrained_for_one_sample(probs_per_level, taxonomic_levels)

            row = {}
            for li, lvl in enumerate(taxonomic_levels):
                idx = int(chosen_ids[li])
                conf = float(raw_ps[li])
                row[lvl] = (classes[lvl][idx], conf)
            out.append(row)

        return out

    def predict_batch_constrained(vectors: np.ndarray) -> List[Dict[str, Tuple[str, float]]]:
        """
        If children_maps exists:
          - choose hierarchy-consistent labels where possible
          - keep conf = raw softmax prob for selected label (same meaning as unconstrained)
          - if decode stops early for a read, fill remaining levels with unconstrained argmax (to keep CSV columns filled)
        If children_maps does not exist:
          - fall back to unconstrained
        """
        preds = model.predict(vectors, verbose=0)
        if not isinstance(preds, list):
            preds = [preds]

        B = vectors.shape[0]
        out: List[Dict[str, Tuple[str, float]]] = []

        for i in range(B):
            probs_per_level = [preds[li][i] for li in range(len(taxonomic_levels))]

            if not has_children_maps:
                chosen_ids, raw_ps = decode_unconstrained_for_one_sample(probs_per_level, taxonomic_levels)
                row = {}
                for li, lvl in enumerate(taxonomic_levels):
                    idx = int(chosen_ids[li])
                    conf = float(raw_ps[li])
                    row[lvl] = (classes[lvl][idx], conf)
                out.append(row)
                continue

            chosen_ids, raw_ps, _cond_ps = decode_hierarchy_for_one_sample(
                probs_per_level, taxonomic_levels, children_maps
            )

            row = {}
            # Fill decoded levels
            for li, lvl in enumerate(taxonomic_levels[:len(chosen_ids)]):
                idx = int(chosen_ids[li])
                conf = float(raw_ps[li])
                row[lvl] = (classes[lvl][idx], conf)

            # Fill remaining with unconstrained argmax (keeps CSV complete)
            if len(chosen_ids) < len(taxonomic_levels):
                for li in range(len(chosen_ids), len(taxonomic_levels)):
                    lvl = taxonomic_levels[li]
                    probs = probs_per_level[li]
                    idx = int(np.argmax(probs))
                    conf = float(probs[idx])
                    row[lvl] = (classes[lvl][idx], conf)

            out.append(row)

        return out

    return (
        predict_batch_unconstrained,
        predict_batch_constrained,
        taxonomic_levels,
        vocab_index,
        k,
        seq_len,
        classes,
        has_children_maps
    )

# ---------------------------
# Streaming writers
# ---------------------------

def ensure_parent(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

def write_header_if_needed(csv_path: str, levels: List[str]):
    need_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    if need_header:
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f)
            header = ["sample-id", "read-id"] + [lvl.lower() for lvl in levels] + [f"{lvl.lower()}_conf" for lvl in levels]
            w.writerow(header)

def append_rows(csv_path: str, rows: List[Dict[str, Any]], levels: List[str]):
    with open(csv_path, 'a', newline='') as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow(
                [r["sample-id"], r["read-id"]] +
                [r[lvl.lower()] for lvl in levels] +
                [r[f"{lvl.lower()}_conf"] for lvl in levels]
            )

# ---------------------------
# Readers (manifest / fasta / fastq) -> batched prediction
# ---------------------------

def predict_from_manifest(manifest_path: str,
                          output_csv: str,
                          predict_batch: Callable[[np.ndarray], List[Dict[str, Tuple[str,float]]]],
                          levels: List[str],
                          vocab_index: Dict[str,int],
                          k: int,
                          seq_len: int,
                          batch_size: int,
                          n_jobs: int):
    manifest = pd.read_csv(manifest_path, sep=None, engine="python")
    if "direction" in manifest.columns:
        manifest = manifest[manifest["direction"] == "forward"]

    ensure_parent(output_csv)
    write_header_if_needed(output_csv, levels)

    total = 0
    for _, row in manifest.iterrows():
        sample_id = row["sample-id"]
        filepath = row["absolute-filepath"]
        print(f"Sample: {sample_id}")

        opener = gzip.open if filepath.endswith(".gz") else open
        with opener(filepath, "rt") as handle:
            for records in batched(SeqIO.parse(handle, "fastq"), batch_size):
                seqs = [str(r.seq) for r in records]
                X = vectorize_batch(seqs, vocab_index, k, seq_len, n_jobs=n_jobs)
                preds = predict_batch(X)

                out_rows = []
                for r, pred in zip(records, preds):
                    out = {"sample-id": sample_id, "read-id": r.id}
                    for lvl in levels:
                        out[lvl.lower()] = pred[lvl][0]
                        out[f"{lvl.lower()}_conf"] = round(pred[lvl][1], 4)
                    out_rows.append(out)

                append_rows(output_csv, out_rows, levels)
                total += len(records)
                if total % (batch_size * 10) == 0:
                    print(f"  ...{total} reads processed")

    print(f"Saved predictions to {output_csv} (total reads: {total})")

def predict_from_fasta(fasta_path: str,
                       output_csv: str,
                       predict_batch: Callable[[np.ndarray], List[Dict[str, Tuple[str,float]]]],
                       levels: List[str],
                       vocab_index: Dict[str,int],
                       k: int,
                       seq_len: int,
                       batch_size: int,
                       n_jobs: int,
                       mapping_file: Optional[str] = None):
    mapping = load_mapping(mapping_file)
    ensure_parent(output_csv)
    write_header_if_needed(output_csv, levels)

    opener = gzip.open if fasta_path.endswith(".gz") else open
    total = 0
    with opener(fasta_path, "rt") as handle:
        for records in batched(SeqIO.parse(handle, "fasta"), batch_size):
            seqs = [str(r.seq) for r in records]
            X = vectorize_batch(seqs, vocab_index, k, seq_len, n_jobs=n_jobs)
            preds = predict_batch(X)

            out_rows = []
            for r, pred in zip(records, preds):
                sample_id = mapping.get(r.id, "NA")
                out = {"sample-id": sample_id, "read-id": r.id}
                for lvl in levels:
                    out[lvl.lower()] = pred[lvl][0]
                    out[f"{lvl.lower()}_conf"] = round(pred[lvl][1], 4)
                out_rows.append(out)

            append_rows(output_csv, out_rows, levels)
            total += len(records)
            if total % (batch_size * 10) == 0:
                print(f"  ...{total} reads processed")

    print(f"Saved predictions to {output_csv} (total reads: {total})")

def predict_from_fastq(fastq_path: str,
                       output_csv: str,
                       predict_batch: Callable[[np.ndarray], List[Dict[str, Tuple[str,float]]]],
                       levels: List[str],
                       vocab_index: Dict[str,int],
                       k: int,
                       seq_len: int,
                       batch_size: int,
                       n_jobs: int):
    ensure_parent(output_csv)
    write_header_if_needed(output_csv, levels)

    opener = gzip.open if fastq_path.endswith(".gz") else open
    total = 0
    with opener(fastq_path, "rt") as handle:
        for records in batched(SeqIO.parse(handle, "fastq"), batch_size):
            seqs = [str(r.seq) for r in records]
            X = vectorize_batch(seqs, vocab_index, k, seq_len, n_jobs=n_jobs)
            preds = predict_batch(X)

            out_rows = []
            for r, pred in zip(records, preds):
                out = {"sample-id": "NA", "read-id": r.id}
                for lvl in levels:
                    out[lvl.lower()] = pred[lvl][0]
                    out[f"{lvl.lower()}_conf"] = round(pred[lvl][1], 4)
                out_rows.append(out)

            append_rows(output_csv, out_rows, levels)
            total += len(records)
            if total % (batch_size * 10) == 0:
                print(f"  ...{total} reads processed")

    print(f"Saved predictions to {output_csv} (total reads: {total})")

# ---------------------------
# Main
# ---------------------------

def main():
    parser = argparse.ArgumentParser(description="Fast, batched taxonomy prediction from configs.json")
    parser.add_argument("--config", default="configs.json", help="Path to configs.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pred_cfg = cfg["predict"]

    batch_size = int(pred_cfg.get("batch_size", 1))
    n_jobs = int(pred_cfg.get("n_jobs", 0))

    (
        predict_unconstrained,
        predict_constrained,
        levels,
        vocab_index,
        k,
        seq_len,
        _classes,
        has_children_maps
    ) = build_predictors(cfg)

    in_type = pred_cfg["input_type"].lower()
    in_path = pred_cfg["input_path"]
    out_path = pred_cfg["output_path"]

    # Write two outputs:
    # - unconstrained always
    # - constrained only if children_maps exists
    base, ext = os.path.splitext(out_path)
    out_unconstrained = f"{base}.csv"
    out_constrained   = f"{base}_constrained.csv"

    mapping_file = pred_cfg.get("mapping_file", None)

    def run_predict(output_csv: str, predictor: Callable[[np.ndarray], List[Dict[str, Tuple[str, float]]]]):
        if in_type == "manifest":
            predict_from_manifest(in_path, output_csv, predictor, levels, vocab_index, k, seq_len, batch_size, n_jobs)
        elif in_type == "fasta":
            predict_from_fasta(in_path, output_csv, predictor, levels, vocab_index, k, seq_len, batch_size, n_jobs, mapping_file=mapping_file)
        elif in_type == "fastq":
            predict_from_fastq(in_path, output_csv, predictor, levels, vocab_index, k, seq_len, batch_size, n_jobs)
        else:
            raise ValueError(f"Unsupported input_type '{in_type}'. Use 'manifest', 'fastq', or 'fasta'.")

    print(f"[Run] Writing unconstrained predictions -> {out_unconstrained}")
    run_predict(out_unconstrained, predict_unconstrained)

    if has_children_maps:
        print(f"[Run] Writing constrained predictions -> {out_constrained}")
        run_predict(out_constrained, predict_constrained)
    else:
        print("[Skip] No children_maps.json found; constrained CSV not produced.")

if __name__ == "__main__":
    main()