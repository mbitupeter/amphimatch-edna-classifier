"""Load the saved AmphiMatch model and score DNA reads.

K-mer encoding matches notebooks/02_models.ipynb: orientation-invariant
6-mer frequencies (sequence + reverse complement, then L1-normalised).
"""

from __future__ import annotations

import gzip
import io
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from Bio import SeqIO

BASES = "ACGT"
COMP = str.maketrans("ACGT", "TGCA")

# Built once for k=6, the value stored in the stage-2 bundle.
_KMER_INDEX_CACHE: dict[int, dict[str, int]] = {}

FASTA_SUFFIXES = {".fa", ".fasta", ".fna", ".fas"}
FASTQ_SUFFIXES = {".fq", ".fastq"}


def kmer_index(k: int) -> dict[str, int]:
    if k not in _KMER_INDEX_CACHE:
        _KMER_INDEX_CACHE[k] = {"".join(word): i for i, word in enumerate(product(BASES, repeat=k))}
    return _KMER_INDEX_CACHE[k]


def reverse_complement(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def kmer_freq_vector(seq: str, k: int = 6) -> np.ndarray:
    """Orientation-invariant k-mer frequencies (sequence + reverse complement)."""
    index = kmer_index(k)
    seq = "".join(ch for ch in seq.upper() if ch in BASES)
    vec = np.zeros(4 ** k, dtype=np.float32)
    if len(seq) < k:
        return vec
    for s in (seq, reverse_complement(seq)):
        for i in range(len(s) - k + 1):
            j = index.get(s[i : i + k])
            if j is not None:
                vec[j] += 1.0
    total = vec.sum()
    if total > 0:
        vec /= total
    return vec


def encode_kmers(sequences, k: int = 6) -> np.ndarray:
    if len(sequences) == 0:
        return np.zeros((0, 4 ** k), dtype=np.float32)
    return np.vstack([kmer_freq_vector(s, k=k) for s in sequences])


def load_bundle(path) -> dict:
    bundle = joblib.load(path)
    if bundle.get("backend") != "sklearn":
        raise ValueError(f"Unsupported model backend: {bundle.get('backend')}")
    # Warm the k-mer index for the saved k
    kmer_index(int(bundle.get("k", 6)))
    return bundle


def _suffixes(name: str) -> tuple[str, bool]:
    raw = Path(name).name.lower()
    gzipped = raw.endswith(".gz")
    if gzipped:
        raw = raw[:-3]
    suffix = Path(raw).suffix
    return suffix, gzipped


def detect_format(filename: str) -> str:
    suffix, _ = _suffixes(filename)
    if suffix in FASTA_SUFFIXES:
        return "fasta"
    if suffix in FASTQ_SUFFIXES:
        return "fastq"
    raise ValueError(
        f"Unsupported file type: {filename}. Please upload a FASTQ or FASTA file "
        "(.fastq, .fq, .fasta, .fa, optionally .gz)."
    )


def parse_reads(data: bytes, filename: str, max_reads: int | None = None) -> pd.DataFrame:
    """Parse FASTQ/FASTA bytes into a table of id, sequence, length, mean_quality."""
    fmt = detect_format(filename)
    _, gzipped = _suffixes(filename)
    raw = gzip.decompress(data) if gzipped else data
    handle = io.StringIO(raw.decode("utf-8", errors="replace"))

    rows = []
    for i, rec in enumerate(SeqIO.parse(handle, fmt)):
        if max_reads is not None and i >= max_reads:
            break
        seq = str(rec.seq)
        mean_q = None
        if rec.letter_annotations.get("phred_quality"):
            quals = rec.letter_annotations["phred_quality"]
            if quals:
                mean_q = float(sum(quals) / len(quals))
        read_id = rec.id or f"read_{i + 1}"
        rows.append(
            {
                "read_id": read_id,
                "sequence": seq,
                "length": len(seq),
                "mean_quality": mean_q,
            }
        )
    if not rows:
        raise ValueError("No sequences were found in that file.")
    return pd.DataFrame(rows)


def parse_pasted_text(text: str) -> pd.DataFrame:
    """Accept a pasted FASTA, FASTQ, or raw DNA string (one sequence if no header)."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Paste a DNA sequence, or a FASTA / FASTQ block.")
    if text.startswith(">"):
        records = list(SeqIO.parse(io.StringIO(text), "fasta"))
        if not records:
            raise ValueError("Could not parse that FASTA text.")
        return pd.DataFrame(
            [{"read_id": r.id or f"seq_{i+1}", "sequence": str(r.seq), "length": len(r.seq), "mean_quality": None}
             for i, r in enumerate(records)]
        )
    if text.startswith("@"):
        records = list(SeqIO.parse(io.StringIO(text), "fastq"))
        if not records:
            raise ValueError("Could not parse that FASTQ text.")
        return parse_reads(text.encode("utf-8"), "pasted.fastq")
    # Raw DNA: keep letters, ignore whitespace
    seq = "".join(text.split())
    if not any(ch.upper() in BASES for ch in seq):
        raise ValueError("That text does not look like a DNA sequence.")
    return pd.DataFrame(
        [{"read_id": "pasted_sequence", "sequence": seq, "length": len(seq), "mean_quality": None}]
    )


def predict_reads(
    reads: pd.DataFrame,
    bundle: dict,
    threshold: float | None = None,
    top_k: int = 3,
    batch_size: int = 256,
    progress=None,
) -> pd.DataFrame:
    """Score each read. `progress` is an optional callable(done, total)."""
    if reads.empty:
        raise ValueError("No reads to score.")
    threshold = bundle["unknown_threshold"] if threshold is None else float(threshold)
    top_k = max(1, min(int(top_k), len(bundle["label_encoder"].classes_)))
    k = int(bundle.get("k", 6))
    encoder = bundle["label_encoder"]
    names = [bundle["common_names"][s] for s in encoder.classes_]
    model = bundle["sklearn_model"]
    sequences = reads["sequence"].tolist()
    n = len(sequences)
    proba_parts = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        X = encode_kmers(sequences[start:end], k=k)
        proba_parts.append(model.predict_proba(X))
        if progress is not None:
            progress(end, n)
    proba = np.vstack(proba_parts)

    rows = []
    for i, p in enumerate(proba):
        order = np.argsort(p)[::-1][:top_k]
        conf = float(p.max())
        rec = {
            "read_id": reads.iloc[i]["read_id"],
            "length": int(reads.iloc[i]["length"]),
            "pred_species": names[int(p.argmax())],
            "confidence": conf,
            "possible_unknown": bool(conf < threshold),
        }
        if "mean_quality" in reads.columns:
            rec["mean_quality"] = reads.iloc[i]["mean_quality"]
        for rank, j in enumerate(order, start=1):
            rec[f"top{rank}"] = names[int(j)]
            rec[f"top{rank}_p"] = float(p[j])
        rows.append(rec)
    return pd.DataFrame(rows)
