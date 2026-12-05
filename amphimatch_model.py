"""Per-file analysis helpers used by the Streamlit UI.

The model and the k-mer encoder come from this project's existing code:
`src/predict.py` and `models/amphimatch_best.joblib`. Nothing is retrained here.

Predictions are logistic regression on orientation-invariant 6-mer frequencies
(4096 features, sequence + reverse complement, L1-normalised). The UI shows one
confidence per prediction (the model's top probability) and flags a file for
review when the mean confidence of its top species is below 57% (threshold 0.57).
"""

from __future__ import annotations

import gzip
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.predict import encode_kmers, load_bundle as _load_bundle

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "amphimatch_best.joblib"

BASES = "ACGT"
K = 6
REVIEW_THRESHOLD = 57.0  # percent; the saved bundle's validation-chosen unknown threshold is 0.57

# --- Read filter applied before the file-level vote (the model itself is unchanged) -----------------
# Raw FASTQ files contain a lot of non-amphibian DNA (reads from 6 bp to >7,000 bp). Every read the
# model sees gets one of the 3 labels, so junk reads can outvote the real amphibian reads.
#
# Length window: min-max length of the lab-labelled reads of the 3 model species
# (data/tables/labelled_length_stats.csv: Rana luteiventris min 81 bp, Anaxyrus boreas max 373 bp).
# The min-max range keeps every labelled read; the 1st-99th percentile (266-311 bp) would drop
# real short Rana / Lithobates reads.
MIN_READ_LEN = 81
MAX_READ_LEN = 373
# Per-read confidence cutoff (%): the lowest top-probability on the 921 held-out test reads is 76.2%,
# so 75% keeps every test read while dropping the low-confidence reads the model does not recognise.
MIN_READ_CONFIDENCE = 75.0

# The three species the lab data (and therefore the model) covers: (common name, scientific name).
SPECIES = {
    "Anaxyrus boreas": ("Western Toad", "Anaxyrus boreas"),
    "Lithobates sylvaticus": ("Wood Frog", "Lithobates sylvaticus"),
    "Rana luteiventris": ("Columbia Spotted Frog", "Rana luteiventris"),
}


@dataclass
class FastqRead:
    id: str
    seq: str


def is_fastq_name(name: str) -> bool:
    return re.search(r"\.(fastq|fq)(\.gz)?$", name, re.I) is not None


def parse_fastq(data: bytes, name: str = "") -> list[FastqRead]:
    """Parse FASTQ the same way as the Figma template: 4-line records, '@' header, first token is the id."""
    if name.lower().endswith(".gz"):
        data = gzip.decompress(data)
    lines = data.decode("utf-8", errors="replace").splitlines()
    reads: list[FastqRead] = []
    for i in range(0, len(lines) - 1, 4):
        header, seq = lines[i], lines[i + 1]
        if not header or not header.startswith("@"):
            continue
        parts = header[1:].split()
        reads.append(FastqRead(parts[0] if parts else "", seq.strip().upper()))
    return reads


def load_bundle(path: Path = MODEL_PATH) -> dict:
    bundle = _load_bundle(path)
    if int(bundle.get("k", K)) != K:
        raise ValueError("Unexpected AmphiMatch model bundle")
    return bundle


@dataclass
class ReadPrediction:
    read_id: str
    scientific: str
    length: int
    confidence: float  # percent, the model's top probability (one score per read)


@dataclass
class Analysis:
    n_reads: int
    n_used: int  # reads kept by the length window + confidence cutoff (what the result is based on)
    n_skipped: int  # reads with fewer than 6 usable bases (cannot be scored)
    top_common: str
    top_scientific: str
    top_share: float
    top_score: float  # mean confidence (%) over the kept reads predicted as the top species
    length_mode: int | None  # None when no reads survive the filter
    length_min: int | None
    length_max: int | None
    review_reads: int  # reads whose own confidence is below the threshold (informational)


def predict_file_reads(
    reads: list[FastqRead], bundle: dict, batch_size: int = 512
) -> tuple[list[ReadPrediction], int]:
    scorable = [r for r in reads if sum(ch in BASES for ch in r.seq) >= K]
    skipped = len(reads) - len(scorable)
    classes = [str(c) for c in bundle["label_encoder"].classes_]
    model = bundle["sklearn_model"]
    out: list[ReadPrediction] = []
    for start in range(0, len(scorable), batch_size):
        chunk = scorable[start : start + batch_size]
        X = encode_kmers([r.seq for r in chunk], k=int(bundle.get("k", K)))
        proba = model.predict_proba(X)
        for r, p in zip(chunk, proba):
            out.append(ReadPrediction(r.id, classes[int(p.argmax())], len(r.seq), float(p.max()) * 100.0))
    return out, skipped


NO_READS_LABEL = "No amphibian-like reads found"


def analyze(reads: list[FastqRead], bundle: dict) -> Analysis:
    preds, skipped = predict_file_reads(reads, bundle)
    kept = [
        p
        for p in preds
        if MIN_READ_LEN <= p.length <= MAX_READ_LEN and p.confidence >= MIN_READ_CONFIDENCE
    ]
    if not kept:
        return Analysis(
            n_reads=len(reads), n_used=0, n_skipped=skipped, top_common=NO_READS_LABEL, top_scientific="",
            top_share=0.0, top_score=0.0, length_mode=None, length_min=None, length_max=None, review_reads=0,
        )
    counts = Counter(p.scientific for p in kept)
    top_sci = max(counts, key=lambda s: counts[s])  # most common prediction (first seen wins ties)
    top = [p for p in kept if p.scientific == top_sci]
    top_score = sum(p.confidence for p in top) / len(top)
    len_counts = Counter(p.length for p in kept)
    mode = max(len_counts, key=lambda l: len_counts[l])
    lens = [p.length for p in kept]
    common, sci = SPECIES[top_sci]
    return Analysis(
        n_reads=len(reads),
        n_used=len(kept),
        n_skipped=skipped,
        top_common=common,
        top_scientific=sci,
        top_share=len(top) / len(kept),
        top_score=top_score,
        length_mode=mode,
        length_min=min(lens),
        length_max=max(lens),
        review_reads=sum(p.confidence < REVIEW_THRESHOLD for p in kept),
    )
