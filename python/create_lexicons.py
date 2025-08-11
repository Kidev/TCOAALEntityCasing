#!/usr/bin/env python3
"""
Generate:
  1) lexicon_basic.js    -> const LEXICON = { base: [{val, p}, ...], ... };
  2) lexicon_advanced.js -> const ADV_LEXICON = {
         base: {
            variants: { "VaRiAnT": p, ... },
            prev:     { "BOS": { "VaRiAnT": p, ... }, "<prev>": {...}, ... },
            next:     { "EOS": { "VaRiAnT": p, ... }, "<next>": {...}, ... },
            prevNext: { "BOS|EOS": { "VaRiAnT": p, ... }, "the|soul": {...}, ... }
         }, ...
     };

Usage:
  python build_entity_lexicons.py --input /path/to/entity.txt --outdir ./out
"""
import argparse
import json
import math
import os
import re
from collections import defaultdict, Counter

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?", re.UNICODE)
# Sentence boundary tokens reset prev/next context
SENT_BOUNDARY_RE = re.compile(r"[.!?]+|[\r\n]+")

def tokenize_sentences(text: str):
    """
    Return list of sentences; each sentence is a list of word tokens (original casing).
    Sentence boundaries: . ! ? or newline.
    """
    sentences = []
    current = []

    # Iterate through text, splitting on sentence boundaries but preserving words
    idx = 0
    for m in SENT_BOUNDARY_RE.finditer(text):
        chunk = text[idx:m.start()]
        idx = m.end()

        # Extract words in this chunk
        for w in WORD_RE.finditer(chunk):
            current.append(w.group(0))

        # Boundary -> end current sentence (if non-empty)
        if current:
            sentences.append(current)
            current = []

    # Tail
    tail = text[idx:]
    if tail:
        for w in WORD_RE.finditer(tail):
            current.append(w.group(0))
    if current:
        sentences.append(current)

    return sentences

def normalize_counts(counts: dict):
    total = sum(counts.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in counts.items()}

def round_probs(d: dict, ndigits: int = 6):
    return {k: (round(v, ndigits) if isinstance(v, float) else v) for k, v in d.items()}

def build_lexicons(sentences):
    # Data structures
    # Basic: base -> Counter(variant)
    var_counts = defaultdict(Counter)

    # Advanced:
    # base -> prev_base -> Counter(variant)
    prev_counts = defaultdict(lambda: defaultdict(Counter))
    # base -> next_base -> Counter(variant)
    next_counts = defaultdict(lambda: defaultdict(Counter))
    # base -> (prev_base, next_base) -> Counter(variant)
    bicontext_counts = defaultdict(lambda: defaultdict(Counter))

    for sent in sentences:
        L = len(sent)
        for i, orig in enumerate(sent):
            base = orig.lower()
            prev_base = sent[i-1].lower() if i > 0 else "BOS"
            next_base = sent[i+1].lower() if i < L-1 else "EOS"

            var_counts[base][orig] += 1
            prev_counts[base][prev_base][orig] += 1
            next_counts[base][next_base][orig] += 1
            bicontext_counts[base][(prev_base, next_base)][orig] += 1

    # Convert to probabilities
    # Basic
    basic = {}
    for base, cnt in var_counts.items():
        probs = normalize_counts(cnt)
        # Sort by prob desc, then variant lexicographically for stability
        items = sorted(probs.items(), key=lambda x: (-x[1], x[0]))
        basic[base] = [{"val": v, "p": round(p, 6)} for v, p in items]

    # Advanced
    advanced = {}
    for base in var_counts.keys():
        # variants (unconditional)
        variants = round_probs(normalize_counts(var_counts[base]))
        # prev-conditioned
        prev_obj = {}
        for pbase, c in prev_counts[base].items():
            prev_obj[pbase] = round_probs(normalize_counts(c))
        # next-conditioned
        next_obj = {}
        for nbase, c in next_counts[base].items():
            next_obj[nbase] = round_probs(normalize_counts(c))
        # bi-context (prev+next)
        pn_obj = {}
        for (pbase, nbase), c in bicontext_counts[base].items():
            key = f"{pbase}|{nbase}"
            pn_obj[key] = round_probs(normalize_counts(c))

        advanced[base] = {
            "variants": variants,
            "prev": prev_obj,
            "next": next_obj,
            "prevNext": pn_obj
        }

    return basic, advanced

def write_js_lexicon_basic(basic: dict, out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated from entity.txt — basic lexicon\n")
        f.write("const LEXICON = ")
        json.dump(basic, f, ensure_ascii=False, indent=2)
        f.write(";\n\nexport default LEXICON;\n")

def write_js_lexicon_advanced(advanced: dict, out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated from entity.txt — advanced contextual lexicon\n")
        f.write("const ADV_LEXICON = ")
        json.dump(advanced, f, ensure_ascii=False, indent=2)
        f.write(";\n\nexport default ADV_LEXICON;\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to entity.txt")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--basic-name", default="lexicon_basic.js")
    ap.add_argument("--advanced-name", default="lexicon_advanced.js")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with open(args.input, "r", encoding="utf-8") as fh:
        text = fh.read()

    sentences = tokenize_sentences(text)
    basic, advanced = build_lexicons(sentences)

    write_js_lexicon_basic(basic, os.path.join(args.outdir, args.basic_name))
    write_js_lexicon_advanced(advanced, os.path.join(args.outdir, args.advanced_name))

    print(f"Wrote: {os.path.join(args.outdir, args.basic_name)}")
    print(f"Wrote: {os.path.join(args.outdir, args.advanced_name)}")

if __name__ == "__main__":
    main()
