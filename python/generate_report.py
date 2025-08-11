#!/usr/bin/env python3
"""
Entity casing analysis + lexicon stats + interactive translator page + CLI translator

Generates:
- CSVs and plots from entity.txt (letters, positions, word-length, per-base variants)
- HTML:
  * index.html (overview + links)
  * word_variants_report.html (tables + per-base bar charts)
  * translator.html (client-side interactive translator using the advanced lexicon)
- Optional lexicon-derived stats/plots if --lex-basic / --lex-adv are provided
- Optional CLI "auto entity translate" using the advanced lexicon

Usage examples:
  python stats.py entity.txt --outdir out
  python stats.py entity.txt --outdir out --lex-basic out/lexicon_basic.js --lex-adv out/lexicon_advanced.js
  python stats.py entity.txt --outdir out --lex-adv out/lexicon_advanced.js --auto-translate --mode argmax
  python stats.py entity.txt --outdir out --lex-adv out/lexicon_advanced.js --mode sample --seed 42 --input "You will see the tar soul."
"""

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

WORD_RE = re.compile(r"[A-Za-z0-9']+")
SENT_BOUNDARY_RE = re.compile(r"[.!?]+|[\r\n]+")

plt.style.use('dark_background')

def iter_words(lines):
    """Yield tokens (words) as they appear; keep digits (e.g., 's0uL')."""
    for line in lines:
        for m in WORD_RE.finditer(line):
            yield m.group(0)

def split_sentences(text: str) -> List[List[str]]:
    """Split into sentences (list of list of original-cased words)."""
    sentences = []
    current = []
    idx = 0
    for m in SENT_BOUNDARY_RE.finditer(text):
        chunk = text[idx:m.start()]
        idx = m.end()
        for w in WORD_RE.finditer(chunk):
            current.append(w.group(0))
        if current:
            sentences.append(current)
            current = []
    tail = text[idx:]
    if tail:
        for w in WORD_RE.finditer(tail):
            current.append(w.group(0))
    if current:
        sentences.append(current)
    return sentences

def is_letter(c):
    return ('A' <= c <= 'Z') or ('a' <= c <= 'z')

def analyze_text(words):
    letter_upper = Counter()
    letter_lower = Counter()
    pos_upper = Counter()   # position -> uppercase count
    pos_total = Counter()   # position -> total letters
    base_total = Counter()
    base_variant_counts = defaultdict(Counter)
    token_upper_ratio = []
    length_upper = Counter()  # length -> uppercase letters across tokens
    length_total = Counter()  # length -> total letters across tokens

    for tok in words:
        base = tok.lower()
        base_total[base] += 1
        base_variant_counts[base][tok] += 1

        letters_in_tok = [c for c in tok if is_letter(c)]
        L = len(letters_in_tok)
        if L > 0:
            up_count = sum(1 for c in letters_in_tok if c.isupper())
            token_upper_ratio.append(up_count / L)
            length_upper[L] += up_count
            length_total[L] += L

        pos = 1
        for c in tok:
            if not is_letter(c):
                continue
            cl = c.lower()
            if c.isupper():
                letter_upper[cl] += 1
                pos_upper[pos] += 1
            else:
                letter_lower[cl] += 1
            pos_total[pos] += 1
            pos += 1

    letters = [chr(ord('a') + i) for i in range(26)]
    df_letters = pd.DataFrame([{
        'letter': ch,
        'upper': letter_upper[ch],
        'lower': letter_lower[ch],
        'total': letter_upper[ch] + letter_lower[ch],
        'p_upper': (letter_upper[ch] / (letter_upper[ch] + letter_lower[ch])) if (letter_upper[ch] + letter_lower[ch]) else np.nan,
        'p_lower': (letter_lower[ch] / (letter_upper[ch] + letter_lower[ch])) if (letter_upper[ch] + letter_lower[ch]) else np.nan
    } for ch in letters]).sort_values('letter').reset_index(drop=True)

    max_pos = max(pos_total.keys()) if pos_total else 0
    df_pos = pd.DataFrame([{
        'position': p,
        'upper': pos_upper[p],
        'total': pos_total[p],
        'p_upper': (pos_upper[p] / pos_total[p]) if pos_total[p] else np.nan
    } for p in range(1, max_pos + 1)])

    # Full variant list for each base word, ordered by probability within base
    rows = []
    for base, variants in base_variant_counts.items():
        tot = base_total[base]
        for var, cnt in variants.items():
            rows.append({
                'base': base,
                'variant': var,
                'count': cnt,
                'prob': cnt / tot if tot else np.nan,
                'total_for_base': tot
            })
    df_variants = (pd.DataFrame(rows)
                   .sort_values(['base', 'prob', 'count'], ascending=[True, False, False])
                   .reset_index(drop=True))

    df_len = pd.DataFrame([{
        'word_letter_len': L,
        'total_letters': length_total[L],
        'uppercase_letters': length_upper[L],
        'p_upper': (length_upper[L] / length_total[L]) if length_total[L] else np.nan
    } for L in sorted(length_total.keys())])

    df_tok_ratio = pd.DataFrame({'uppercase_ratio_per_token': token_upper_ratio})

    return {
        'df_letters': df_letters,
        'df_pos': df_pos,
        'df_variants': df_variants,
        'df_len': df_len,
        'df_tok_ratio': df_tok_ratio
    }

def plot_letter_probs(df_letters, out_png):
    plt.figure(figsize=(10, 4))
    plt.bar(df_letters['letter'], df_letters['p_upper'])
    plt.title('Uppercase probability by Letter')
    plt.xlabel('Letter')
    plt.ylabel('Uppercase probability')
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def plot_position_heatmap(df_pos, out_png, cap_pos=30):
    if df_pos.empty:
        return
    max_pos = int(df_pos['position'].max())
    xs = list(range(1, min(max_pos, cap_pos) + 1))
    probs = []
    for p in xs:
        row = df_pos[df_pos['position'] == p]
        probs.append(float(row['p_upper'].iloc[0]) if not row.empty else np.nan)
    if max_pos > cap_pos:
        mask = (df_pos['position'] > cap_pos)
        if mask.any():
            up = df_pos.loc[mask, 'upper'].sum()
            tot = df_pos.loc[mask, 'total'].sum()
            probs.append((up / tot) if tot else np.nan)
            xs.append(cap_pos + 1)
    mat = np.array([probs])
    plt.figure(figsize=(12, 1.8))
    plt.imshow(mat, aspect='auto', interpolation='nearest', cmap='Wistia')
    plt.yticks([0], ['Uppercase probability given Position'])
    labels = [str(p) if p <= cap_pos else f"{cap_pos}+" for p in xs]
    plt.xticks(list(range(len(xs))), labels)
    plt.title('Uppercase Probability by Position in word')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def plot_token_ratio_hist(df_tok_ratio, out_png, bins=20):
    if df_tok_ratio.empty:
        return
    plt.figure(figsize=(6, 4))
    plt.hist(df_tok_ratio['uppercase_ratio_per_token'].dropna().values, bins=bins)
    plt.title('Distribution: Uppercase ratio per Token')
    plt.xlabel('Uppercase ratio (letters only)')
    plt.ylabel('Token count')
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def plot_upper_by_wordlen(df_len, out_png):
    if df_len.empty:
        return
    plt.figure(figsize=(6, 4))
    plt.plot(df_len['word_letter_len'], df_len['p_upper'], marker='o')
    plt.title('Uppercase probability vs Word letter length')
    plt.xlabel('Word length (letters only)')
    plt.ylabel('Uppercase probability')
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def plot_word_variant_bars(df_variants: pd.DataFrame, outdir: str,
                           top_bases: int = 30,
                           top_k_per_base: int = 10):
    """
    Save one PNG per base word (top by total occurrences) with a horizontal bar chart of variant probabilities.
    """
    ensure_outdir(os.path.join(outdir, "word_variants"))
    base_totals = (df_variants[['base','total_for_base']]
                   .drop_duplicates()
                   .sort_values('total_for_base', ascending=False)
                   .head(top_bases))
    for _, row in base_totals.iterrows():
        base = row['base']
        tot = int(row['total_for_base'])
        grp = (df_variants[df_variants['base'] == base]
               .sort_values(['prob','count'], ascending=[False, False])
               .head(top_k_per_base))
        if grp.empty:
            continue
        plt.figure(figsize=(8, max(2, 0.45 * len(grp))))
        y = list(reversed(grp['variant'].tolist()))
        x = list(reversed(grp['prob'].tolist()))
        plt.barh(y, x)
        plt.xlabel('Probability (within base)')
        plt.title(f"Variants for '{base}' (total {tot})")
        plt.tight_layout()
        out_png = os.path.join(outdir, "word_variants", f"variants_{base}.png")
        plt.savefig(out_png, dpi=150)
        plt.close()

def ascii_bar(p: float, width: int = 22, char: str = '█') -> str:
    n = int(round((0 if np.isnan(p) else p) * width))
    return char * n + ' ' * (width - n)

def fmt_pct(p):
    return "nan" if (p is None or (isinstance(p, float) and np.isnan(p))) else f"{p*100:6.2f}%"

def print_letter_probs_pretty(df_letters: pd.DataFrame):
    print("\n=== Per-letter Uppercase probability ===")
    print("Explanation: For each letter a–z, how often it appears uppercase in the Entity's speech.")
    print(f"{'letter':<6} {'p_upper':>8}  {'upper':>6} {'total':>6}  bar")
    print("-" * 54)
    for _, r in df_letters.iterrows():
        bar = ascii_bar(float(r['p_upper']) if not np.isnan(r['p_upper']) else np.nan)
        print(f"{r['letter']:<6} {fmt_pct(r['p_upper']):>8}  {int(r['upper']):6d} {int(r['total']):6d}  {bar}")

def print_pos_probs_pretty(df_pos: pd.DataFrame, cap_pos_print: int = 30):
    print("\n=== Uppercase probability by position in word ===")
    print("Explanation: Uppercase probability for the letter at a given position in a word (1 = first letter).")
    print(f"{'pos':>3} {'p_upper':>8}  {'upper':>6} {'total':>6}  bar")
    print("-" * 54)
    if df_pos.empty:
        print("(no data)")
        return
    maxp = int(df_pos['position'].max())
    for p in range(1, min(maxp, cap_pos_print) + 1):
        r = df_pos[df_pos['position'] == p].iloc[0]
        bar = ascii_bar(float(r['p_upper']) if not np.isnan(r['p_upper']) else np.nan)
        print(f"{p:>3d} {fmt_pct(r['p_upper']):>8}  {int(r['upper']):6d} {int(r['total']):6d}  {bar}")
    if maxp > cap_pos_print:
        mask = df_pos['position'] > cap_pos_print
        up = int(df_pos.loc[mask, 'upper'].sum())
        tot = int(df_pos.loc[mask, 'total'].sum())
        pu = (up / tot) if tot else np.nan
        print(f" {cap_pos_print:+>3} {fmt_pct(pu):>8}  {up:6d} {tot:6d}  {ascii_bar(pu)}   (positions > {cap_pos_print})")

def print_len_probs_pretty(df_len: pd.DataFrame):
    print("\n=== Uppercase probability vs Word Length ===")
    print("Explanation: How uppercase probability changes with word letter-length.")
    if df_len.empty:
        print("(no data)")
        return
    print(f"{'len':>3} {'p_upper':>8}  {'upper':>6} {'total':>6}  bar")
    print("-" * 54)
    for _, r in df_len.sort_values('word_letter_len').iterrows():
        pu = float(r['p_upper']) if not np.isnan(r['p_upper']) else np.nan
        print(f"{int(r['word_letter_len']):>3d} {fmt_pct(pu):>8}  {int(r['uppercase_letters']):6d} {int(r['total_letters']):6d}  {ascii_bar(pu)}")

def print_tok_ratio_summary(df_tok_ratio: pd.DataFrame):
    print("\n=== Uppercase Ratio per Token (Histogram source data) ===")
    print("Explanation: Each token's fraction of uppercase letters; used for distribution histogram.")
    if df_tok_ratio.empty:
        print("(no data)")
        return
    desc = df_tok_ratio['uppercase_ratio_per_token'].describe()
    print(desc.to_string())

def print_word_variants_pretty(df_variants: pd.DataFrame,
                               min_base_total: int = 1,
                               top_bases: int = 1000,
                               top_k_per_base: int = 1000):
    """Bases sorted by total frequency; for each base: rank, variant, prob, count, ascii bar."""
    base_totals = (df_variants[['base','total_for_base']]
                   .drop_duplicates()
                   .sort_values('total_for_base', ascending=False))
    shown = 0
    for _, row in base_totals.iterrows():
        base = row['base']
        tot = int(row['total_for_base'])
        if tot < min_base_total:
            continue
        group = (df_variants[df_variants['base'] == base]
                 .sort_values(['prob','count'], ascending=[False, False])
                 .head(top_k_per_base))
        if group.empty:
            continue
        shown += 1
        if shown == 1:
            print("\n=== Word casing variants ===")
            print("Explanation: For each base word, all observed casing variants sorted by probability.\n"
                  "Columns: rk, variant (exact writing), prob (within base), count, bar.")
        print(f"\nBase: {base}  ({tot})")
        print(f"{'rk':>2}  {'variant':<24} {'prob':>7} {'count':>7}  {'bar'}")
        print("-" * 64)
        for rk, (_, r) in enumerate(group.iterrows(), start=1):
            pu = float(r['prob'])
            print(f"{rk:>2}  {r['variant']:<24} {fmt_pct(pu):>7} {int(r['count']):7d}  {ascii_bar(pu)}")
        if shown >= top_bases:
            break

def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)

def generate_word_variants_html(df_variants: pd.DataFrame, outdir: str,
                                top_bases: int = 1000, top_k_per_base: int = 1000, min_variants: int = 1):
    """Per-base table + bar chart (PNG) side-by-side, image vertically centered.
       Only shows bases with at least min_variants distinct casing variants by default."""
    ensure_outdir(outdir)
    html_path = os.path.join(outdir, "word_variants_report.html")

    base_nvars = (df_variants.groupby('base')['variant']
                  .nunique()
                  .reset_index(name='n_variants'))
    eligible_bases = base_nvars[base_nvars['n_variants'] >= min_variants]['base']

    base_totals = (df_variants[df_variants['base'].isin(eligible_bases)][['base','total_for_base']]
                   .drop_duplicates()
                   .sort_values('total_for_base', ascending=False)
                   .head(top_bases))

    lines = []
    lines.append("<!doctype html><html><head><meta charset='utf-8'>")
    lines.append("<title>Word casing variants</title>")
    lines.append("<link href=\"style.css\" rel=\"stylesheet\">")
    lines.append("""
<style>
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, Arial, sans-serif; margin: 20px; }
h1 { margin-bottom: 0.3em; }
h2 { margin: 1.6em 0 0.6em 0; }
table { border-collapse: collapse; margin: 0; }
th, td { border: 1px solid #ddd; padding: 6px 8px; font-size: 14px; text-align: left; }
th { background: #8dd3c740; }
.note { color: #666; font-size: 13px; }
.row { display: flex; vertical-align: middle; gap: 20px; } /* <-- center vertically */
.text, .viz { display: block;  vertical-align: top; }
img { max-width: 100%; height: auto; border: 1px solid #eee; display: block; vertical-align: top;}
</style>
</head><body>
<div class="controls"><button id="goback" onclick="location.href='index.html'">Go back</button></div>
<h1>Word casing variants</h1>
""")

    for _, row in base_totals.iterrows():
        base = row['base']
        tot = int(row['total_for_base'])
        grp_all = df_variants[df_variants['base'] == base].sort_values(['prob','count'], ascending=[False, False])
        if grp_all['variant'].nunique() < min_variants:
            continue
        grp = grp_all.head(top_k_per_base)

        lines.append("<div class='row'>")
        sub = grp[['variant','prob','count']].copy()
        sub['prob'] = (sub['prob'] * 100).round(2).astype(str) + '%'
        lines.append(f"<div class='text'><h2>{base} <span class='note'>({tot})</span></h2>{sub.to_html(index=False, escape=False)}</div>")

        png_rel = f"word_variants/variants_{base}.png"
        lines.append(f"<div class='viz'><img src=\"{png_rel}\" alt=\"variants {base}\"></div>")

        lines.append("</div><br/><br/>")  # end row

    lines.append("</body></html>")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return html_path

def generate_translator_html(outdir: str):
    """Create the interactive translator HTML page (client-side, dark, responsive)."""
    ensure_outdir(outdir)
    html_path = os.path.join(outdir, "translator.html")
    lines = []
    lines.append("<!doctype html><html><head><meta charset='utf-8'>")
    lines.append("<title>Entity Casing Translator</title>")
    lines.append("""<meta name="viewport" content="width=device-width, initial-scale=1">""")
    lines.append("<link href=\"style.css\" rel=\"stylesheet\">")
    lines.append("</head><body><div class='container'>")
    lines.append("""<div class="controls"><button id="goback" onclick="location.href='index.html'">Go back</button></div>""")
    lines.append("<h1>Entity Casing Translator</h1>")
    lines.append("<p class='note'>Enter text below to convert it into the <em>Entity</em> casing style. "
                 "Choose <strong>Argmax</strong> for deterministic output (most-likely variant in each context), "
                 "<strong>Sample</strong> for probabilistic output (use <em>Seed</em> for reproducibility). "
                 #"Adjust <code>prevWeight</code> / <code>nextWeight</code> to tune context influence.
                 "</p>")

    lines.append("<textarea id='inputText' placeholder='Type or paste your text here...'></textarea>")

    lines.append("<div id='output'></div></br>")

    # Live updates (no explicit Transform button)
    lines.append("""<div class="controls">
  <div><label for="mode">Mode:</label> <select id="mode"><option value="argmax">Argmax</option><option value="sample">Sample</option></select></div>
  <div><label for="seed">Seed:</label> <input id="seed" type="number" value="0" step="1" min="0" disabled></div>
 <!-- <div><label for="prevWeight">prevWeight:</label> <input id="prevWeight" type="number" value="1.0" step="0.1"></div>-->
 <!--  <div><label for="nextWeight">nextWeight:</label> <input id="nextWeight" type="number" value="1.0" step="0.1"></div>-->
</div>""")


    # Load lexicon bundle providing ADV_LEXICON (advanced) and optionally LEXICON (basic)
    lines.append("<script src='lexicon.js.min'></script>")
    lines.append("<script src='to_casing.js'></script>")

    lines.append("</div></body></html>")

    with open(html_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return html_path

def generate_overall_html(outdir: str,
                          letters_png: str,
                          pos_png: str,
                          len_png: str,
                          tok_png: str,
                          variants_report_path: str,
                          translator_path: str = None,
                          lex_sections: List[str] = None):
    """Landing page with explanations, links, and visuals."""
    ensure_outdir(outdir)
    html_path = os.path.join(outdir, "index.html")
    rel = lambda p: os.path.relpath(p, outdir)
    lines = []
    lines.append("<!doctype html><html><head><meta charset='utf-8'>")
    lines.append("<title>The Entity casing analysis</title>")
    lines.append("<link href=\"style.css\" rel=\"stylesheet\">")
    lines.append("""
<style>
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, Arial, sans-serif; margin: 22px; line-height: 1.5; }
h1 { margin-bottom: 0.3em; }
h2 { margin: 1.6em 0 0.6em 0; }
img { max-width: 100%; height: auto; border: 1px solid #eee; }
section { margin-bottom: 24px; }
ul.links { line-height: 1.5; }
</style>
</head><body>
<h1>The Entity casing analysis</h1>
<p class="note">What are the rules behind the weird casing of the sentences from The Entity?</br>See the 'Interactive Translator' to turn your sentences into the special casing format</br>See the 'Word Variants' for all the casings probability used by The Entity in the game</p>
""")

    lines.append(
        f"""<div class="controls">
            <div>
                <button id="interactiveTranslator" onclick="location.href='{os.path.basename(translator_path)}'">
                    Interactive Translator
                </button>
               <button id="wordVariants" onclick="location.href='{os.path.basename(variants_report_path)}'">
                   Word Variants
               </button>
            </div>
        </div>"""
    )

    lines.append("<section><h2>Per-letter Uppercase probability</h2>"
                 "<p class='note'>For each letter a–z, fraction of occurrences that were uppercase.</p>"
                 f"<img src='{rel(letters_png)}' alt='letters p_upper'></section>")

    lines.append("<section><h2>Uppercase probability by Position in word</h2>"
                 "<p class='note'>Probability that a letter at position <em>k</em> in a word is uppercase; far-right bin groups long words.</p>"
                 f"<img src='{rel(pos_png)}' alt='position heatmap'></section>")

    lines.append("</body></html>")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return html_path

def save_csvs(results, outdir):
    results['df_letters'].to_csv(os.path.join(outdir, 'letters_probs.csv'), index=False)
    results['df_pos'].to_csv(os.path.join(outdir, 'position_probs.csv'), index=False)
    results['df_variants'].to_csv(os.path.join(outdir, 'word_variants_probs.csv'), index=False)
    results['df_len'].to_csv(os.path.join(outdir, 'wordlen_upper_probs.csv'), index=False)
    results['df_tok_ratio'].to_csv(os.path.join(outdir, 'token_uppercase_ratio.csv'), index=False)

def save_plots(results, outdir, pos_cap):
    letters_png = os.path.join(outdir, 'letters_p_upper.png')
    pos_png = os.path.join(outdir, 'position_heatmap.png')
    tok_png = os.path.join(outdir, 'token_upper_ratio_hist.png')
    len_png = os.path.join(outdir, 'p_upper_by_word_length.png')
    plot_letter_probs(results['df_letters'], letters_png)
    plot_position_heatmap(results['df_pos'], pos_png, cap_pos=pos_cap)
    plot_token_ratio_hist(results['df_tok_ratio'], tok_png)
    plot_upper_by_wordlen(results['df_len'], len_png)
    return letters_png, pos_png, len_png, tok_png

def _extract_js_object(js_text: str) -> str:
    """Extract the first balanced JSON object substring from a JS file like 'const X = {...}; export default X;'."""
    i = js_text.find('{')
    if i == -1:
        raise ValueError("No JSON object found in JS file.")
    depth = 0
    for j in range(i, len(js_text)):
        c = js_text[j]
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return js_text[i:j+1]
    raise ValueError("Unbalanced braces in JS file.")

def load_basic_lexicon(path: str) -> Dict[str, List[Dict[str, float]]]:
    with open(path, 'r', encoding='utf-8') as f:
        js = f.read()
    obj = json.loads(_extract_js_object(js))
    return obj  # { base: [ {val, p}, ... ], ... }

def load_advanced_lexicon(path: str) -> Dict[str, dict]:
    with open(path, 'r', encoding='utf-8') as f:
        js = f.read()
    obj = json.loads(_extract_js_object(js))
    return obj  # { base: { variants:{}, prev:{}, next:{}, prevNext:{} }, ... }

def entropy(dist: Dict[str, float]) -> float:
    """Shannon entropy in bits."""
    s = 0.0
    for p in dist.values():
        if p > 0:
            s -= p * math.log(p, 2)
    return s

def dist_from_basic_entry(entry: List[Dict[str, float]]) -> Dict[str, float]:
    return {it['val']: float(it['p']) for it in entry}

def stats_from_basic_lexicon(lex_basic: Dict[str, List[Dict[str, float]]], outdir: str):
    """Compute and plot stats from basic lexicon."""
    ensure_outdir(outdir)
    rows = []
    for base, arr in lex_basic.items():
        d = dist_from_basic_entry(arr)
        m = max(d.values()) if d else float('nan')
        H = entropy(d) if d else float('nan')
        rows.append({
            'base': base,
            'n_variants': len(d),
            'max_p': m,
            'entropy_bits': H
        })
    df = pd.DataFrame(rows).sort_values('base').reset_index(drop=True)
    df.to_csv(os.path.join(outdir, 'lex_basic_summary.csv'), index=False)

    # Plots
    plt.figure(figsize=(8, 4))
    if df['n_variants'].max() and not df.empty:
        df['n_variants'].hist(bins=range(1, int(df['n_variants'].max())+2))
    plt.title('Basic lexicon: #variants per base')
    plt.xlabel('#variants')
    plt.ylabel('count of bases')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'lex_basic_variants_per_base.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    df['max_p'].hist(bins=20)
    plt.title('Basic lexicon: distribution of max probability per base')
    plt.xlabel('max p')
    plt.ylabel('count of bases')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'lex_basic_max_p_hist.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    df['entropy_bits'].hist(bins=20)
    plt.title('Basic lexicon: entropy per base (bits)')
    plt.xlabel('entropy (bits)')
    plt.ylabel('count of bases')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'lex_basic_entropy_hist.png'), dpi=150)
    plt.close()

def _avg_context_entropy(ctx_table: Dict[str, Dict[str, float]]) -> float:
    """Mean entropy across available contexts (unweighted)."""
    if not ctx_table:
        return float('nan')
    Hs = []
    for dist in ctx_table.values():
        Hs.append(entropy(dist))
    return float(np.mean(Hs)) if Hs else float('nan')

def stats_from_advanced_lexicon(lex_adv: Dict[str, dict], outdir: str):
    """Compute and plot stats from advanced lexicon."""
    ensure_outdir(outdir)
    rows = []
    prev_counts = []
    next_counts = []
    pn_counts = []
    det_prev = det_next = det_pn = 0
    total_prev = total_next = total_pn = 0

    for base, entry in lex_adv.items():
        variants = entry.get('variants', {})
        prev = entry.get('prev', {})
        nxt = entry.get('next', {})
        pn = entry.get('prevNext', {})

        nv = len(variants)
        npv = len(prev)
        nnx = len(nxt)
        npn = len(pn)

        # determinism rates: contexts with max p >= 0.999
        for d in prev.values():
            total_prev += 1
            if d and max(d.values()) >= 0.999:
                det_prev += 1
        for d in nxt.values():
            total_next += 1
            if d and max(d.values()) >= 0.999:
                det_next += 1
        for d in pn.values():
            total_pn += 1
            if d and max(d.values()) >= 0.999:
                det_pn += 1

        rows.append({
            'base': base,
            'n_variants': nv,
            'n_prev_contexts': npv,
            'n_next_contexts': nnx,
            'n_prevNext_contexts': npn,
            'H_uncond_bits': entropy(variants) if variants else float('nan'),
            'H_prev_mean_bits': _avg_context_entropy(prev),
            'H_next_mean_bits': _avg_context_entropy(nxt),
            'H_prevNext_mean_bits': _avg_context_entropy(pn),
        })
        prev_counts.append(npv)
        next_counts.append(nnx)
        pn_counts.append(npn)

    df = pd.DataFrame(rows).sort_values('base').reset_index(drop=True)
    df.to_csv(os.path.join(outdir, 'lex_adv_summary.csv'), index=False)

    # Global determinism report
    with open(os.path.join(outdir, 'lex_adv_determinism.txt'), 'w', encoding='utf-8') as fh:
        def pct(a,b): return (100.0*a/b) if b else 0.0
        fh.write(f"prev contexts deterministic (>=0.999): {det_prev}/{total_prev} = {pct(det_prev,total_prev):.2f}%\n")
        fh.write(f"next contexts deterministic (>=0.999): {det_next}/{total_next} = {pct(det_next,total_next):.2f}%\n")
        fh.write(f"prevNext contexts deterministic (>=0.999): {det_pn}/{total_pn} = {pct(det_pn,total_pn):.2f}%\n")

    # Plots
    for name, arr in [('prev', prev_counts), ('next', next_counts), ('prevNext', pn_counts)]:
        plt.figure(figsize=(8, 4))
        if arr:
            mx = max(arr)
            bins = range(0, mx+2)
            plt.hist(arr, bins=bins, align='left')
        plt.title(f'Advanced lexicon: #contexts per base ({name})')
        plt.xlabel('#contexts for base')
        plt.ylabel('count of bases')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'lex_adv_contexts_per_base_{name}.png'), dpi=150)
        plt.close()

    # Entropy reduction bars (mean over bases)
    means = {
        'unconditional': float(np.nanmean(df['H_uncond_bits'])),
        'prev': float(np.nanmean(df['H_prev_mean_bits'])),
        'next': float(np.nanmean(df['H_next_mean_bits'])),
        'prevNext': float(np.nanmean(df['H_prevNext_mean_bits'])),
    }
    plt.figure(figsize=(7, 4))
    plt.bar(list(means.keys()), list(means.values()))
    plt.title('Advanced lexicon: mean entropy (bits) by conditioning')
    plt.ylabel('entropy (bits)')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'lex_adv_entropy_reduction.png'), dpi=150)
    plt.close()

def _mulberry32(seed: int):
    t = seed & 0xFFFFFFFF
    def rnd():
        nonlocal t
        t = (t + 0x6D2B79F5) & 0xFFFFFFFF
        r = (t ^ (t >> 15)) * (1 | t)
        r &= 0xFFFFFFFF
        r ^= (r >> 7)
        r = (r + ((r ^ (r >> 7)) * (61 | r))) & 0xFFFFFFFF
        r ^= (r >> 14)
        return (r & 0xFFFFFFFF) / 4294967296.0
    return rnd

def _normalize(d: Dict[str, float]) -> Dict[str, float]:
    s = sum(d.values())
    if s <= 0: return {k: 0.0 for k in d}
    return {k: (v / s) for k, v in d.items()}

def _product_of_experts(d1: Dict[str, float], d2: Dict[str, float], w1=1.0, w2=1.0) -> Dict[str, float]:
    keys = set(d1.keys()) | set(d2.keys())
    out = {}
    for k in keys:
        p1 = d1.get(k, 0.0)
        p2 = d2.get(k, 0.0)
        out[k] = ((p1 ** w1) if p1 > 0 else 0.0) * ((p2 ** w2) if p2 > 0 else 0.0)
    return _normalize(out)

def _argmax(d: Dict[str, float]) -> str:
    best_k, best_v = None, -1.0
    for k in sorted(d.keys()):  # lexicographic tie-break
        v = d[k]
        if v > best_v:
            best_k, best_v = k, v
    return best_k if best_k is not None else ''

def _sample(d: Dict[str, float], rnd) -> str:
    s = sum(d.values())
    if s <= 0:
        return next(iter(d.keys()), '')
    x = rnd() * s
    for k, v in d.items():
        x -= v
        if x <= 0:
            return k
    return next(reversed(d.keys()))

def _choose_variant(base: str, prev_base: str, next_base: str,
                    lex_adv: Dict[str, dict],
                    lex_basic: Dict[str, List[Dict[str, float]]] = None,
                    mode: str = 'argmax',
                    rnd=None,
                    prev_weight: float = 1.0,
                    next_weight: float = 1.0) -> str:
    entry = lex_adv.get(base) if lex_adv else None
    if entry:
        pn_key = f"{prev_base}|{next_base}"
        if 'prevNext' in entry and pn_key in entry['prevNext']:
            dist = dict(entry['prevNext'][pn_key])
            return _argmax(dist) if mode == 'argmax' else _sample(dist, rnd)
        have_prev = 'prev' in entry and (prev_base in entry['prev'])
        have_next = 'next' in entry and (next_base in entry['next'])
        if have_prev and have_next:
            dist = _product_of_experts(entry['prev'][prev_base], entry['next'][next_base],
                                       w1=prev_weight, w2=next_weight)
        elif have_prev:
            dist = dict(entry['prev'][prev_base])
        elif have_next:
            dist = dict(entry['next'][next_base])
        else:
            dist = dict(entry.get('variants', {}))
        return _argmax(dist) if mode == 'argmax' else _sample(dist, rnd)

    if lex_basic and (base in lex_basic):
        dist = dist_from_basic_entry(lex_basic[base])
        return _argmax(dist) if mode == 'argmax' else _sample(dist, rnd)

    return base

def entity_case_advanced_py(text: str,
                            lex_adv: Dict[str, dict],
                            lex_basic: Dict[str, List[Dict[str, float]]] = None,
                            mode: str = 'argmax',
                            seed: int = 0,
                            prev_weight: float = 1.0,
                            next_weight: float = 1.0) -> str:
    rnd = _mulberry32(seed)
    # Tokenize into words and non-words to preserve spacing/punct
    parts = []
    idx = 0
    for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", text):
        if m.start() > idx:
            parts.append(('other', text[idx:m.start()]))
        parts.append(('word', m.group(0)))
        idx = m.end()
    if idx < len(text):
        parts.append(('other', text[idx:]))

    word_indices = [i for i,(k,_) in enumerate(parts) if k == 'word']
    bases = [parts[i][1].lower() for i in word_indices]

    for j, i in enumerate(word_indices):
        base = bases[j]
        prev_base = bases[j-1] if j>0 else 'BOS'
        next_base = bases[j+1] if j < len(bases)-1 else 'EOS'
        variant = _choose_variant(base, prev_base, next_base, lex_adv, lex_basic, mode, rnd,
                                  prev_weight=prev_weight, next_weight=next_weight)
        parts[i] = ('word', variant)

    return ''.join(seg for _, seg in parts)

def main():
    parser = argparse.ArgumentParser(description="Analyze casing patterns from entity.txt + generate HTML + translator")
    parser.add_argument("input", help="Path to entity.txt")
    parser.add_argument("--outdir", default="entity_analysis_out", help="Output directory")
    parser.add_argument("--min-base-total", type=int, default=1, help="Min occurrences of a base word to show in variants list")
    parser.add_argument("--top-bases", type=int, default=1000, help="How many bases to visualize (word variants)")
    parser.add_argument("--top-k-per-base", type=int, default=1000, help="Max variants to show per base in visuals/report")
    parser.add_argument("--pos-cap", type=int, default=10, help="Cap positions in the position heatmap/report; >cap is grouped")

    # Lexicon options
    parser.add_argument("--lex-basic", default=None, help="Path to lexicon_basic.js")
    parser.add_argument("--lex-adv", default=None, help="Path to lexicon_advanced.js")
    parser.add_argument("--skip-entity-stats", action="store_true", help="Skip corpus (entity.txt) stats")
    parser.add_argument("--skip-lexicon-stats", action="store_true", help="Skip lexicon-derived stats")

    # Auto translate options
    parser.add_argument("--auto-translate", action="store_true", help="Enter interactive translate mode after stats")
    parser.add_argument("--input-text", default=None, help="One-shot translate this text (implies --auto-translate)")
    parser.add_argument("--mode", choices=['argmax','sample'], default='argmax', help="Selection mode for translation")
    parser.add_argument("--seed", type=int, default=12345, help="Seed for sampling mode")
    parser.add_argument("--prev-weight", type=float, default=1.0, help="Weight for prev context when combining")
    parser.add_argument("--next-weight", type=float, default=1.0, help="Weight for next context when combining")

    args = parser.parse_args()
    ensure_outdir(args.outdir)

    if not args.skip_entity_stats:
        with open(args.input, "r", encoding="utf-8") as f:
            # Keep blank separators out of tokenization
            lines = [ln.strip() for ln in f if ln.strip()]
        words = list(iter_words(lines))
        results = analyze_text(words)

        # Save numeric outputs
        save_csvs(results, args.outdir)
        letters_png, pos_png, len_png, tok_png = save_plots(results, args.outdir, pos_cap=args.pos_cap)

        # Per-base variant charts + HTML pages
        plot_word_variant_bars(results['df_variants'], args.outdir,
                               top_bases=args.top_bases, top_k_per_base=args.top_k_per_base)
        variants_html = generate_word_variants_html(results['df_variants'], args.outdir,
                                                    top_bases=args.top_bases,
                                                    top_k_per_base=args.top_k_per_base,
                                                    min_variants=max(1, args.min_base_total))
    else:
        # If skipping, still ensure placeholders for index (use existing files if present)
        letters_png = os.path.join(args.outdir, 'letters_p_upper.png')
        pos_png = os.path.join(args.outdir, 'position_heatmap.png')
        len_png = os.path.join(args.outdir, 'p_upper_by_word_length.png')
        tok_png = os.path.join(args.outdir, 'token_upper_ratio_hist.png')
        variants_html = os.path.join(args.outdir, "word_variants_report.html")

    translator_html = generate_translator_html(args.outdir)

    lex_sections = []
    lex_basic = None
    lex_adv = None
    if not args.skip_lexicon_stats:
        if args.lex_basic and os.path.isfile(args.lex_basic):
            lex_basic = load_basic_lexicon(args.lex_basic)
            stats_from_basic_lexicon(lex_basic, args.outdir)
        else:
            print("[lex-basic] not provided or missing; skipping basic lexicon stats.")

        if args.lex_adv and os.path.isfile(args.lex_adv):
            lex_adv = load_advanced_lexicon(args.lex_adv)
            stats_from_advanced_lexicon(lex_adv, args.outdir)
        else:
            print("[lex-adv] not provided or missing; skipping advanced lexicon stats.")
    else:
        print("[lexicon-stats] skipped.")

    if not args.skip_entity_stats:
        print_letter_probs_pretty(results['df_letters'])
        print_pos_probs_pretty(results['df_pos'], cap_pos_print=args.pos_cap)
        print_len_probs_pretty(results['df_len'])
        print_tok_ratio_summary(results['df_tok_ratio'])
        print_word_variants_pretty(results['df_variants'],
                                   min_base_total=args.min_base_total,
                                   top_bases=args.top_bases,
                                   top_k_per_base=args.top_k_per_base)

    index_html = generate_overall_html(args.outdir, letters_png, pos_png, len_png, tok_png,
                                       variants_html, translator_html, lex_sections)

    print(f"\nHTML report: {os.path.abspath(index_html)}")
    print(f"Word variants HTML: {os.path.abspath(variants_html)}")
    print(f"Translator page: {os.path.abspath(translator_html)}")
    print(f"Outputs saved to: {os.path.abspath(args.outdir)}")

    if args.input_text is not None:
        args.auto_translate = True

    if args.auto_translate:
        if not lex_adv and args.lex_adv and os.path.isfile(args.lex_adv):
            lex_adv = load_advanced_lexicon(args.lex_adv)
        if not lex_adv:
            print("ERROR: --lex-adv is required for auto-translate.")
            return
        if not lex_basic and args.lex_basic and os.path.isfile(args.lex_basic):
            lex_basic = load_basic_lexicon(args.lex_basic)

        if args.input_text is not None:
            out = entity_case_advanced_py(args.input_text, lex_adv, lex_basic, mode=args.mode,
                                          seed=args.seed,
                                          prev_weight=args.prev_weight, next_weight=args.next_weight)
            print(out)
        else:
            print("Auto Entity Translate — type text and press Enter (empty line to quit)")
            while True:
                try:
                    s = input("> ").rstrip("\n")
                except EOFError:
                    break
                if s == "":
                    break
                out = entity_case_advanced_py(s, lex_adv, lex_basic, mode=args.mode,
                                              seed=args.seed,
                                              prev_weight=args.prev_weight, next_weight=args.next_weight)
                print(out)

if __name__ == "__main__":
    main()
