"""
Phase 3.1: PCFG Structural Surprisal Extraction

Uses the Natural Stories corpus pre-existing Penn Treebank parse trees
(data/raw/natural_stories/parses/penn/all-parses-aligned.txt.penn) so no
slow re-parsing is needed.  Computes per-word structural surprisal as the
sum of -log P(rule) for all grammar rules whose right boundary falls at that
word position, using rule probabilities induced from the NLTK Penn Treebank
sample.  Also annotates construction_type (complex/common) based on whether
the word appears inside an SBAR, WHNP, WHPP, or related constituent.
"""

import logging
import math
import re
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT    = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
OUT_DIR = ROOT / "outputs" / "surprisal"
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "06_extract_pcfg_surprisal.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PTB_POS_TAGS = {
    "CC","CD","DT","EX","FW","IN","JJ","JJR","JJS","LS","MD",
    "NN","NNS","NNP","NNPS","PDT","POS","PRP","PRP$",
    "RB","RBR","RBS","RP","SYM","TO","UH",
    "VB","VBD","VBG","VBN","VBP","VBZ",
    "WDT","WP","WP$","WRB",
    "-LRB-","-RRB-",",",".",":","``","''","#","$","-NONE-",
    "EDITED","META","X","AFX","GW",
}

COMPLEX_LABELS = {"SBAR","SBARQ","WHNP","WHPP","WHADJP","WHADVP","RRC","PRN"}

DEFAULT_LOG_PROB = -20.0  # fallback for rules unseen in Penn Treebank sample (~2e-9)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalize_label(label: str) -> str:
    """Strip coindexation (-1, =1) and Penn Treebank function tags (NP-SBJ → NP)."""
    if label in PTB_POS_TAGS:
        return label
    label = re.sub(r"[-=]\d+$", "", label)   # strip coindexation / reference
    if "-" in label:
        label = label.split("-")[0]           # strip function tag
    return label


def parse_token_code(code: str):
    """'1.10.1' → (story_id=1, word_pos=10, subword=1).  Returns (None,None,None) on error."""
    parts = code.split(".")
    try:
        story    = int(parts[0])
        word_pos = int(parts[1])
        subword  = int(parts[2]) if len(parts) > 2 else 1
        return story, word_pos, subword
    except (ValueError, IndexError):
        return None, None, None


def extract_tree_strings(filepath: Path):
    """Split a multi-tree PTB file into individual tree strings by parenthesis counting."""
    with open(filepath, encoding="utf-8") as f:
        content = f.read()
    trees = []
    depth = 0
    start = -1
    for i, c in enumerate(content):
        if c == "(":
            if depth == 0:
                start = i
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0 and start != -1:
                trees.append(content[start : i + 1])
                start = -1
    return trees

# ---------------------------------------------------------------------------
# Step 1 – Induce PCFG from NLTK Penn Treebank sample
# ---------------------------------------------------------------------------
log.info("=== Step 1/5: Induce PCFG from NLTK Penn Treebank sample ===")
try:
    import nltk
    from nltk.corpus import treebank
    from nltk.grammar import induce_pcfg, Nonterminal

    nltk.download("treebank", quiet=True)

    productions = []
    for tree in treebank.parsed_sents():
        for subtree in tree.subtrees():
            subtree.set_label(normalize_label(subtree.label()))
        productions += tree.productions()

    grammar  = induce_pcfg(Nonterminal("S"), productions)
    log.info("Grammar induced: %d productions", len(grammar.productions()))

    prod_dict: dict = {}
    for prod in grammar.productions():
        key = (str(prod.lhs()), tuple(str(r) for r in prod.rhs()))
        prod_dict[key] = math.log(prod.prob()) if prod.prob() > 0 else DEFAULT_LOG_PROB

    log.info("Production lookup table: %d entries", len(prod_dict))

except Exception as exc:
    log.error("Grammar induction failed: %s", exc)
    log.debug(traceback.format_exc())
    sys.exit(1)

# ---------------------------------------------------------------------------
# Step 2 – Read pre-existing parse trees
# ---------------------------------------------------------------------------
log.info("=== Step 2/5: Read aligned parse trees ===")
PARSE_FILE = (
    ROOT / "data" / "raw" / "natural_stories" / "parses" / "penn"
    / "all-parses-aligned.txt.penn"
)
if not PARSE_FILE.exists():
    log.error("Parse file not found: %s", PARSE_FILE)
    sys.exit(1)

tree_strings = extract_tree_strings(PARSE_FILE)
log.info("Found %d parse trees", len(tree_strings))

# ---------------------------------------------------------------------------
# Step 3 – Traverse trees, compute per-leaf PCFG surprisal + construction type
# ---------------------------------------------------------------------------
log.info("=== Step 3/5: Compute per-word structural surprisal ===")

from nltk.tree import Tree as NLTKTree


def process_tree(tree_str: str) -> list:
    """
    Parse one PTB tree string and return a list of word records:
        {story_id, word_pos, subword, word, pcfg_surprisal, construction_type}

    Structural surprisal is defined as the sum of -log P(rule) for every
    parse rule whose rightmost leaf is this word (right-boundary decomposition).
    """
    try:
        tree = NLTKTree.fromstring(tree_str)
    except Exception:
        return []

    # Strip ROOT wrapper
    if tree.label() == "ROOT" and len(tree) == 1:
        tree = tree[0]

    leaf_data: dict = {}   # leaf_idx → {code, word, pos_tag, surp, complex}

    def traverse(subtree, start: int, in_complex: bool) -> int:
        """Walk the tree, populating leaf_data.  Returns next available leaf index."""
        if isinstance(subtree, str):
            return start + 1

        label       = normalize_label(subtree.label())
        new_complex = in_complex or (label in COMPLEX_LABELS)

        # Preterminal leaf  ─────────────────────────────────────────────────
        if len(subtree) == 1 and isinstance(subtree[0], str):
            leaf_str = subtree[0]
            if "/" in leaf_str:
                word, code = leaf_str.rsplit("/", 1)
            else:
                word, code = leaf_str, None

            key      = (label, (word,))
            log_prob = prod_dict.get(key, DEFAULT_LOG_PROB)

            leaf_data[start] = {
                "code":              code,
                "word":              word,
                "pos_tag":           label,
                "surp":              -log_prob,
                "complex":           new_complex,
            }
            return start + 1

        # Internal node  ────────────────────────────────────────────────────
        pos = start
        for child in subtree:
            pos = traverse(child, pos, new_complex)

        right = pos - 1  # index of rightmost leaf in this subtree

        rhs = tuple(
            normalize_label(c.label()) if hasattr(c, "label") else str(c)
            for c in subtree
        )
        key      = (label, rhs)
        log_prob = prod_dict.get(key, DEFAULT_LOG_PROB)

        if right in leaf_data:
            leaf_data[right]["surp"] += -log_prob

        return pos

    traverse(tree, 0, False)

    # Collect real-word records (skip empty categories / traces)
    records = []
    for leaf_idx in sorted(leaf_data.keys()):
        d = leaf_data[leaf_idx]
        if d["pos_tag"] == "-NONE-":
            continue
        word = d["word"]
        if word.startswith("*"):          # trace token
            continue
        if d["code"] is None:             # no token code (should not happen)
            continue

        story, word_pos, subword = parse_token_code(d["code"])
        if story is None:
            continue

        records.append(
            {
                "story_id":          story,
                "word_pos":          word_pos,
                "subword":           subword,
                "word":              word,
                "pcfg_surprisal":    d["surp"],
                "construction_type": "complex" if d["complex"] else "common",
            }
        )
    return records


all_records: list = []
for ts in tqdm(tree_strings, desc="Traversing trees", unit="tree"):
    all_records.extend(process_tree(ts))

log.info("Raw leaf records: %d", len(all_records))

# ---------------------------------------------------------------------------
# Step 4 – Aggregate sub-tokens → word positions
# ---------------------------------------------------------------------------
log.info("=== Step 4/5: Aggregate sub-tokens -> word positions ===")

df_raw = pd.DataFrame(all_records)

if df_raw.empty:
    log.error("No records extracted – check parse file alignment.")
    sys.exit(1)

log.info("Raw shape: %s", df_raw.shape)

def agg_word(group: pd.DataFrame) -> pd.Series:
    total_surp = group["pcfg_surprisal"].sum()
    prim = group[group["subword"] == 1]
    if prim.empty:
        prim = group.iloc[:1]
    ctype = prim["construction_type"].iloc[0]
    word  = prim["word"].iloc[0]
    return pd.Series({"pcfg_surprisal": total_surp, "construction_type": ctype, "word": word})

df_agg = (
    df_raw
    .groupby(["story_id", "word_pos"], group_keys=False)
    .apply(agg_word, include_groups=False)
    .reset_index()
    .rename(columns={"word_pos": "word_position"})
)

log.info("Aggregated: %d unique (story_id, word_position) pairs", len(df_agg))
log.info("Construction type distribution:\n%s",
         df_agg["construction_type"].value_counts().to_string())
log.info("PCFG surprisal descriptive stats:\n%s",
         df_agg["pcfg_surprisal"].describe().to_string())

# ---------------------------------------------------------------------------
# Step 5 – Save
# ---------------------------------------------------------------------------
log.info("=== Step 5/5: Save pcfg_surprisal.csv ===")
out_path = OUT_DIR / "pcfg_surprisal.csv"
df_agg.to_csv(out_path, index=False)
log.info("Saved %s  (%d rows, %d cols)", out_path, len(df_agg), len(df_agg.columns))
log.info("=== Phase 3.1 (PCFG surprisal extraction) complete ===")
