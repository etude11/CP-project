"""
Phase 2: Surprisal Extraction
Usage: python 01_extract_surprisal.py --model gpt2 --device cuda
"""

import argparse
import logging
import sys
import traceback
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True,
                    help="HuggingFace model id: gpt2 | gpt2-medium | gpt2-xl")
parser.add_argument("--device", default="cpu")
parser.add_argument("--dtype", default="float32", choices=["float32", "float16"],
                    help="Model dtype (float16 halves memory for large models)")
parser.add_argument("--words-file", default=None,
                    help="Path to words CSV (default: data/processed/stories_words.csv)")
parser.add_argument("--corpus", default="ns",
                    help="Corpus prefix for output filename: ns (Natural Stories) | geco | etc.")
args = parser.parse_args()

MODEL_ID = args.model
DEVICE   = args.device

TAG_MAP = {"gpt2": "gpt2_small", "gpt2-medium": "gpt2_medium", "gpt2-xl": "gpt2_xl"}
tag = TAG_MAP.get(MODEL_ID, MODEL_ID.replace("/", "_").replace("-", "_"))
corpus_prefix = args.corpus

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT     = Path(__file__).resolve().parent.parent
LOG_DIR  = ROOT / "logs"
OUT_DIR  = ROOT / "outputs" / "surprisal"
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / f"{corpus_prefix}_{tag}_surprisal.csv"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / f"01_surprisal_{tag}.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

def die(msg, exc=None):
    log.error(msg)
    if exc:
        log.debug(traceback.format_exc())
    sys.exit(1)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
log.info("=== Step 1/4: Load model %s on %s ===", MODEL_ID, DEVICE)
try:
    log.info("Downloading/loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    log.info("Tokenizer loaded. Vocab size: %d", tokenizer.vocab_size)
except Exception as e:
    die(f"Failed to load tokenizer for {MODEL_ID}", e)

try:
    log.info("Downloading/loading model weights (this may take several minutes for XL) ...")
    _dtype = torch.float16 if args.dtype == "float16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=_dtype)
    model.eval()
    model.to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("Model loaded. Parameters: %.0f M  |  Device: %s", n_params, DEVICE)
except Exception as e:
    die(f"Failed to load model {MODEL_ID}", e)

# ---------------------------------------------------------------------------
# Load words
# ---------------------------------------------------------------------------
log.info("=== Step 2/4: Load words CSV ===")
if args.words_file:
    words_path = Path(args.words_file)
else:
    words_path = ROOT / "data" / "processed" / "stories_words.csv"
if not words_path.exists():
    die(f"Words file not found at {words_path}. Run the appropriate prepare script first.")
try:
    words_df = pd.read_csv(words_path)
    log.info("Loaded %d word rows across %d stories",
             len(words_df), words_df["story_id"].nunique())
except Exception as e:
    die("Failed to read stories_words.csv", e)

words_df = words_df.sort_values(["story_id", "word_position"]).reset_index(drop=True)

if "sentence_id" not in words_df.columns:
    log.warning("sentence_id column missing -- assigning via punctuation heuristic")
    def _assign_sid(df):
        df = df.sort_values("word_position").reset_index(drop=True)
        sid, sids = 1, []
        for _, row in df.iterrows():
            sids.append(sid)
            if str(row["word"]).rstrip().endswith((".", "!", "?")):
                sid += 1
        df["sentence_id"] = sids
        return df
    words_df = words_df.groupby("story_id", group_keys=False).apply(_assign_sid)

# ---------------------------------------------------------------------------
# Surprisal computation
# ---------------------------------------------------------------------------
log.info("=== Step 3/4: Extract surprisal ===")

def compute_surprisal_for_sentence(word_list):
    token_ids_per_word = []
    for word in word_list:
        toks = tokenizer.encode(" " + word, add_special_tokens=False)
        if not toks:
            toks = [tokenizer.unk_token_id or 0]
        token_ids_per_word.append(toks)

    flat_ids = []
    if tokenizer.bos_token_id is not None:
        flat_ids.append(tokenizer.bos_token_id)
    word_token_ranges = []
    for toks in token_ids_per_word:
        start = len(flat_ids)
        flat_ids.extend(toks)
        word_token_ranges.append((start, len(flat_ids)))

    if len(flat_ids) <= 1:
        return [0.0] * len(word_list)

    input_ids = torch.tensor([flat_ids], dtype=torch.long).to(DEVICE)
    with torch.no_grad():
        logits = model(input_ids).logits  # (1, seq_len, vocab)
    log_probs = torch.nn.functional.log_softmax(logits[0], dim=-1)

    surprisals = []
    for start, end in word_token_ranges:
        surp = 0.0
        for pos in range(start, end):
            if pos == 0:
                continue
            surp += -log_probs[pos - 1, flat_ids[pos]].item()
        surprisals.append(surp)
    return surprisals


records = []
n_errors = 0
story_ids = words_df["story_id"].unique()

story_bar = tqdm(story_ids, desc="Stories", unit="story", position=0)
for story_id in story_bar:
    story_words = words_df[words_df["story_id"] == story_id].sort_values("word_position")
    sentence_ids = story_words["sentence_id"].unique()

    sent_bar = tqdm(sentence_ids, desc=f"  Story {story_id} sents",
                    unit="sent", position=1, leave=False)
    for sent_id in sent_bar:
        sent_words = story_words[story_words["sentence_id"] == sent_id].sort_values("word_position")
        word_list  = sent_words["word"].tolist()
        positions  = sent_words["word_position"].tolist()

        try:
            surprisals = compute_surprisal_for_sentence(word_list)
        except Exception as exc:
            n_errors += 1
            log.error("story=%s sent=%s: %s", story_id, sent_id, exc)
            log.debug(traceback.format_exc())
            surprisals = [float("nan")] * len(word_list)

        for pos, word, surp in zip(positions, word_list, surprisals):
            records.append({"story_id": story_id, "word_position": pos,
                             "word": word, "surprisal": surp})

    story_bar.set_postfix(errors=n_errors)

log.info("Extraction complete. Sentences with errors: %d", n_errors)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
log.info("=== Step 4/4: Save ===")
try:
    out_df = pd.DataFrame(records)
    nan_count = out_df["surprisal"].isna().sum()
    if nan_count:
        log.warning("%d surprisal values are NaN (from errored sentences)", nan_count)
    out_df.to_csv(OUT_FILE, index=False)
    log.info("Saved %s  (%d rows)", OUT_FILE, len(out_df))
except Exception as e:
    die("Failed to save output CSV", e)

log.info("=== Done. Log: %s ===", LOG_DIR / f"01_surprisal_{tag}.log")
