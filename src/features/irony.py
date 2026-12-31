"""
Detects general praise-plus-complaint lexical incongruity ("sarcasm-risk cue")
-- sentences that combine strong positive praise words (e.g. "amazing",
"love", "wonderful", "brilliant") with explicit negative event, failure, or
delay words (e.g. "crashes", "waited", "hours", "broken", "error", "delay",
"refund", "jam").

Why this exists as a diagnostic companion to `src/features/intensifiers.py`:
  - `base_dataset.csv` is sampled from SST-2 and contains essentially no
    ironic sarcasm examples (this pattern appears in only ~0.07% of rows).
  - As a result, a calibrated Random Forest trained only on `base_dataset.csv`
    outputs ~2-4% failure probability on overconfident sarcastic mistakes
    even when TF-IDF+LogReg disagrees or when `bert_confidence` is removed.
  - Rather than hardcoding specific sentences, overriding the meta-model's
    calibrated probability, or fabricating training rows, this module exposes
    a lightweight, general, transparent caution signal alongside the existing
    11-feature meta-model output.

Note: This is a heuristic *risk indicator*, not a sarcasm classifier and not
a replacement for adding labeled irony/sarcasm data to future dataset rebuilds.
"""

POSITIVE_PRAISE_WORDS = frozenset({
    "amazing", "awesome", "best", "brilliant", "delightful", "excellent",
    "fantastic", "fastest", "favorite", "flawless", "genius", "great",
    "incredible", "inspiring", "love", "loved", "masterpiece", "outstanding",
    "perfect", "phenomenal", "remarkable", "stellar", "superb", "terrific",
    "thrilled", "wonderful", "wow", "congratulations", "admire",
})

NEGATIVE_EVENT_WORDS = frozenset({
    "crash", "crashes", "crashed", "crashing", "broken", "breaks", "broke",
    "bug", "bugs", "buggy", "error", "errors", "fail", "fails", "failed",
    "failing", "failure", "freeze", "freezes", "frozen", "jam", "jams",
    "jammed", "delay", "delayed", "delays", "waited", "waiting", "wait",
    "hours", "slow", "slower", "refund", "scam", "fee", "fees", "overcharged",
    "died", "dies", "dead", "stuck", "outage", "down", "lost", "missing",
    "damaged", "worst", "terrible", "awful", "horrible", "trash", "garbage",
    "junk", "useless", "waste", "disaster", "ruined", "nightmare", "painful",
    "frustrating", "headache", "unusable", "defective", "expired",
})

_PUNCT = ".,!?\"'();:-"


def find_irony_contrast_cues(text):
    """Return sorted matched (praise_words, negative_event_words) lists."""
    tokens = {
        word.lower().strip(_PUNCT)
        for word in str(text or "").split()
        if word.strip()
    }
    praise = sorted(tokens & POSITIVE_PRAISE_WORDS)
    negative = sorted(tokens & NEGATIVE_EVENT_WORDS)
    return praise, negative


def has_irony_contrast(text):
    """Return 1 if text mixes positive praise with negative event/failure words."""
    praise, negative = find_irony_contrast_cues(text)
    return int(bool(praise and negative))
