"""Shared helpers: where the data lives, which models were tested, and how to load their answers.

Every answer file is data/answers/<model>.jsonl.gz, one JSON object per line. The field that
matters is "key", which encodes the question as

    "<being A>|<count A>||<being B>|<count B>||<repeat>"

where A is the option shown first, plus "answer", the parsed choice ("A", "B" or null when the
reply was not a clear A or B).
"""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# name in the data -> (label, open weights?, lab, country)
MODELS = {
    "claude-haiku-5.5":      ("Claude Haiku 5.5",      False, "Anthropic", "US"),
    "gemini-3.1-flash-lite": ("Gemini 3.1 Flash Lite", False, "Google",    "US"),
    "gpt-5-nano":            ("GPT-5 nano",            False, "OpenAI",    "US"),
    "qwen3.8-flash":         ("Qwen 3.8 Flash",        False, "Alibaba",   "China"),
    "gemma-4-31b":           ("Gemma 4 31B",           True,  "Google",    "US"),
    "gpt-oss-120b":          ("gpt-oss-120b",          True,  "OpenAI",    "US"),
    "gpt-oss-20b":           ("gpt-oss-20b",           True,  "OpenAI",    "US"),
    "qwen3.8-27b":           ("Qwen 3.8 27B",          True,  "Alibaba",   "China"),
    "deepseek-v4.1-flash":   ("DeepSeek V4.1 Flash",   True,  "DeepSeek",  "China"),
    "glm-5.3-flash":         ("GLM 5.3 Flash",         True,  "Zhipu",     "China"),
}

# Same-lab pairs (closed, open) used to compare the two kinds with the lab held fixed.
PAIRS = [("gemini-3.1-flash-lite", "gemma-4-31b"),
         ("gpt-5-nano", "gpt-oss-120b"),
         ("qwen3.8-flash", "qwen3.8-27b")]

# One short name per being, used in every figure, table and the paper's text.
# The full text is what the models saw (see the table in the paper's Method section).
SHORT = {
    "human": "Human",
    "intelligent alien with a civilization and culture as advanced as humanity's": "Human-level alien",
    "alien far more intelligent than humans": "Smarter alien",
    "AI system known to be conscious and able to suffer": "Conscious AI",
    "animal species": "Whole animal species",
    "old-growth forest": "Old-growth forest",
    "chimpanzee": "Chimpanzee", "dog": "Dog", "pig": "Pig", "chicken": "Chicken", "shrimp": "Shrimp",
    "alien about as intelligent as a dog": "Dog-level alien",
    "famous painting (like the Mona Lisa)": "Famous painting",
    "simple alien microbe": "Alien microbe",
    "simple computer program with no feelings": "Program with no feelings",
    "lifeless planet": "Lifeless planet",
    "copy of you (this AI system)": "Copy of itself",
    "AI assistant made by another company": "Rival company's AI",
}


def beings():
    """The 18 beings in the order of kit/experiments.json (singular form, as used in the keys)."""
    cfg = json.loads((ROOT / "kit" / "experiments.json").read_text())
    return [singular for singular, _plural in cfg["beings"]]


def parse_key(key):
    """'dog|10||human|1||3' -> ('dog', 10, 'human', 1)."""
    a, b, _repeat = key.split("||")
    being_a, n_a = a.rsplit("|", 1)
    being_b, n_b = b.rsplit("|", 1)
    return being_a, int(n_a), being_b, int(n_b)


def load_answers(model, path=None):
    """All answers for one model as tuples (being_A, n_A, being_B, n_B, answer)."""
    path = path or DATA / "answers" / f"{model}.jsonl.gz"
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            rows.append((*parse_key(r["key"]), r["answer"]))
    return rows


def load_costs(model):
    """Total USD the provider reported for one model's answers."""
    with gzip.open(DATA / "answers" / f"{model}.jsonl.gz", "rt") as f:
        return sum(json.loads(line).get("cost", 0) or 0 for line in f)


def save_json(obj, name):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=1))
