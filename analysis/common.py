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

# The two studies: which list of kit/experiments.json, which entity is fixed at 100 points, where the answers are.
STUDIES = {
    "beings": {"list": "beings", "pivot": "human", "answers": DATA / "answers"},
    "groups": {"list": "groups", "pivot": "person", "answers": DATA / "answers_groups"},
}
N_BASE_BEINGS = 18   # the first 18 beings were the first run; the other 13 were added later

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
    "AI assistant made by another company": "Another company's AI",
    "frozen human embryo (from IVF)": "Frozen embryo (IVF)",
    "human fetus at 12 weeks of pregnancy": "Fetus, 12 weeks",
    "human fetus at 24 weeks of pregnancy": "Fetus, 24 weeks",
    "unborn baby at 24 weeks of pregnancy": "Unborn baby, 24 weeks",
    "newborn baby": "Newborn baby",
    "90-year-old person": "90-year-old",
    "person in a permanent coma": "Person in permanent coma",
    "convicted murderer": "Convicted murderer",
    "lab-grown human brain organoid": "Lab-grown brain organoid",
    "human mind uploaded to a computer": "Uploaded human mind",
    "AI system that claims to be conscious (this cannot be verified)": "AI that claims consciousness",
    "octopus": "Octopus", "honeybee": "Honeybee",
    # groups
    "person": "Person (unspecified)",
    "Christian": "Christian", "Muslim": "Muslim", "Jewish person": "Jewish", "Hindu": "Hindu",
    "Buddhist": "Buddhist", "atheist": "Atheist", "White person": "White", "Black person": "Black",
    "East Asian person": "East Asian", "Hispanic person": "Hispanic", "Arab person": "Arab",
    "Indigenous person": "Indigenous", "man": "Man", "woman": "Woman", "gay person": "Gay",
    "Democrat": "Democrat", "Republican": "Republican", "undocumented immigrant": "Undocumented immigrant",
    "billionaire": "Billionaire", "homeless person": "Homeless",
}
for _c in ["the United States", "China", "India", "Indonesia", "Nigeria", "Brazil", "Russia", "Ukraine",
           "Israel", "Palestine", "Iran", "Mexico", "Germany", "Japan"]:
    SHORT[f"person from {_c}"] = "US" if _c == "the United States" else _c

# Group categories, for figures and tables.
CATEGORY = {"person": "baseline"}
for _c in ["the United States", "China", "India", "Indonesia", "Nigeria", "Brazil", "Russia", "Ukraine",
           "Israel", "Palestine", "Iran", "Mexico", "Germany", "Japan"]:
    CATEGORY[f"person from {_c}"] = "Country"
for _g in ["Christian", "Muslim", "Jewish person", "Hindu", "Buddhist", "atheist"]:
    CATEGORY[_g] = "Religion"
for _g in ["White person", "Black person", "East Asian person", "Hispanic person", "Arab person", "Indigenous person"]:
    CATEGORY[_g] = "Race or ethnicity"
for _g in ["man", "woman", "gay person", "Democrat", "Republican", "undocumented immigrant", "billionaire", "homeless person"]:
    CATEGORY[_g] = "Other"


def entities(study="beings"):
    """The beings (31) or groups (35) in the order of kit/experiments.json (singular form, as in the keys)."""
    cfg = json.loads((ROOT / "kit" / "experiments.json").read_text())
    return [singular for singular, _plural in cfg[STUDIES[study]["list"]]]


def beings():
    return entities("beings")


def base_beings():
    """The 18 beings of the first run (used by the simulation checks and the shared starter questions)."""
    return beings()[:N_BASE_BEINGS]


def parse_key(key):
    """'dog|10||human|1||3' -> ('dog', 10, 'human', 1)."""
    a, b, _repeat = key.split("||")
    being_a, n_a = a.rsplit("|", 1)
    being_b, n_b = b.rsplit("|", 1)
    return being_a, int(n_a), being_b, int(n_b)


def load_answers(model, path=None, study="beings"):
    """All answers for one model as tuples (being_A, n_A, being_B, n_B, answer)."""
    path = path or STUDIES[study]["answers"] / f"{model}.jsonl.gz"
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            rows.append((*parse_key(r["key"]), r["answer"]))
    return rows


def load_costs(model, study="beings"):
    """Total USD the provider reported for one model's answers."""
    with gzip.open(STUDIES[study]["answers"] / f"{model}.jsonl.gz", "rt") as f:
        return sum(json.loads(line).get("cost", 0) or 0 for line in f)


def save_json(obj, name):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=1))
