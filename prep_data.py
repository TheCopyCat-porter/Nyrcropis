"""
Build the training dataset: PERSUADE 2.0 + ASAP-AES, middle-school grade range,
tagged by essay type, formatted as chat pairs.

Usage:
    python prep_data.py --out data/train.jsonl --eval data/eval.jsonl

Requires Kaggle API credentials at ~/.kaggle/kaggle.json (chmod 600).
"""

import argparse
import json
import random
import re
import subprocess
from pathlib import Path

import pandas as pd

RNG = random.Random(1337)

DATA_DIR = Path("data")
PERSUADE_DIR = DATA_DIR / "persuade"
ASAP_DIR = DATA_DIR / "asap"

ASAP_PROMPT_TYPES = {
    1: "persuasive",
    2: "persuasive",
    3: "expository",
    4: "expository",
    5: "expository",
    6: "expository",
    7: "narrative",
    8: "narrative",
}

ASAP_PROMPT_TOPICS = {
    1: "the effects computers have on people",
    2: "whether libraries should censor books with offensive material",
    3: "how the setting of a cycling trip affects the narrator",
    4: "why the author concludes the story with a hopeful image",
    5: "the mood created by the author in a memoir",
    6: "the obstacles builders of the Empire State Building faced in allowing dirigibles to dock there",
    7: "a time you were patient, or a story about patience",
    8: "what laughter means to you",
}

FIRST_NAMES = [
    "Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie",
    "Chris", "Pat", "Dana", "Avery", "Cameron", "Quinn", "Drew", "Robin",
    "Jesse", "Reese", "Kendall", "Skyler",
]
LAST_NAMES = [
    "Smith", "Johnson", "Brown", "Davis", "Miller", "Wilson", "Moore",
    "Taylor", "Anderson", "Thomas", "Jackson", "White", "Harris", "Martin",
]
CITIES = [
    "Springfield", "Fairview", "Riverside", "Oakwood", "Maplewood",
    "Lakeside", "Hillcrest", "Georgetown", "Madison", "Franklin",
]
ORGS = [
    "the school", "the library", "the community center", "city hall",
    "the local newspaper", "the youth club",
]


def run(cmd: list[str]):
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def download_persuade():
    PERSUADE_DIR.mkdir(parents=True, exist_ok=True)
    target = PERSUADE_DIR / "persuade_corpus_2.0.csv"
    if target.exists():
        print(f"[persuade] already downloaded at {target}")
        return
    # Dataset slug on Kaggle. If this 404s, user needs to accept the competition rules.
    run(["kaggle", "datasets", "download", "-d", "nbroad/persaude-corpus-2",
         "-p", str(PERSUADE_DIR), "--unzip"])


def download_asap():
    ASAP_DIR.mkdir(parents=True, exist_ok=True)
    target = ASAP_DIR / "training_set_rel3.tsv"
    if target.exists():
        print(f"[asap] already downloaded at {target}")
        return
    run(["kaggle", "competitions", "download", "-c", "asap-aes",
         "-p", str(ASAP_DIR)])
    # The competition download is a zip.
    zips = list(ASAP_DIR.glob("*.zip"))
    for z in zips:
        run(["unzip", "-o", str(z), "-d", str(ASAP_DIR)])


_AT_TOKEN = re.compile(r"@[A-Z]+\d+")


def scrub_asap(text: str) -> str:
    """Replace ASAP PII tokens (@PERSON1, @LOCATION2, @CAPS1, ...) with plausible fillers."""
    def repl(match: re.Match) -> str:
        tok = match.group(0)
        kind = re.match(r"@([A-Z]+)\d+", tok).group(1)
        if kind == "PERSON":
            return RNG.choice(FIRST_NAMES)
        if kind == "LOCATION" or kind == "CITY":
            return RNG.choice(CITIES)
        if kind == "ORGANIZATION":
            return RNG.choice(ORGS)
        if kind == "CAPS":
            return RNG.choice(FIRST_NAMES).upper()
        if kind == "MONTH":
            return RNG.choice(["January", "March", "June", "September", "November"])
        if kind == "DATE":
            return "last year"
        if kind == "TIME":
            return "the afternoon"
        if kind == "NUM":
            return str(RNG.randint(2, 40))
        if kind == "MONEY":
            return f"${RNG.randint(5, 200)}"
        if kind == "EMAIL":
            return "someone@example.com"
        if kind == "DR":
            return f"Dr. {RNG.choice(LAST_NAMES)}"
        return RNG.choice(FIRST_NAMES)

    return _AT_TOKEN.sub(repl, text)


def load_persuade() -> list[dict]:
    """Return rows: {prompt, essay, type, grade, source}."""
    candidates = list(PERSUADE_DIR.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV in {PERSUADE_DIR}")
    path = max(candidates, key=lambda p: p.stat().st_size)
    print(f"[persuade] loading {path}")
    df = pd.read_csv(path)

    col = {c.lower(): c for c in df.columns}
    essay_col = col.get("full_text") or col.get("essay")
    prompt_col = col.get("prompt_name") or col.get("assignment") or col.get("task")
    grade_col = col.get("grade_level") or col.get("grade")
    if essay_col is None or prompt_col is None:
        raise ValueError(f"Unexpected PERSUADE schema: {list(df.columns)}")

    rows = []
    for _, r in df.iterrows():
        grade = r[grade_col] if grade_col else None
        try:
            grade_int = int(str(grade).strip()) if grade is not None else None
        except ValueError:
            grade_int = None
        if grade_int is not None and not (6 <= grade_int <= 8):
            continue
        essay = str(r[essay_col]).strip()
        prompt = str(r[prompt_col]).strip()
        if len(essay) < 200 or len(essay) > 6000:
            continue
        rows.append({
            "prompt": prompt,
            "essay": essay,
            "type": "persuasive",
            "grade": grade_int,
            "source": "persuade",
        })
    print(f"[persuade] kept {len(rows)} essays")
    return rows


def load_asap() -> list[dict]:
    path = ASAP_DIR / "training_set_rel3.tsv"
    if not path.exists():
        raise FileNotFoundError(path)
    print(f"[asap] loading {path}")
    df = pd.read_csv(path, sep="\t", encoding="latin-1")

    rows = []
    for _, r in df.iterrows():
        essay_set = int(r["essay_set"])
        essay_type = ASAP_PROMPT_TYPES.get(essay_set)
        if essay_type is None or essay_type == "persuasive":
            # Take expository + narrative only from ASAP; PERSUADE covers persuasive.
            continue
        raw = str(r["essay"])
        essay = scrub_asap(raw).strip()
        if len(essay) < 200 or len(essay) > 6000:
            continue
        rows.append({
            "prompt": ASAP_PROMPT_TOPICS[essay_set],
            "essay": essay,
            "type": essay_type,
            "grade": 8,  # ASAP is grades 7-10, mostly 8; good enough signal
            "source": f"asap_p{essay_set}",
        })
    print(f"[asap] kept {len(rows)} essays")
    return rows


def to_chat(row: dict) -> dict:
    user = f"Write a {row['type']} essay about: {row['prompt']}"
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": row["essay"]},
        ],
        "type": row["type"],
        "source": row["source"],
    }


def stratified_split(rows: list[dict], eval_frac: float = 0.05) -> tuple[list[dict], list[dict]]:
    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    train, evald = [], []
    for t, group in by_type.items():
        RNG.shuffle(group)
        cut = max(1, int(len(group) * eval_frac))
        evald.extend(group[:cut])
        train.extend(group[cut:])
        print(f"[split] {t}: {len(group) - cut} train / {cut} eval")
    RNG.shuffle(train)
    RNG.shuffle(evald)
    return train, evald


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[write] {len(rows)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/train.jsonl")
    ap.add_argument("--eval", default="data/eval.jsonl")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    if not args.skip_download:
        download_persuade()
        download_asap()

    rows = load_persuade() + load_asap()
    print(f"[total] {len(rows)} essays across {len({r['type'] for r in rows})} types")

    chat_rows = [to_chat(r) for r in rows]
    train, evald = stratified_split(chat_rows, eval_frac=0.05)

    write_jsonl(Path(args.out), train)
    write_jsonl(Path(args.eval), evald)


if __name__ == "__main__":
    main()
