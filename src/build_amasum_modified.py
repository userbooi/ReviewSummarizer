"""Build datasets/amasum_modified from datasets/amasum.

For each product, the first website summary's verdict, pros and cons are combined into one
summary using only fixed transition phrases, so no new content is added:

    {verdict} On the plus side: {pro}; {pro}; and {pro}. On the downside: {con}; and {con}.

Each output file keeps the product's original customer_reviews unchanged and has the same layout
as the raw AmaSum files (customer_reviews + website_summaries), so prepare_dataset.py can read it
by pointing RAW_DATA_PATH at datasets/amasum_modified. The combined text is stored in "verdict";
the original verdict is kept in "original_verdict".

Run from the project root:  python src/build_amasum_modified.py
"""
import json
import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "datasets" / "amasum"
OUT_DIR = PROJECT_DIR / "datasets" / "amasum_modified"
SPLITS = ["train", "valid", "test"]

WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")
TERMINAL = (".", "!", "?", ".”", "!”", "?”", '."', '!"', '?"')


def build_case_vocab(files):
    """Count how often each word appears lowercase vs capitalized when it is NOT the first word.

    Used to decide whether an item's first word is an ordinary word ("Easy", "The") that should be
    lowercased mid-sentence, or a name ("Samsung", "Nest") that should keep its capital.
    """
    lower, upper = Counter(), Counter()
    for path in files:
        s = json.loads(path.read_text(encoding="utf-8"))["website_summaries"][0]
        for text in [s["verdict"], *s["pros"], *s["cons"]]:
            for w in WORD.findall(text)[1:]:
                if w.islower():
                    lower[w] += 1
                elif w[0].isupper() and (len(w) == 1 or w[1:].islower()):
                    upper[w.lower()] += 1
    return lower, upper


def make_item_lowercaser(lower, upper):
    def fix(item: str) -> str:
        m = WORD.match(item)
        if not m:
            return item
        w = m.group()
        # Only plain capitalized words ("Easy", "A"), never acronyms or mixed case ("USB", "iPhone")
        if not (w[0].isupper() and (len(w) == 1 or w[1:].islower())):
            return item
        lw = w.lower()
        if lw == "i" or lower[lw] < 3 or lower[lw] < upper[lw]:
            return item
        return lw + item[len(w):]
    return fix


def clean_item(item: str) -> str:
    item = " ".join(item.split())  # collapse stray whitespace
    return item.rstrip(" .;,")     # the joiner adds its own punctuation


def join_items(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return "; ".join(items[:-1]) + "; and " + items[-1]


def combine(verdict: str, pros: list[str], cons: list[str], lowercase) -> str:
    verdict = " ".join(verdict.split())
    if not verdict.endswith(TERMINAL):
        verdict += "."
    parts = [verdict]
    pros = [lowercase(clean_item(p)) for p in pros if clean_item(p)]
    cons = [lowercase(clean_item(c)) for c in cons if clean_item(c)]
    if pros:
        parts.append(f"On the plus side: {join_items(pros)}.")
    if cons:
        parts.append(f"On the downside: {join_items(cons)}.")
    return " ".join(parts)


def main():
    if OUT_DIR.exists():
        raise SystemExit(f"{OUT_DIR} already exists; delete it first to rebuild.")

    files = {split: sorted((SRC_DIR / split).glob("*.json")) for split in SPLITS}
    lower, upper = build_case_vocab(f for split in SPLITS for f in files[split])
    lowercase = make_item_lowercaser(lower, upper)

    for split in SPLITS:
        out = OUT_DIR / split
        out.mkdir(parents=True)
        for path in files[split]:
            prod = json.loads(path.read_text(encoding="utf-8"))
            s = prod["website_summaries"][0]  # same choice as prepare_dataset.py
            record = {
                "website_summaries": [{
                    "verdict": combine(s["verdict"], s["pros"], s["cons"], lowercase),
                    "pros": s["pros"],
                    "cons": s["cons"],
                    "original_verdict": s["verdict"],
                }],
                "customer_reviews": prod["customer_reviews"],
            }
            # ASCII-escaped so it reads correctly even with open(path) on Windows
            (out / path.name).write_text(json.dumps(record, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        print(f"{split}: wrote {len(files[split])} files")


if __name__ == "__main__":
    main()
