"""
Offline generator for a synthetic, overall-NEGATIVE AMASUM-style dataset (no API calls).

Each synthetic product is seeded from a real AMASUM product in the matching split
(title + categories), so train/validation/test never share a seed product. For each
product the generator:
  1. maps it to a product group (kitchen appliance, audio, books, apparel, ...) and a noun,
  2. picks 2-4 core flaws and 1-3 genuine strengths that stay consistent for that product,
  3. writes 20-40 customer reviews with a planned mix of
       positive        (4-5 stars, ~15-35%)
       mixed_negative  (2-3 stars, names real positives but ends up negative, ~30-45%)
       pure_negative   (1-2 stars, the rest)
  4. writes an overall-negative summary (verdict + pros + cons) grounded in the flaws/strengths
     the reviews actually mention, always with more cons than pros.

Output mirrors datasets/amasum so src/prepare_dataset.load_split can read it:
  negative_data/training/*.json    (1000)
  negative_data/validation/*.json  (150)
  negative_data/test/*.json        (150)

Usage:
  python src/generate_negative_data.py            # full dataset
  python src/generate_negative_data.py --preview  # print one product, write nothing
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from negative_gen import banks as B

ROOT = Path(__file__).resolve().parent.parent
AMASUM_DIR = ROOT / "datasets" / "amasum"
OUT_DIR = ROOT / "negative_data"

# output folder -> (amasum split used for seeds, number of products)
SPLITS = {"training": ("train", 1000), "validation": ("valid", 150), "test": ("test", 150)}

SINGULAR_FOR_SUMMARY = {
    "headphones": "pair of headphones", "earbuds": "set of earbuds", "speakers": "set of speakers",
    "sheets": "sheet set", "vitamins": "supplement", "capsules": "supplement", "gummies": "supplement",
    "blocks": "block set", "treats": "treat", "dumbbells": "dumbbell set", "golf balls": "golf ball",
    "shoes": "shoe", "sneakers": "sneaker", "trainers": "trainer", "boots": "boot", "sandals": "sandal",
    "sunglasses": "pair of sunglasses", "gloves": "pair of gloves", "socks": "sock pack",
    "seat covers": "seat cover set", "wipers": "wiper set", "pens": "pen set", "markers": "marker set",
}
STARS_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
# first words that let a sentence be joined after "but"/"however" without reading as a fragment
SUBJECT_START = {"i", "i'm", "i've", "it", "it's", "its", "my", "mine", "the", "this", "these", "they", "there",
                 "there's", "we", "our", "nothing", "everything", "half", "some", "people", "pieces", "even",
                 "customer", "one", "several", "neither", "within", "a", "after", "by", "so", "no"}
BRIDGES = ["Unfortunately that's where the good news ends.", "But then the problems started.",
           "That's about all the good I can say.", "Sadly, that's where it ends.", "But there's a catch."]


# --------------------------------------------------------------------------- text helpers

def fill(text: str, ctx: dict, rng: random.Random) -> str:
    noun = ctx["noun"]
    if noun in B.PLURAL_NOUNS:
        text = re.sub(r"\b([Tt])his \{noun\}", lambda m: ("T" if m.group(1) == "T" else "t") + "hese {noun}", text)
    pools = {
        "time": B.TIMES, "longtime": B.LONG_TIMES, "relation": B.RELATIONS, "use": ctx["uses"],
        "num": [str(n) for n in range(3, 15)],
    }
    text = text.replace("{use}", rng.choice(ctx["uses"])) if "{use}" in text else text

    def sub(m):
        key = m.group(1)
        if key in pools:
            return rng.choice(pools[key])
        if key == "Pro":
            return ctx["pro"][:1].upper() + ctx["pro"][1:]
        return str(ctx[key])

    out = re.sub(r"\{(\w+)\}", sub, text)
    out = re.sub(r"\b([Aa]) ([aeiouAEIOU])", lambda m: m.group(1) + "n " + m.group(2), out)
    return out


def joinable(s: str) -> bool:
    return s.split(" ", 1)[0].lower().strip(",") in SUBJECT_START


def join_but(a: str, b: str, rng: random.Random) -> str:
    if joinable(b):
        return a.rstrip(".!") + ", but " + lower_first(b)
    return a + " " + rng.choice(BRIDGES) + " " + b


def lower_first(s: str) -> str:
    if s.split(" ", 1)[0] in ("I", "I'm", "I've", "I'd", "I'll", "Im", "Ive", "Id"):
        return s
    if len(s) > 1 and s[1].isupper():  # keep acronyms like "TV"
        return s
    return s[:1].lower() + s[1:]


def typo(word: str, rng: random.Random) -> str:
    if len(word) < 5 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def noisify(text: str, kind: str, rng: random.Random) -> str:
    if rng.random() < 0.10:
        text = text.replace("'", "")
    if rng.random() < 0.08:
        words = text.split(" ")
        j = rng.randrange(len(words))
        words[j] = typo(words[j], rng)
        text = " ".join(words)
    if kind == "pure_negative" and rng.random() < 0.08:
        text = re.sub(r"\.$", "!!", text)
    if kind == "pure_negative" and rng.random() < 0.05:
        words = text.split(" ")
        j = rng.randrange(len(words))
        if words[j].isalpha() and len(words[j]) > 3:
            words[j] = words[j].upper()
        text = " ".join(words)
    if rng.random() < 0.06:
        text = text.lower()
    return text


# --------------------------------------------------------------------------- product setup

def detect_group(title: str, categories: list[str]) -> str:
    cats = " | ".join(categories).lower()
    t = title.lower()
    if "books" in cats or "kindle" in cats:
        return "books"
    best, best_score = "generic", 0
    for name, g in B.GROUPS.items():
        score = sum(2 for k in g["match"] if k in cats) + sum(1 for k in g["match"] if re.search(rf"\b{re.escape(k)}\b", t))
        if score > best_score:
            best, best_score = name, score
    return best


def detect_noun(title: str) -> str | None:
    head = re.split(r",| - | with | for | \(|\||\[", title.lower())[0]
    # head segment: the last noun is usually the product ("Ninja Professional Blender")
    best, best_end = None, -1
    for key, noun in B.TITLE_NOUNS.items():
        for m in re.finditer(rf"\b{re.escape(key)}\b", head):
            if m.end() > best_end or (m.end() == best_end and len(key) > len(best[0])):
                best, best_end = (key, noun), m.end()
    if best:
        return best[1]
    # rest of the title: the first noun is more likely the product than a later accessory
    best, best_start = None, 10**9
    for key, noun in B.TITLE_NOUNS.items():
        m = re.search(rf"\b{re.escape(key)}\b", title.lower())
        if m and (m.start() < best_start or (m.start() == best_start and len(key) > len(best[0]))):
            best, best_start = (key, noun), m.start()
    return best[1] if best else None


def brand_of(title: str) -> str:
    w = title.split()[0] if title.split() else ""
    return w if w[:1].isupper() and w.isalpha() and len(w) > 2 else "this brand"


class Product:
    def __init__(self, seed: dict, rng: random.Random):
        self.rng = rng
        self.title = seed["title"]
        self.categories = seed["categories"]
        self.seed_asin = seed["asin"]
        cat_group = detect_group(self.title, self.categories)
        noun = detect_noun(self.title)
        if cat_group == "books":
            self.group, noun = "books", (noun if noun in ("book", "cookbook") else "book")
        elif noun in B.NOUN_GROUP:
            self.group = B.NOUN_GROUP[noun]
        else:
            self.group = cat_group
        self.noun_known = noun is not None
        self.noun = noun or rng.choice(["product", "product", "item"])
        g = B.GROUPS[self.group]
        uses = [u.split(":", 1)[1] if u.startswith("@") else u for u in g["uses"]
                if not u.startswith("@") or self.fits(u[1:].split(":", 1)[0].split(","))]
        low = (self.title + " " + " ".join(self.categories)).lower()
        hair = any(k in low for k in ("hair", "shampoo", "conditioner", "scalp"))
        self.ctx = {"noun": self.noun, "uses": uses or ["try it out"], "brand": brand_of(self.title), "pro": "",
                    "target": "hair" if hair else "skin", "area": "scalp" if hair else "skin"}
        self.story = {"pure_negative": g.get("story_neg", B.STORY_NEG),
                      "mixed_negative": g.get("story_mixed", B.STORY_MIXED),
                      "positive": g.get("story_pos", B.STORY_POS)}

        generic_ok = g.get("generic_ok", True)
        excluded = set(g.get("exclude_generic", []))
        group_flaws = [f for f in g["flaws"] if self.fits(B.ONLY.get((self.group, f["aspect"])))]
        if not self.noun_known and self.group in B.UNKNOWN_OK:
            group_flaws = [f for f in group_flaws if f["aspect"] in B.UNKNOWN_OK[self.group]]
        if not self.noun_known:  # product type unclear: stick to complaints that fit almost anything
            excluded |= {"build", "instructions"}
        generic_flaws = ([f for f in B.GENERIC_FLAWS if f["aspect"] not in excluded] if generic_ok
                         else [f for f in B.GENERIC_FLAWS if f["aspect"] in ("price", "description")])
        rng.shuffle(group_flaws)
        rng.shuffle(generic_flaws)

        n_core = rng.randint(2, 4)
        n_group = min(len(group_flaws), max(1, n_core - rng.choice([0, 1, 1])))
        core = group_flaws[:n_group]
        seen = {f["aspect"] for f in core}
        for f in generic_flaws:
            if len(core) >= n_core:
                break
            if f["aspect"] not in seen:
                core.append(f)
                seen.add(f["aspect"])
        self.core_flaws = core
        self.other_flaws = [f for f in group_flaws + generic_flaws if f["aspect"] not in seen]

        strengths = list(g["strengths"]) + ([x for x in B.GENERIC_STRENGTHS if x["aspect"] not in excluded]
                                            if generic_ok else [])
        strengths = [s for s in strengths if s["aspect"] not in seen]
        if not self.noun_known and self.group in B.UNKNOWN_OK:
            strengths = [s for s in strengths if s["aspect"] in B.UNKNOWN_OK_STRENGTHS]
        rng.shuffle(strengths)
        uniq, aspects = [], set()
        for s in strengths:
            if s["aspect"] not in aspects:
                uniq.append(s)
                aspects.add(s["aspect"])
        self.strengths = uniq[: rng.choice([1, 1, 2, 2, 3])] or [B.GROUPS["generic"]["strengths"][0]]

        self.flaw_mentions: Counter = Counter()
        self.strength_mentions: Counter = Counter()
        self.texts: set[str] = set()

    # ------------------------------------------------------------------ picking aspects
    def pick_flaw(self, exclude: set) -> dict:
        rng = self.rng
        if self.other_flaws and rng.random() < 0.15:
            pool = [f for f in self.other_flaws if f["np"] not in exclude] or self.other_flaws
            return rng.choice(pool)
        pool = [f for f in self.core_flaws if f["np"] not in exclude] or self.core_flaws
        weights = [1.0 / (1 + self.flaw_mentions[f["np"]]) for f in pool]
        return rng.choices(pool, weights)[0]

    def pick_strength(self, exclude: set) -> dict:
        pool = [s for s in self.strengths if s["np"] not in exclude] or self.strengths
        weights = [1.0 / (1 + self.strength_mentions[s["np"]]) for s in pool]
        return self.rng.choices(pool, weights)[0]

    def f(self, text: str) -> str:
        return fill(text, self.ctx, self.rng)

    def fits(self, nouns) -> bool:
        """nouns=None means no restriction; '?' admits products whose noun couldn't be detected."""
        return nouns is None or self.noun in nouns or (not self.noun_known and "?" in nouns)

    def choose(self, sentences: list[str]) -> str:
        """Pick a sentence; '@noun1,noun2:' prefixed sentences only apply to those product nouns."""
        ok = [x for x in sentences if not x.startswith("@")]
        tagged = [x.split(":", 1)[1] for x in sentences
                  if x.startswith("@") and self.fits(x[1:].split(":", 1)[0].split(","))]
        return self.rng.choice(tagged + ok if tagged or ok else [x.split(":", 1)[1] for x in sentences])

    # ------------------------------------------------------------------ reviews
    def target_sentences(self, length: str) -> int:
        return {"very_short": 1, "short": self.rng.randint(2, 3),
                "medium": self.rng.randint(4, 6), "long": self.rng.randint(7, 10)}[length]

    def build_review(self, kind: str, rating: int, length: str) -> tuple[str, str, list, list]:
        rng = self.rng
        target = self.target_sentences(length)
        used_flaws, used_strengths, body = [], [], []
        self.ctx["stars_word"] = STARS_WORD[rating]

        def flaw_sentence():
            fl = self.pick_flaw({x["np"] for x in used_flaws})
            used_flaws.append(fl)
            return self.f(self.choose(fl["neg"]))

        def strength_sentence(prefix=""):
            st = self.pick_strength({x["np"] for x in used_strengths})
            used_strengths.append(st)
            s = self.f(self.choose(st["pos"]))
            return prefix + (lower_first(s) if prefix and not prefix.endswith(". ") else s)

        if kind == "pure_negative":
            if target == 1:
                body = [rng.choice([flaw_sentence(), self.f(rng.choice(B.CLOSERS[kind])) + " " + flaw_sentence()])]
            else:
                if rng.random() < 0.6:
                    body.append(self.f(rng.choice(B.OPENERS[kind])))
                if rng.random() < 0.35 and target >= 4:
                    body.append(self.f(rng.choice(B.CONTEXT)))
                n_flaws = max(1, min(3, target - len(body) - 1))
                body += [flaw_sentence() for _ in range(n_flaws)]
                while len(body) < target - 1:
                    body.append(self.f(rng.choice(self.story[kind])) if rng.random() < 0.6 else flaw_sentence())
                body.append(self.f(rng.choice(B.CLOSERS[kind])))

        elif kind == "mixed_negative":
            if target == 1:
                st, fl = strength_sentence(), flaw_sentence()
                body = [join_but(st, fl, rng)]
            else:
                if rng.random() < 0.55:
                    body.append(self.f(rng.choice(B.OPENERS[kind])))
                if rng.random() < 0.35 and target >= 4:
                    body.append(self.f(rng.choice(B.CONTEXT)))
                body.append(strength_sentence(rng.choice(B.CONCESSION_PREFIX)))
                fl = flaw_sentence()
                if joinable(fl):
                    body.append(rng.choice(B.BUT) + lower_first(fl))
                else:
                    body += [rng.choice(BRIDGES), fl]
                while len(body) < target - 1:
                    r = rng.random()
                    if r < 0.45:
                        body.append(flaw_sentence())
                    elif r < 0.7 and len(used_strengths) < len(self.strengths):
                        body.append(strength_sentence(rng.choice(["Also, ", "", "And "])))
                    else:
                        body.append(self.f(rng.choice(self.story[kind])))
                body.append(self.f(rng.choice(B.CLOSERS[kind])))

        else:  # positive
            if target == 1:
                body = [rng.choice([self.f(rng.choice(B.OPENERS[kind])) + " " + strength_sentence(), strength_sentence()])]
            else:
                body.append(self.f(rng.choice(B.OPENERS[kind])))
                if rng.random() < 0.4 and target >= 3:
                    body.append(self.f(rng.choice(B.CONTEXT)))
                body.append(strength_sentence())
                while len(body) < target - 1:
                    r = rng.random()
                    mild = [fl for fl in self.core_flaws if fl["mild"]]
                    if r < 0.25 and mild and not used_flaws:
                        fl = rng.choice(mild)
                        used_flaws.append(fl)
                        body.append(self.f(self.choose(fl["mild"])))
                    elif r < 0.65:
                        body.append(strength_sentence())
                    else:
                        body.append(self.f(rng.choice(self.story[kind])))
                body.append(self.f(rng.choice(B.CLOSERS[kind])))

        # dedupe sentences while keeping order
        seen, sents = set(), []
        for s in body:
            if s not in seen:
                seen.add(s)
                sents.append(s)
        sep = " " if rng.random() < 0.9 else rng.choice(["  ", "... ", "\n"])
        text = noisify(sep.join(sents), kind, rng)
        title = self.make_title(kind, used_flaws, used_strengths, text)
        return title, text, used_flaws, used_strengths

    def make_title(self, kind, used_flaws, used_strengths, text) -> str:
        rng = self.rng
        r = rng.random()
        if r < 0.15:  # AMASUM titles are often the first sentence of the review
            first = re.split(r"(?<=[.!?])\s", text)[0]
            title = first if len(first) < 60 else " ".join(first.split()[:7]) + "..."
        elif kind != "positive" and used_flaws and r < 0.55:
            title = self.f(rng.choice(rng.choice(used_flaws)["titles"]))
        else:
            title = rng.choice(B.GENERIC_TITLES[kind])
        if rng.random() < 0.1:
            title = title.lower()
        return title

    def plan(self) -> list[tuple[str, int, str]]:
        rng = self.rng
        n = rng.randint(20, 40)
        n_pos = max(2, round(n * rng.uniform(0.15, 0.35)))
        n_mixed = max(3, round(n * rng.uniform(0.30, 0.45)))
        kinds = ["positive"] * n_pos + ["mixed_negative"] * n_mixed + ["pure_negative"] * (n - n_pos - n_mixed)
        rng.shuffle(kinds)
        stars = {"positive": ([5, 4], [0.6, 0.4]), "mixed_negative": ([3, 2], [0.45, 0.55]),
                 "pure_negative": ([1, 2], [0.8, 0.2])}
        lengths = (["very_short", "short", "medium", "long"], [0.10, 0.30, 0.37, 0.23])
        while True:  # redraw star ratings until the product is clearly negative on average
            plan = [(k, rng.choices(*stars[k])[0], rng.choices(*lengths)[0]) for k in kinds]
            if sum(r for _, r, _ in plan) / len(plan) <= 2.9:
                return plan

    def author(self) -> str:
        rng = self.rng
        r = rng.random()
        if r < 0.45:
            return rng.choice(B.HANDLES)
        if r < 0.85:
            return f"{rng.choice(B.FIRST_NAMES)} {rng.choice('ABCDEFGHJKLMNPRSTW')}."
        return f"{rng.choice(B.FIRST_NAMES).lower()}{rng.randint(1, 99)}"

    def reviews(self) -> list[dict]:
        rng = self.rng
        out = []
        for kind, rating, length in self.plan():
            for _ in range(8):
                title, text, used_f, used_s = self.build_review(kind, rating, length)
                if text not in self.texts:
                    break
            self.texts.add(text)
            for fl in used_f:
                if kind != "positive":
                    self.flaw_mentions[fl["np"]] += 1
            for st in used_s:
                self.strength_mentions[st["np"]] += 1
            out.append({
                "title": title,
                "text": text,
                "rating": float(rating),
                "verified": rng.random() < 0.85,
                "author": self.author(),
                "helpful_votes": max(0, int(rng.paretovariate(1.3)) - 1),
                "publication_date": int(f"20{rng.randint(15, 21)}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}"),
                "sentiment": kind,
            })
        return out

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict:
        rng = self.rng
        all_flaws = {f["np"]: f for f in self.core_flaws + self.other_flaws}
        core_sorted = sorted(self.core_flaws, key=lambda f: -self.flaw_mentions[f["np"]])
        extra = [all_flaws[np] for np, c in self.flaw_mentions.most_common()
                 if c >= 2 and np not in {f["np"] for f in self.core_flaws}]
        cons_flaws = (core_sorted + extra)[: rng.randint(max(2, len(core_sorted)), 5)]
        pros_str = [s for s in self.strengths if self.strength_mentions[s["np"]] > 0] or self.strengths[:1]
        while len(pros_str) >= len(cons_flaws) and len(pros_str) > 1:
            pros_str = pros_str[:-1]

        noun = SINGULAR_FOR_SUMMARY.get(self.noun, self.noun)
        tone = rng.choice(list(B.VERDICTS))
        template = rng.choice(B.VERDICTS[tone])
        ctx = {"noun": noun, "pro": pros_str[0]["np"], "con1": cons_flaws[0]["np"], "con2": cons_flaws[1]["np"],
               "uses": [], "brand": ""}
        verdict = fill(template, ctx, rng)
        verdict = verdict[:1].upper() + verdict[1:]
        return {
            "verdict": verdict,
            "pros": [s["pro"] for s in pros_str],
            "cons": [f["con"] for f in cons_flaws],
            "aspects": {},
            "publication_date": "",
            "rating": "",
            "source": "synthetic",
        }

    def to_json(self) -> dict:
        reviews = self.reviews()
        summ = self.summary()
        mean = sum(r["rating"] for r in reviews) / len(reviews)
        return {
            "website_summaries": [summ],
            "customer_reviews": reviews,
            "product_meta": {
                "title": self.title,
                "rating": round(mean, 1),
                "categories": self.categories,
                "seed_asin": self.seed_asin,
                "product_group": self.group,
                "synthetic": True,
                "overall_sentiment": "negative",
            },
        }


# --------------------------------------------------------------------------- seeds / main

def load_seeds(split: str, n: int, rng: random.Random) -> list[dict]:
    paths = sorted((AMASUM_DIR / split).glob("*.json"))
    rng.shuffle(paths)
    seeds = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            meta = json.load(f).get("product_meta", {})
        title = (meta.get("title") or "").strip()
        if title and len(title) < 300:
            seeds.append({"asin": p.stem, "title": title, "categories": meta.get("categories") or []})
        if len(seeds) == n:
            return seeds
    raise SystemExit(f"Only {len(seeds)} usable seeds in {split}, need {n}")


def validate(prod: dict) -> None:
    revs = prod["customer_reviews"]
    kinds = Counter(r["sentiment"] for r in revs)
    s = prod["website_summaries"][0]
    assert 20 <= len(revs) <= 40, len(revs)
    assert kinds["positive"] >= 2 and kinds["mixed_negative"] + kinds["pure_negative"] > kinds["positive"]
    assert prod["product_meta"]["rating"] <= 3.0, prod["product_meta"]["rating"]
    assert len(s["cons"]) > len(s["pros"]) >= 1 and s["verdict"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--preview", action="store_true", help="print one generated product and exit")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.preview:
        seed = load_seeds("train", 1, rng)[0]
        print(json.dumps(Product(seed, rng).to_json(), indent=1, ensure_ascii=False))
        return

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    stats = Counter()
    for folder, (split, n) in SPLITS.items():
        out = OUT_DIR / folder
        out.mkdir(parents=True)
        for i, seed in enumerate(load_seeds(split, n, rng)):
            prod = Product(seed, rng).to_json()
            validate(prod)
            stats[prod["product_meta"]["product_group"]] += 1
            # default ensure_ascii keeps files readable by prepare_dataset.py's plain open()
            (out / f"neg_{folder}_{i:04d}_{seed['asin']}.json").write_text(json.dumps(prod, indent=1), encoding="utf-8")
        print(f"{folder}: wrote {n} products to {out}")
    print("product groups:", dict(stats.most_common()))


if __name__ == "__main__":
    main()
