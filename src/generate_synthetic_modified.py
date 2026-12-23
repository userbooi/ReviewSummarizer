"""
Offline generator for datasets/neg_data_modified: synthetic overall-NEGATIVE and overall-MIXED examples
(75% restaurants, 25% products) plus 2,250 real AmaSum examples, all in the amasum_modified format:

    {verdict} On the plus side: {pro}; ...; and {pro}. On the downside: {con}; ...; and {con}.

Negative examples: harsh verdict, 3-5 cons, 0-1 pros; most reviews negative, ~75% of examples include a
few positive reviews. Mixed examples: verdict leans with the share of positive reviews (30-70%), and pros
and cons are equal in number. Every pro/con and verdict phrase comes from aspects the example's reviews
actually mention, ranked by how often they are mentioned; menu items in summaries are ones reviews named.

Products reuse the Product class and phrase banks from generate_negative_data.py (seeded from real
AmaSum product titles in the matching split); restaurants use synth_gen/restaurant_banks.py.

Output (same layout as datasets/amasum_modified, read by prepare_dataset.py):
  datasets/neg_data_modified/{train,valid,test}/
      amasum_*.json   (train only: 2,250 files copied from amasum_modified/train)
      mixed_*.json    (3000 / 100 / 100)
      neg_*.json      (2250 / 100 / 100)

With --dataset positive it instead builds datasets/positive_data: overall-POSITIVE examples
(75% restaurants, 25% products), pos_*.json (1500 / 100 / 100). Mostly 4-5 star reviews (about 30% of
examples have no negative review at all); 2-5 pros from the most-praised aspects; 0 or 1 con, only when
reviews actually complained about it, with a hedged lead that matches how many reviews did.

Usage (from the project root):
  python src/generate_synthetic_modified.py                         # build neg_data_modified
  python src/generate_synthetic_modified.py --dataset positive      # build positive_data
  python src/generate_synthetic_modified.py --preview 4             # print 4 examples of each kind, write nothing
  python src/generate_synthetic_modified.py --dataset positive --preview 4
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from build_amasum_modified import clean_item, join_items  # noqa: E402
from generate_negative_data import (Product, SINGULAR_FOR_SUMMARY, join_but, load_seeds,  # noqa: E402
                                    lower_first, noisify)
from negative_gen import banks as PB  # noqa: E402
from synth_gen import restaurant_banks as RB  # noqa: E402
from synth_gen import phrase_variants as PV  # noqa: E402
from synth_gen import summary_banks as SB  # noqa: E402

ROOT = SRC.parent
AMASUM_MOD_TRAIN = ROOT / "datasets" / "amasum_modified" / "train"
DATASETS = {
    "negmixed": (ROOT / "datasets" / "neg_data_modified",
                 {"train": {"mixed": 3000, "neg": 2250}, "valid": {"mixed": 100, "neg": 100}, "test": {"mixed": 100, "neg": 100}}),
    "positive": (ROOT / "datasets" / "positive_data",
                 {"train": {"pos": 1500}, "valid": {"pos": 100}, "test": {"pos": 100}}),
}
# quantifiers that would misstate how many reviews raised a positive summary's single complaint
ONE_REVIEW_WRONG = re.compile(r"\b(a few|a handful|some|several|occasional|sporadic)\b", re.I)
MANY_REVIEWS_WRONG = re.compile(r"\b(a lone (complaint|grumble|gripe|report)|a single complaint|one-off|one reviewer)\b", re.I)
# words that make a complaint sound frequent or severe; a positive summary's single con avoids them
INTENSE = re.compile(r"\b(constant|constantly|frequent|frequently|often|always|never|regularly|routinely|painfully|excessive|endless|frustrating|worrying|"
                     r"chronic|persistent|terrible|awful|horrible|unsanitary|repeated|recurring)\b", re.I)
# AmaSum examples are mixed in by prepare_dataset.py, so none are copied here
AMASUM_TRAIN = 0
RESTAURANT_SHARE = 0.75

STARS = {"positive": ([5, 4], [0.7, 0.3]), "mixed_positive": ([4, 3], [0.75, 0.25]),
         "mixed_negative": ([3, 2], [0.45, 0.55]), "pure_negative": ([1, 2], [0.8, 0.2])}
LENGTHS = (["very_short", "short", "medium", "long"], [0.18, 0.37, 0.30, 0.15])


# =========================================================================== text helpers
ITEM_SLOT = re.compile(r"(?P<pre>\b(?:[Aa]n?|[Tt]hat|[Tt]his) )?\{(?P<slot>dish|drink|dessert|item)\}"
                       r"(?P<post> (?:was|is|has|earns|tastes|disappoints|underwhelms|falls|wins|draws)\b)?")
PLURAL_VERB = {"was": "were", "is": "are", "has": "have", "earns": "earn", "tastes": "taste", "disappoints": "disappoint",
               "underwhelms": "underwhelm", "falls": "fall", "wins": "win", "draws": "draw"}
SINGULAR_ITEMS = {"mac and cheese", "biscuits and gravy", "bangers and mash", "chicken and waffles", "fish and chips",
                  "mashed potatoes and gravy", "box of donut holes", "chips and salsa"}
OPTION = re.compile(r"\[([^\[\]]*)\]")


def is_plural(item: str) -> bool:
    if item in SINGULAR_ITEMS:
        return False
    last = item.split()[-1]
    return last.endswith("s") and not last.endswith(("ss", "us"))


def fix_articles(text: str) -> str:
    return re.sub(r"\b([Aa]) (?=[aeiouAEIOUéÉ])", lambda m: m.group(1) + "n ", text)


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def lower_lead(s: str) -> str:
    """Lowercase an item's first word for mid-sentence use, unless it is 'I', an acronym or a name-like word."""
    w = s.split(" ", 1)[0]
    if w == "I" or not w[:1].isupper() or (len(w) > 1 and not w[1:].replace("-", "").replace("'", "").islower()):
        return s
    return s[:1].lower() + s[1:]


def join_np(nps: list[str], rng: random.Random) -> str:
    if len(nps) == 1:
        return nps[0]
    if len(nps) == 2:
        return f"{nps[0]} {rng.choice(['and'] * 8 + ['as well as', 'along with', 'coupled with', 'plus'])} {nps[1]}"
    return ", ".join(nps[:-1]) + ", and " + nps[-1]


def expand_options(frame: str, rng: random.Random) -> str:
    while True:
        new = OPTION.sub(lambda m: rng.choice(m.group(1).split("|")), frame, count=1)
        if new == frame:
            return frame
        frame = new


def combine(verdict: str, pros: list[str], cons: list[str]) -> str:
    parts = [verdict if verdict.endswith((".", "!", "?")) else verdict + "."]
    pros = [lower_lead(clean_item(p)) for p in pros if clean_item(p)]
    cons = [lower_lead(clean_item(c)) for c in cons if clean_item(c)]
    if pros:
        parts.append(f"On the plus side: {join_items(pros)}.")
    if cons:
        parts.append(f"On the downside: {join_items(cons)}.")
    return " ".join(parts)


def weighted_sample(pool: list, weights: list[float], k: int, rng: random.Random) -> list:
    pool, weights, out = list(pool), list(weights), []
    while pool and len(out) < k:
        i = rng.choices(range(len(pool)), weights)[0]
        out.append(pool.pop(i))
        weights.pop(i)
    return out


# =========================================================================== summary building
class Summarizer:
    """Builds verdict + pros + cons from ranked aspects. Aspects are adapter objects with .np(pol) and .bullet(pol)."""

    def __init__(self, domain: str, subjects: list[str], kind_noun: str, rng: random.Random):
        self.domain, self.subjects, self.kind_noun, self.rng = domain, subjects, kind_noun, rng
        self.words = SB.DOMAIN_WORDS[domain]

    def verdict(self, frames: list[str], negs: list[str], poss: list[str]) -> str:
        rng = self.rng
        subj = rng.choice(self.subjects)
        w = self.words
        values = {
            "subj": subj, "at_subj": ("at " if self.domain == "restaurant" else "with ") + subj,
            "kind": self.kind_noun, "negs": join_np(negs, rng) if negs else "", "poss": join_np(poss, rng) if poss else "",
            "pos1": poss[0] if poss else "",
        }
        pickers = {"people": w["people"], "person": w["person"], "experience": w["experience"], "try": w["try_"],
                   "try_obj": w["try_obj"], "return": w["return_"], "try_noun": w["try_noun"]}
        text = expand_options(rng.choice(frames), rng)

        def sub(m):
            key = m.group(1)
            low = key[:1].lower() + key[1:]
            val = values[low] if low in values else rng.choice(pickers[low])
            return cap(val) if key[:1].isupper() else val

        text = re.sub(r"\{(\w+)\}", sub, text)
        text = fix_articles(re.sub(r"\s+", " ", text)).strip()
        return cap(text)

    def build(self, kind: str, lean: str | None, flaws: list, strengths: list) -> dict | None:
        """flaws / strengths: aspect adapters ranked by mentions (most mentioned first), all mentioned >= 1."""
        rng = self.rng
        if kind == "pos":
            return self._build_pos(flaws, strengths)
        if kind == "neg":
            if len(flaws) < 2:
                return None
            cons_a = flaws[: rng.randint(3, 5)]
            pros_a = strengths[:1] if strengths and rng.random() < 0.5 else []
            negs = [a.np("neg") for a in cons_a[: rng.choice([2, 2, 3])]]
            if pros_a and rng.random() < 0.65:
                verdict = self.verdict(SB.HARSH_WITH_PRO, negs, [pros_a[0].np("pos")])
            else:
                verdict = self.verdict(SB.HARSH, negs, [])
        else:
            k = min(rng.randint(2, 4), len(flaws), len(strengths))
            if k < 2:
                return None
            cons_a, pros_a = flaws[:k], strengths[:k]
            negs = [a.np("neg") for a in cons_a[:2]]
            poss = [a.np("pos") for a in pros_a[: rng.choice([1, 2, 2])]]
            frames = {"lean_neg": SB.LEAN_NEG, "balanced": SB.BALANCED, "lean_pos": SB.LEAN_POS}[lean]
            verdict = self.verdict(frames, negs, poss)
        pros = self._unique([a.bullet("pos") for a in pros_a])
        cons = self._unique([a.bullet("neg") for a in cons_a])
        return {"verdict": verdict, "pros": pros, "cons": cons}

    def _build_pos(self, flaws: list, strengths: list) -> dict | None:
        rng = self.rng
        k = min(rng.randint(3, 5), len(strengths))
        if k < 2:
            return None
        pros_a = strengths[:k]
        poss = [a.np("pos") for a in pros_a[: rng.choice([1, 2, 2, 3])]]
        con_a = flaws[0] if flaws else None
        if con_a is not None and con_a.count < 2 and rng.random() < 0.5:
            con_a = None  # a complaint from a single review is left out half the time
        con_np = self._mild_np(con_a) if con_a is not None else None
        pros = self._unique([a.bullet("pos") for a in pros_a])
        if con_np is None:
            return {"verdict": self.verdict(SB.POSITIVE, [], poss), "pros": pros, "cons": []}
        leads = SB.POS_CON_LEADS_ONE if con_a.count < 2 else SB.POS_CON_LEADS_FEW
        lead = rng.choice(leads)
        if lead == "" and re.match(r"(the|a|an) ", con_np):
            lead = rng.choice([l for l in leads if l])
        con = lead + con_np if lead else cap(con_np)
        if rng.random() < 0.85:
            # the verdict's quantifier must agree with how many reviews raised the complaint
            wrong = ONE_REVIEW_WRONG if con_a.count < 2 else MANY_REVIEWS_WRONG
            for _ in range(40):
                verdict = self.verdict(SB.POSITIVE_WITH_CON, [con_np], poss)
                if not wrong.search(verdict):
                    break
            else:
                verdict = self.verdict(SB.POSITIVE, [], poss)
        else:
            verdict = self.verdict(SB.POSITIVE, [], poss)
        return {"verdict": verdict, "pros": pros, "cons": [con]}

    def _mild_np(self, aspect) -> str | None:
        for _ in range(25):
            np = aspect.np("neg")
            if not INTENSE.search(np):
                return np
        return None

    @staticmethod
    def _unique(bullets: list[str]) -> list[str]:
        seen, out = set(), []
        for b in bullets:
            if b.lower() not in seen:
                seen.add(b.lower())
                out.append(b)
        return out


# =========================================================================== restaurants
class RestAspect:
    """Adapter: a restaurant aspect plus the venue's record of which menu items reviews mentioned for it."""

    def __init__(self, spec: dict, venue: "Restaurant"):
        self.spec, self.venue, self.key = spec, venue, spec["key"]
        self.phrases = PV.REST.get(self.key, spec)
        self.count = 0  # number of reviews that mentioned this aspect with this polarity

    def _fill_summary(self, options: list[str], pol: str) -> str:
        rng = self.venue.rng
        items = self.venue.items_said[(self.key, pol)]
        usable = [o for o in options if "{item}" not in o or items]
        text = expand_options(rng.choice(usable), rng)
        if "{item}" in text:
            item = items.most_common(1)[0][0]
            text = self.venue.substitute_item(text, item)
        return fix_articles(text)

    def np(self, pol: str) -> str:
        return self._fill_summary(self.phrases["npp" if pol == "pos" else "npn"], pol)

    def bullet(self, pol: str) -> str:
        rng = self.venue.rng
        text = self._fill_summary(self.phrases["pro" if pol == "pos" else "con"], pol)
        leads = SB.PRO_LEADS if pol == "pos" else SB.CON_LEADS
        if self.count < SB.FREQUENT_MIN:
            leads = [l for l in leads if not l.startswith(SB.FREQUENT_WORDS)]
        lead = rng.choice(leads)
        return lead + lower_lead(text) if lead else text


class Restaurant:
    def __init__(self, mode: str, rng: random.Random):
        self.mode, self.rng = mode, rng
        self.vtype = rng.choice(list(RB.VENUES))
        v = RB.VENUES[self.vtype]
        self.v = v
        self.venue = rng.choice(v["nouns"])
        flags = {f for f in v["flags"] if not f.endswith("?")}
        if "drive_thru?" in v["flags"] and rng.random() < 0.4:
            flags.add("drive_thru")
        self.flags = flags
        applicable = [a for a in RB.ASPECTS if a.get("needs", set()) <= flags]
        # a well-loved place rarely has hygiene complaints; keep its occasional gripes to everyday ones
        flaw_pool = [a for a in applicable if a["key"] != "hygiene"] if mode == "pos" else applicable
        weights = [3.0 if a["key"] in v["focus"] else 1.0 for a in flaw_pool]
        n_flaws = {"neg": rng.randint(3, 5), "mixed": rng.randint(2, 4), "pos": rng.randint(1, 2)}[mode]
        self.core_flaws = weighted_sample(flaw_pool, weights, n_flaws, rng)
        rest = [a for a in applicable if a not in self.core_flaws]
        n_str = {"neg": rng.randint(1, 2), "mixed": rng.randint(2, 4), "pos": rng.randint(3, 5)}[mode]
        self.strengths = weighted_sample(rest, [3.0 if a["key"] in v["focus"] else 1.0 for a in rest], n_str, rng)
        self.other_flaws = [a for a in rest if a not in self.strengths]
        self.flaw_mentions, self.strength_mentions = Counter(), Counter()
        self.items_said: dict = defaultdict(Counter)
        self.texts: set[str] = set()

    # ------------------------------------------------------------------ filling
    def substitute_item(self, text: str, item: str) -> str:
        return ITEM_SLOT.sub(lambda m: self._item_text(m, item), text)

    def _item_text(self, m, item: str) -> str:
        pre, post = m.group("pre") or "", m.group("post") or ""
        plural = is_plural(item)
        if pre.strip().lower() in ("a", "an"):
            pre = "" if plural else ("an " if item[0].lower() in "aeioué" else "a ")
            if m.group("pre")[0].isupper():
                pre = cap(pre)
        elif plural and pre.strip().lower() in ("this", "that"):
            word = {"this": "these", "that": "those"}[pre.strip().lower()]
            pre = (cap(word) if pre[0].isupper() else word) + " "
        if plural and post:
            post = " " + PLURAL_VERB[post.strip()]
        return pre + item + post

    def fill(self, text: str, aspect: str | None = None, pol: str | None = None) -> str:
        rng = self.rng
        pools = {"dish": self.v["dishes"], "drink": self.v["drinks"], "dessert": self.v["desserts"]}

        def item_sub(m):
            item = rng.choice(pools[m.group("slot")])
            if aspect:
                self.items_said[(aspect, pol)][item] += 1
            return self._item_text(m, item)

        text = ITEM_SLOT.sub(item_sub, text)
        other = {"staff": self.v["staff"], "venue": [self.venue], "wait": RB.WAITS, "day": RB.DAYS, "meal": RB.MEALS,
                 "relation": RB.RELATIONS, "num": [str(n) for n in range(3, 11)], "clock": RB.CLOCKS}
        text = re.sub(r"\{(\w+)\}", lambda m: rng.choice(other[m.group(1)]), text)
        return fix_articles(text)

    # ------------------------------------------------------------------ picking aspects
    def pick_flaw(self, exclude: set) -> dict:
        rng = self.rng
        if self.other_flaws and rng.random() < 0.12:
            pool = [a for a in self.other_flaws if a["key"] not in exclude] or self.other_flaws
            return rng.choice(pool)
        pool = [a for a in self.core_flaws if a["key"] not in exclude] or self.core_flaws
        return rng.choices(pool, [1.0 / (1 + self.flaw_mentions[a["key"]]) for a in pool])[0]

    def pick_strength(self, exclude: set) -> dict:
        pool = [a for a in self.strengths if a["key"] not in exclude] or self.strengths
        return self.rng.choices(pool, [1.0 / (1 + self.strength_mentions[a["key"]]) for a in pool])[0]

    # ------------------------------------------------------------------ reviews
    def build_review(self, kind: str, length: str):
        rng = self.rng
        target = {"very_short": 1, "short": rng.randint(2, 3), "medium": rng.randint(4, 6), "long": rng.randint(7, 10)}[length]
        used_f, used_s, body = [], [], []
        counted_flaws = []  # complaints that count as mentions (not gentle gripes)
        used_templates: set[str] = set()

        def choose(options: list[str]) -> str:
            # never reuse a sentence pattern within one review
            fresh = [o for o in options if o not in used_templates] or options
            o = rng.choice(fresh)
            used_templates.add(o)
            return o

        def flaw():
            a = self.pick_flaw({x["key"] for x in used_f})
            used_f.append(a)
            counted_flaws.append(a)
            return self.fill(choose(a["neg"]), a["key"], "neg")

        def strength():
            a = self.pick_strength({x["key"] for x in used_s})
            used_s.append(a)
            return self.fill(choose(a["pos"]), a["key"], "pos")

        def gripe():
            if rng.random() < 0.6:
                return flaw()
            mild = [a for a in self.core_flaws if a.get("mild")]
            if not mild:
                return flaw()
            a = rng.choice(mild)
            used_f.append(a)
            return self.fill(choose(a["mild"]))

        f = self.fill
        if kind == "pure_negative":
            if target == 1:
                body = [flaw() if rng.random() < 0.7 else f(choose(RB.OPENERS[kind])) + " " + flaw()]
            else:
                if rng.random() < 0.6:
                    body.append(f(choose(RB.OPENERS[kind])))
                if rng.random() < 0.35 and target >= 4:
                    body.append(f(choose(RB.CONTEXT)))
                body += [flaw() for _ in range(max(1, min(3, target - len(body) - 1)))]
                while len(body) < target - 1:
                    body.append(f(choose(RB.STORY[kind])) if rng.random() < 0.5 else flaw())
                body.append(f(choose(RB.CLOSERS[kind])))
        elif kind == "mixed_negative":
            if target == 1:
                body = [join_but(strength(), flaw(), rng)]
            else:
                if rng.random() < 0.55:
                    body.append(f(choose(RB.OPENERS[kind])))
                if rng.random() < 0.3 and target >= 4:
                    body.append(f(choose(RB.CONTEXT)))
                pre = rng.choice(RB.CONCESSION)
                s = strength()
                body.append(pre + (lower_first(s) if pre and not pre.endswith(". ") else s))
                body.append(rng.choice(RB.BUT) + lower_first(flaw()))
                while len(body) < target - 1:
                    r = rng.random()
                    body.append(flaw() if r < 0.5 else strength() if r < 0.65 else f(choose(RB.STORY[kind])))
                body.append(f(choose(RB.CLOSERS[kind])))
        elif kind == "mixed_positive":
            if target == 1:
                body = [strength() + " " + rng.choice(RB.GRIPE_PREFIX) + lower_first(gripe())]
            else:
                if rng.random() < 0.6:
                    body.append(f(choose(RB.OPENERS[kind])))
                if rng.random() < 0.3 and target >= 4:
                    body.append(f(choose(RB.CONTEXT)))
                body.append(strength())
                while len(body) < target - 2:
                    body.append(strength() if rng.random() < 0.6 else f(choose(RB.STORY[kind])))
                pre = rng.choice(RB.GRIPE_PREFIX)
                g = gripe()
                body.append(pre + (lower_first(g) if pre else g))
                body.append(f(choose(RB.CLOSERS[kind])))
        else:  # positive
            if target == 1:
                body = [strength() if rng.random() < 0.6 else f(choose(RB.OPENERS[kind])) + " " + strength()]
            else:
                if rng.random() < 0.7:
                    body.append(f(choose(RB.OPENERS[kind])))
                if rng.random() < 0.35 and target >= 3:
                    body.append(f(choose(RB.CONTEXT)))
                body.append(strength())
                while len(body) < target - 1:
                    body.append(strength() if rng.random() < 0.6 else f(choose(RB.STORY[kind])))
                if rng.random() < 0.7:
                    body.append(f(choose(RB.CLOSERS[kind])))

        seen, sents = set(), []
        for s in body:
            if s not in seen:
                seen.add(s)
                sents.append(s)
        sep = " " if rng.random() < 0.9 else rng.choice(["  ", "\n", "... "])
        text = noisify(sep.join(sents), kind, rng)
        return text, counted_flaws if kind != "positive" else [], used_s

    def plan(self) -> list[tuple[str, int, str]]:
        rng = self.rng
        n = rng.randint(6, 28)
        if self.mode == "pos":
            n_neg = 0 if rng.random() < 0.3 else max(1, round(n * rng.uniform(0.04, 0.18)))
            n_mpos = round((n - n_neg) * rng.uniform(0.0, 0.35))
            kinds = (["positive"] * (n - n_neg - n_mpos) + ["mixed_positive"] * n_mpos
                     + [("mixed_negative" if rng.random() < 0.7 else "pure_negative") for _ in range(n_neg)])
            rng.shuffle(kinds)
            for _ in range(50):
                plan = [(k, rng.choices(*STARS[k])[0], rng.choices(*LENGTHS)[0]) for k in kinds]
                if sum(r for _, r, _ in plan) / len(plan) >= 4.0:
                    return plan
            return plan
        if self.mode == "neg":
            has_pos = rng.random() < 0.75
            n_pos = max(1, round(n * rng.uniform(0.06, 0.22))) if has_pos else 0
            n_mneg = round(n * rng.uniform(0.2, 0.4))
            pos_kinds = [rng.choice(["positive", "positive", "mixed_positive"]) for _ in range(n_pos)]
            kinds = pos_kinds + ["mixed_negative"] * n_mneg + ["pure_negative"] * (n - n_pos - n_mneg)
        else:
            n_pos = min(n - 2, max(2, round(n * rng.uniform(0.3, 0.7))))
            n_neg = n - n_pos
            pos_kinds = [("positive" if rng.random() < 0.55 else "mixed_positive") for _ in range(n_pos)]
            neg_kinds = [("mixed_negative" if rng.random() < 0.5 else "pure_negative") for _ in range(n_neg)]
            kinds = pos_kinds + neg_kinds
        rng.shuffle(kinds)
        while True:
            plan = [(k, rng.choices(*STARS[k])[0], rng.choices(*LENGTHS)[0]) for k in kinds]
            if self.mode != "neg" or sum(r for _, r, _ in plan) / len(plan) <= 2.6:
                return plan

    def reviews(self) -> list[dict]:
        rng = self.rng
        out = []
        for kind, rating, length in self.plan():
            for _ in range(8):
                text, flaws, strengths = self.build_review(kind, length)
                if text not in self.texts:
                    break
            self.texts.add(text)
            for a in flaws:
                self.flaw_mentions[a["key"]] += 1
            for a in strengths:
                self.strength_mentions[a["key"]] += 1
            out.append(review_record(text, rating, kind, rng))
        return out

    def ranked(self, which: str) -> list[RestAspect]:
        mentions = self.flaw_mentions if which == "neg" else self.strength_mentions
        specs = {a["key"]: a for a in RB.ASPECTS}
        out = []
        for k, c in mentions.most_common():
            if c >= 1:
                a = RestAspect(specs[k], self)
                a.count = c
                out.append(a)
        return out

    def subjects(self) -> list[str]:
        v = self.venue
        subj = [f"this {v}", f"the {v}", "this spot", "this place"]
        if v == "location":
            subj = ["this location", "this branch", "this spot"]
        return subj


# =========================================================================== products
class ProdAspect:
    """Adapter for a product flaw/strength from negative_gen/banks.py."""

    def __init__(self, spec: dict, product: Product, rng: random.Random):
        self.spec, self.product, self.rng = spec, product, rng
        self.count = 0
        if any(spec is g for g in PB.GENERIC_FLAWS):
            self.variants = PV.PRODUCT_FLAWS.get(spec["aspect"])
        elif any(spec is g for g in PB.GENERIC_STRENGTHS):
            self.variants = PV.PRODUCT_STRENGTHS.get(spec["aspect"])
        else:
            self.variants = None

    def np(self, pol: str) -> str:
        if self.variants:
            return expand_options(self.rng.choice(self.variants["np"]), self.rng)
        return self.product.f(self.spec["np"])

    def bullet(self, pol: str) -> str:
        rng = self.rng
        if self.variants and rng.random() < 0.85:
            return expand_options(rng.choice(self.variants["bullet"]), rng)
        own = self.spec["pro" if pol == "pos" else "con"]
        if rng.random() < 0.45:
            return self.product.f(own)
        frames = SB.PRODUCT_PRO_FRAMES if pol == "pos" else SB.PRODUCT_CON_FRAMES
        if self.count < SB.FREQUENT_MIN:
            frames = [f for f in frames if not f.startswith(("Many ", "Recurring "))]
        frame = rng.choice(frames)
        np = self.np(pol)
        return frame.replace("{Np}", cap(np)).replace("{np}", np)


class MixedProduct(Product):
    """A Product with more strengths and a plan whose positive share varies between 30% and 70%."""
    STRENGTH_RANGE = (2, 4)

    def __init__(self, seed: dict, rng: random.Random):
        super().__init__(seed, rng)
        g = PB.GROUPS[self.group]
        generic_ok = g.get("generic_ok", True)
        excluded = set(g.get("exclude_generic", []))
        if not self.noun_known:
            excluded |= {"build", "instructions"}
        pool = list(g["strengths"]) + ([x for x in PB.GENERIC_STRENGTHS if x["aspect"] not in excluded]
                                       if generic_ok else [])
        seen = {f["aspect"] for f in self.core_flaws}
        pool = [s for s in pool if s["aspect"] not in seen]
        if not self.noun_known and self.group in PB.UNKNOWN_OK:
            pool = [s for s in pool if s["aspect"] in PB.UNKNOWN_OK_STRENGTHS]
        rng.shuffle(pool)
        uniq, aspects = [], set()
        for s in pool:
            if s["aspect"] not in aspects:
                uniq.append(s)
                aspects.add(s["aspect"])
        if len(uniq) >= 2:
            self.strengths = uniq[: rng.randint(*self.STRENGTH_RANGE)]

    def plan(self) -> list[tuple[str, int, str]]:
        rng = self.rng
        n = rng.randint(12, 34)
        n_pos = min(n - 3, max(3, round(n * rng.uniform(0.3, 0.7))))
        n_neg = n - n_pos
        n_mneg = round(n_neg * rng.uniform(0.35, 0.65))
        kinds = ["positive"] * n_pos + ["mixed_negative"] * n_mneg + ["pure_negative"] * (n_neg - n_mneg)
        rng.shuffle(kinds)
        stars = {"positive": ([5, 4], [0.6, 0.4]), "mixed_negative": ([3, 2], [0.5, 0.5]),
                 "pure_negative": ([1, 2], [0.8, 0.2])}
        lengths = (["very_short", "short", "medium", "long"], [0.10, 0.30, 0.37, 0.23])
        return [(k, rng.choices(*stars[k])[0], rng.choices(*lengths)[0]) for k in kinds]


class PositiveProduct(MixedProduct):
    """A well-reviewed Product: 3-5 strengths, 1-2 things that occasionally go wrong, mostly 4-5 star reviews."""
    STRENGTH_RANGE = (3, 5)

    def __init__(self, seed: dict, rng: random.Random):
        super().__init__(seed, rng)
        self.core_flaws = self.core_flaws[: rng.randint(1, 2)]

    def plan(self) -> list[tuple[str, int, str]]:
        rng = self.rng
        n = rng.randint(8, 32)
        n_neg = 0 if rng.random() < 0.3 else max(1, round(n * rng.uniform(0.04, 0.18)))
        kinds = ["positive"] * (n - n_neg) + [("mixed_negative" if rng.random() < 0.7 else "pure_negative")
                                              for _ in range(n_neg)]
        rng.shuffle(kinds)
        stars = {"positive": ([5, 4], [0.65, 0.35]), "mixed_negative": ([3, 2], [0.6, 0.4]),
                 "pure_negative": ([1, 2], [0.7, 0.3])}
        lengths = (["very_short", "short", "medium", "long"], [0.12, 0.33, 0.35, 0.20])
        for _ in range(50):
            plan = [(k, rng.choices(*stars[k])[0], rng.choices(*lengths)[0]) for k in kinds]
            if sum(r for _, r, _ in plan) / len(plan) >= 4.0:
                return plan
        return plan


def product_example(seed: dict, mode: str, rng: random.Random):
    prod = {"mixed": MixedProduct, "pos": PositiveProduct}.get(mode, Product)(seed, rng)
    reviews = prod.reviews()
    for r in reviews:
        r.pop("title", None)
    flaw_specs = {f["np"]: f for f in prod.core_flaws + prod.other_flaws}
    str_specs = {s["np"]: s for s in prod.strengths}
    flaws, strengths = [], []
    for mentions, specs, out in ((prod.flaw_mentions, flaw_specs, flaws), (prod.strength_mentions, str_specs, strengths)):
        for np, c in mentions.most_common():
            if c >= 1 and np in specs:
                a = ProdAspect(specs[np], prod, rng)
                a.count = c
                out.append(a)
    noun = SINGULAR_FOR_SUMMARY.get(prod.noun, prod.noun)
    summarizer = Summarizer("product", [f"this {noun}", f"the {noun}"], noun, rng)
    meta = {"domain": "product", "product_group": prod.group, "seed_asin": prod.seed_asin}
    return reviews, summarizer, flaws, strengths, meta


def restaurant_example(mode: str, rng: random.Random):
    venue = Restaurant(mode, rng)
    reviews = venue.reviews()
    summarizer = Summarizer("restaurant", venue.subjects(), venue.venue, rng)
    meta = {"domain": "restaurant", "venue_type": venue.vtype}
    return reviews, summarizer, venue.ranked("neg"), venue.ranked("pos"), meta


# =========================================================================== records
def review_record(text: str, rating: int, kind: str, rng: random.Random) -> dict:
    r = rng.random()
    author = (f"{rng.choice(RB.NAMES)} {rng.choice('ABCDEFGHJKLMNPRSTW')}." if r < 0.7
              else f"{rng.choice(RB.NAMES).lower()}{rng.randint(1, 99)}" if r < 0.9 else rng.choice(RB.NAMES))
    return {"text": text, "rating": float(rating), "author": author,
            "helpful_votes": max(0, int(rng.paretovariate(1.3)) - 1),
            "publication_date": int(f"20{rng.randint(17, 25)}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}"),
            "sentiment": kind}


def lean_of(reviews: list[dict]) -> tuple[str, float]:
    share = sum(r["rating"] >= 4 for r in reviews) / len(reviews)
    return ("lean_pos" if share >= 0.58 else "lean_neg" if share <= 0.42 else "balanced"), share


def make_example(mode: str, domain: str, seed: dict | None, rng: random.Random) -> dict:
    for _ in range(30):
        if domain == "restaurant":
            reviews, summarizer, flaws, strengths, meta = restaurant_example(mode, rng)
        else:
            reviews, summarizer, flaws, strengths, meta = product_example(seed, mode, rng)
        lean, share = lean_of(reviews)
        mean = sum(r["rating"] for r in reviews) / len(reviews)
        if mode == "mixed" and not 2.4 <= mean <= 4.1:
            continue
        if mode == "pos" and (mean < 4.0 or share < 0.78):
            continue
        summ = summarizer.build(mode, lean if mode == "mixed" else None, flaws, strengths)
        if summ is None:
            continue
        meta.update({"overall_sentiment": {"neg": "negative", "mixed": "mixed", "pos": "positive"}[mode],
                     "positive_share": round(share, 2), "mean_rating": round(mean, 2),
                     "verdict_lean": {"neg": "harsh", "mixed": lean, "pos": "positive"}[mode]})
        return {
            "website_summaries": [{
                "verdict": combine(summ["verdict"], summ["pros"], summ["cons"]),
                "pros": summ["pros"], "cons": summ["cons"], "original_verdict": summ["verdict"],
            }],
            "customer_reviews": reviews,
            "synthetic_meta": meta,
        }
    raise RuntimeError(f"could not build a valid {mode} {domain} example")


def validate(ex: dict, mode: str) -> None:
    s = ex["website_summaries"][0]
    revs = ex["customer_reviews"]
    assert 6 <= len(revs) <= 40, len(revs)
    if mode == "neg":
        assert len(s["pros"]) <= 1 and len(s["cons"]) >= 2, (s["pros"], s["cons"])
        assert sum(r["rating"] for r in revs) / len(revs) <= 2.9
    elif mode == "pos":
        assert len(s["pros"]) >= 2 and len(s["cons"]) <= 1, (s["pros"], s["cons"])
        assert sum(r["rating"] for r in revs) / len(revs) >= 4.0
    else:
        assert len(s["pros"]) == len(s["cons"]) >= 2, (s["pros"], s["cons"])
    assert "{" not in s["verdict"] and "[" not in s["verdict"], s["verdict"]
    assert all("{" not in r["text"] for r in revs)


def write(path: Path, obj: dict) -> None:
    # ASCII-escaped like amasum_modified, so prepare_dataset.py's plain open() reads it on Windows
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="negmixed")
    ap.add_argument("--preview", type=int, default=0, help="print N examples of each kind and exit")
    args = ap.parse_args()
    out_dir, counts_by_split = DATASETS[args.dataset]
    modes = list(counts_by_split["train"])
    rng = random.Random(args.seed if args.dataset == "negmixed" else args.seed + 1000)

    if args.preview:
        seeds = load_seeds("train", args.preview, rng)
        for mode in modes:
            for i in range(args.preview):
                domain = "product" if i == args.preview - 1 else "restaurant"
                ex = make_example(mode, domain, seeds[i], rng)
                s, m = ex["website_summaries"][0], ex["synthetic_meta"]
                print(f"\n===== {mode} / {m.get('venue_type', m.get('product_group'))} / {m['verdict_lean']} "
                      f"/ {len(ex['customer_reviews'])} reviews, positive share {m['positive_share']}")
                for r in ex["customer_reviews"][:5]:
                    print(f"  [{int(r['rating'])}*] {r['text']}")
                print("  SUMMARY:", s["verdict"])
        return

    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists; delete it first to rebuild.")
    stats = Counter()
    for split, counts in counts_by_split.items():
        out = out_dir / split
        out.mkdir(parents=True)
        for mode, n in counts.items():
            n_rest = round(n * RESTAURANT_SHARE)
            domains = ["restaurant"] * n_rest + ["product"] * (n - n_rest)
            rng.shuffle(domains)
            seeds = iter(load_seeds(split, n - n_rest, rng))
            for i, domain in enumerate(domains):
                ex = make_example(mode, domain, next(seeds) if domain == "product" else None, rng)
                validate(ex, mode)
                stats[(split, mode, domain, ex["synthetic_meta"]["verdict_lean"])] += 1
                write(out / f"{mode}_{split}_{i:04d}_{domain}.json", ex)
            print(f"{split}: wrote {n} {mode} examples", flush=True)

    if AMASUM_TRAIN and args.dataset == "negmixed":
        amasum = sorted(AMASUM_MOD_TRAIN.glob("*.json"))
        for p in rng.sample(amasum, AMASUM_TRAIN):
            shutil.copyfile(p, out_dir / "train" / f"amasum_{p.name}")
        print(f"train: copied {AMASUM_TRAIN} amasum_modified examples")
    for k, v in sorted(stats.items()):
        print("  ", k, v)


if __name__ == "__main__":
    main()
