from datasets import load_dataset, DatasetDict, Dataset
from pathlib import Path
import json
from pprint import pprint
import os

# load the data from a specific split into a HF Dataset
def load_split(n: int|None, *split_dir: Path) -> Dataset:
    rows = []

    for i, d in enumerate(split_dir):
        take = sorted(Path(d).glob("*.json"))
        take = take[:n] if i==1 else take
        for path in take:
            with open(path) as f:
                prod = json.load(f)

            reviews = [r["text"] for r in prod["customer_reviews"]]
            summ = prod["website_summaries"][0]
            rows.append({
                "documents": reviews,
                "ratings": [r.get("rating") for r in prod["customer_reviews"]],
                "verdict": summ["verdict"],
                "pros": " ".join(summ["pros"]),
                "cons": " ".join(summ["cons"]),
            })
    return Dataset.from_list(rows)

def save_dataset(DATA_SAVE_PATH: Path, ranges: dict[str, int|None], *RAW_DATA_PATH: Path) -> None:
    ds = DatasetDict({
        split: (load_split(ranges[split], RAW_DATA_PATH[0] / f"{split}") if len(RAW_DATA_PATH)==1 else
                load_split(ranges[split], RAW_DATA_PATH[0] / f"{split}", RAW_DATA_PATH[1] / f"{split}"))
        for split in ["train", "valid", "test"]
    })

    # check the data
    # print(ds)
    # pprint(ds["train"][:3])

    ds.save_to_disk(DATA_SAVE_PATH)

if __name__ == "__main__":
    PROJECT_DIR = Path(__file__).resolve().parent.parent
    RUN_TYPE = os.environ.get("RUN_TYPE", "amasum")
    RAW_DATA_NAME = os.environ.get("RAW_DATA_NAME", "amasum")
    if RUN_TYPE == "amasum":
        RAW_DATA_PATH = PROJECT_DIR / "datasets" / RAW_DATA_NAME
        DATA_DIR = PROJECT_DIR / "datasets" / f"{RAW_DATA_NAME}_hf"
        mix = False
    else:
        RAW_DATA_PATH = PROJECT_DIR / "datasets" / "negative_data"
        DATA_DIR = PROJECT_DIR / "datasets" / "neg_data_hf"
        mix = True

    if not DATA_DIR.exists():
        if mix:
            save_dataset(DATA_DIR, {"train":2000, "valid":150, "test":150},
                         RAW_DATA_PATH, PROJECT_DIR / "datasets" / "amasum")
        else:
            save_dataset(DATA_DIR, {"train":None, "valid":None, "test":None}, RAW_DATA_PATH)
