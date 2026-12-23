from datasets import load_dataset, DatasetDict, Dataset
from pathlib import Path
import json
from pprint import pprint
import os
from random import Random

# load the data from a specific split into a HF Dataset
def load_split(n: list[int|None], split_dir: tuple[Path]) -> Dataset:
    rows = []

    for i, d in enumerate(split_dir):
        take = sorted(Path(d).glob("*.json"))
        if n[i]:
            take = Random(42).sample(take, n[i])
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

def save_dataset(DATA_SAVE_PATH: Path, ranges: dict[str, list[int|None]], *RAW_DATA_PATH: tuple[Path]) -> None:
    ds = DatasetDict({
        split: load_split(ranges[split], map(lambda x: x / split, RAW_DATA_PATH))
        for split in ["train", "valid", "test"]
    })

    # check the data
    # print(ds)
    # pprint(ds["train"][:3])

    ds.save_to_disk(DATA_SAVE_PATH)

if __name__ == "__main__":
    PROJECT_DIR = Path(__file__).resolve().parent.parent
    RUN_TYPE = os.environ.get("RUN_TYPE", "amasum").lower()
    RAW_DATA_NAME = os.environ.get("RAW_DATA_NAME", "amasum")
    RAW_DATA_PATH = PROJECT_DIR / "datasets" / RAW_DATA_NAME
    DATA_DIR = PROJECT_DIR / "datasets" / f"{RAW_DATA_NAME}_hf"
    if not DATA_DIR.exists():
        if RUN_TYPE == "neg":
            save_dataset(DATA_DIR, 
                         {
                            "train":[None, 2250], 
                            "valid":[None, 100], 
                            "test":[None, 100]
                         },
                         RAW_DATA_PATH, PROJECT_DIR / "datasets" / "amasum_modified")
        elif RUN_TYPE == "final":
            save_dataset(DATA_DIR, 
                         {
                            "train":[None, 2250, None], 
                            "valid":[None, 100, None], 
                            "test":[None, 100, None]
                         },
                         RAW_DATA_PATH, 
                         PROJECT_DIR / "datasets" / "amasum_modified", 
                         PROJECT_DIR / "datasets" / "neg_data_modified")
        else:
            save_dataset(DATA_DIR, 
                         {"train":[None], "valid":[None], "test":[None]}, 
                         RAW_DATA_PATH)
