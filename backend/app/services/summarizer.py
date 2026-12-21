import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from pathlib import Path

class Summarizer:

    def __init__(self, summarizer_path: Path):
        self.checkpoint = summarizer_path
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.checkpoint)

    def summarize(self, texts: list[str]) -> str:
        return "placeholder summary"

