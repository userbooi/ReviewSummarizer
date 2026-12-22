import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import DataCollatorForSeq2Seq
from datasets import Dataset

from pathlib import Path

class Summarizer:

    def __init__(self, summarizer_path: Path):
        self.checkpoint = summarizer_path
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.checkpoint)

        self.data_collator = DataCollatorForSeq2Seq(self.tokenizer, model=self.model)

    def preprocessing(self, texts: list[str]) -> DataLoader:

        def tokenize_function(batch):
            sources = [" <doc-sep> ".join(doc) for doc in batch["documents"]]
            # 4096 is the max token length for PRIMERA
            model_inputs = self.tokenizer(sources, max_length=4096, truncation=True)

            # PRIMERA expects global attention on the first token and each <doc-sep
            doc_sep_id = self.tokenizer.convert_tokens_to_ids("<doc-sep>")
            model_inputs["global_attention_masl"] = [
                [1 if i == 0 or token_id == doc_sep_id else 0 for i, token_id in enumerate(ids)]
                for ids in model_inputs["input_ids"]
            ]

            return model_inputs

        # custom collate function to handle global attention masks
        def collate_function(features):
            global_masks = [f.pop("global_attention_mask") for f in features]
            batch = self.data_collator(features)
            batch["global_attention_mask"] = pad_sequence(global_masks, batch_first=True, padding_value=0)
            return batch

        ds = Dataset.from_dict({"documents": [texts]})
        tokenized = ds.map(tokenize_function, batched=True, remove_columns=ds.column_names)
        tokenized.set_format("torch")

        dataloader = DataLoader(tokenized, shuffle=False, collate_fn=collate_function)

        return dataloader

    def summarize(self, texts: list[str]) -> str:

        dataloader = self.preprocessing(texts)

        self.model.eval()
        

        return "placeholder summary"

