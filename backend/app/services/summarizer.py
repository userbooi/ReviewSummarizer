import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from pathlib import Path

class Summarizer:

    def __init__(self, summarizer_path: Path | str, device: str = "cpu"):
        # a local model folder or a Hugging Face Hub repo id; from_pretrained accepts both
        self.checkpoint = summarizer_path
        # "cpu" for the API server; the ZeroGPU Space passes "cuda"
        self.device = device
    
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.doc_sep_id = self.tokenizer.convert_tokens_to_ids("<doc-sep>")
    
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.checkpoint).to(self.device)
        self.model.eval()

    def preprocessing(self, texts: list[str]) -> dict:
        source = " <doc-sep> ".join(texts)
        # 4096 is the max token length for PRIMERA
        model_inputs = self.tokenizer(source, max_length=4096, truncation=True, return_tensors="pt")
        ids = model_inputs["input_ids"]
        # PRIMERA expects global attention on the first token and each <doc-sep
        model_inputs["global_attention_mask"] = torch.zeros_like(ids)
        model_inputs["global_attention_mask"][0, 0] = 1
        model_inputs["global_attention_mask"][ids == self.doc_sep_id] = 1

        return model_inputs

    def summarize(self, texts: list[str]) -> str:

        model_inputs = self.preprocessing(texts).to(self.device)

        with torch.no_grad():
            summary_ids = self.model.generate(
                **model_inputs,
                num_beams=4,
                max_length=256,
                min_length=32,
                no_repeat_ngram_size=3,
            )

        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

