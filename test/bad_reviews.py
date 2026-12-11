from datasets import Dataset
from pathlib import Path
import os

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import DataCollatorForSeq2Seq
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from tqdm.auto import tqdm

from accelerate import Accelerator

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", PROJECT_DIR / "models" / "trained1"))

# fp16 needs a GPU; fall back to full precision on CPU
accelerator = Accelerator(mixed_precision="fp16" if torch.cuda.is_available() else "no")

# create the tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
# create the model
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

bad_reviews = [
    "This book is awful. Wouldn't recommend.",
    "I forced myself to finish it and regretted every page. The plot goes nowhere.",
    "Flat, lifeless characters I couldn't care less about. A total waste of time.",
    "The writing is clunky and repetitive. It felt like the author needed a much better editor.",
    "Painfully slow pacing. Nothing happens for the first two hundred pages, and then the ending is rushed.",
    "The twist was obvious from chapter one, and the dialogue is cringeworthy throughout.",
    "Boring, predictable, and far too long. I gave up halfway through.",
    "Don't believe the hype. This is one of the most disappointing books I've read in years.",
    "Riddled with plot holes and contradictions. The main character's decisions make no sense.",
    "The prose is pretentious and the story is shallow. I wanted my money back.",
    "Poorly researched, full of factual errors, and the tone is condescending.",
    "The ending ruined whatever little I liked about it. Completely unsatisfying.",
    "I picked this up because of all the glowing reviews, and I honestly can't understand what people see in it. "
    "The first few chapters set up an interesting mystery, but instead of building on it the author wanders off into "
    "endless side plots that never connect back to anything. By the time the main story finally resumed, I had stopped "
    "caring about any of the characters. The final reveal is lazy and relies on information the reader was never given.",
    "The characters are the biggest problem here. The protagonist is supposed to be brilliant, yet she makes one "
    "baffling decision after another just so the plot can move forward. The supporting cast are cardboard cutouts who "
    "exist only to deliver exposition or get in the way. The romance subplot is forced and has zero chemistry. I kept "
    "waiting for someone, anyone, to feel like a real person, and it never happened.",
    "I really wanted to like this book, but the writing made it impossible. Every other sentence is stuffed with "
    "unnecessary adjectives, and the author repeats the same descriptions over and over as if the reader will forget "
    "them. Whole paragraphs could be cut without losing anything. On top of that, the dialogue is stiff and unnatural; "
    "nobody talks like this. It read like a first draft that was published without any editing.",
    "This was a chore to get through. The pacing is all over the place: long stretches where nothing happens, followed "
    "by major events that are rushed through in a page or two. Important character deaths happen off-screen and are "
    "barely mentioned afterward. The last fifty pages try to tie everything up at once and end up feeling chaotic and "
    "unearned. I finished it only because I'd already spent so much time on it.",
    "As a nonfiction book, this fails on almost every level. The author makes sweeping claims without citing any "
    "sources, and several of the 'facts' I checked were simply wrong. The arguments are repetitive and padded with "
    "personal anecdotes that have nothing to do with the topic. The tone is smug and talks down to the reader. There's "
    "maybe a magazine article's worth of useful content buried in three hundred pages.",
    "The physical copy I received was poorly printed, with smudged ink and pages bound out of order, but even setting "
    "that aside the book itself is a letdown. The world-building is shallow and inconsistent, the magic system changes "
    "whenever the plot needs it to, and the villain's motivation is never explained. I won't be reading the sequel.",
    "Dull from start to finish. Nothing about it stuck with me.",
    "The audiobook narrator was fine, but the story was so generic that I kept forgetting which character was which. "
    "Every trope you can think of is here, done worse than in the books it's clearly copying.",
    "I'm giving this one star only because zero isn't an option. Offensive stereotypes, a meandering plot, and an "
    "ending that just stops mid-scene as if the author ran out of ideas. Save your money.",
]

# one example whose documents are all the bad reviews
ds = Dataset.from_dict({"documents": [bad_reviews]})

def tokenize_function(batch):
    sources = [" <doc-sep> ".join(doc) for doc in batch["documents"]]
    # 4096 is the max token length for PRIMERA
    model_inputs = tokenizer(sources, max_length=4096, truncation=True)

    # PRIMERA expects global attention on the first token and each <doc-sep
    doc_sep_id = tokenizer.convert_tokens_to_ids("<doc-sep>")
    model_inputs["global_attention_mask"] = [
        [1 if i == 0 or token_id == doc_sep_id else 0 for i, token_id in enumerate(ids)]
        for ids in model_inputs["input_ids"]
    ]

    return model_inputs

with accelerator.main_process_first():
    tokenized = ds.map(tokenize_function, batched=True, remove_columns=ds.column_names)
tokenized.set_format("torch")

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
def collate_function(features):
    global_masks = [f.pop("global_attention_mask") for f in features]
    batch = data_collator(features)
    batch["global_attention_mask"] = pad_sequence(global_masks, batch_first=True, padding_value=0)
    return batch

test_dataloader = DataLoader(tokenized, shuffle=False, collate_fn=collate_function)
model, test_dataloader = accelerator.prepare(model, test_dataloader)

def test_model(dataloader, max_new_tokens=256, num_beams=4):
    model.eval()
    base = accelerator.unwrap_model(model)  # generate() lives on the unwrapped model
    batches = []
    generates = []

    for batch in tqdm(dataloader, desc="testing", disable=not accelerator.is_local_main_process):
        with accelerator.autocast():
            generated = base.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                global_attention_mask=batch["global_attention_mask"],
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )

        generated = accelerator.pad_across_processes(generated, dim=1, pad_index=tokenizer.pad_token_id)
        curr_batch = accelerator.pad_across_processes(batch["input_ids"], dim=1, pad_index=tokenizer.pad_token_id)
        generated, curr_batch = accelerator.gather_for_metrics((generated, curr_batch))

        if accelerator.is_main_process:
            generates.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
            batches.extend(tokenizer.batch_decode(curr_batch, skip_special_tokens=True, clean_up_tokenization_spaces=True))

    if accelerator.is_main_process:
        for inp, out in zip(batches, generates):
            # <doc-sep> is an added token, not a special token, so skip_special_tokens keeps it
            separate_docs = [d.strip() for d in inp.split("<doc-sep>") if d.strip()]

            print("INPUTS:")
            for i, doc in enumerate(separate_docs, start=1):
                print(f"input {i}: {doc}")
            print(f"\noutput: {out}\n")

test_model(test_dataloader)

accelerator.wait_for_everyone()
accelerator.end_training()