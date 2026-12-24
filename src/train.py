from datasets import load_from_disk
from pathlib import Path
import os

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import DataCollatorForSeq2Seq, get_scheduler
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from tqdm.auto import tqdm
from pprint import pprint

from accelerate import Accelerator
from accelerate.utils import set_seed

import evaluate
import nltk

# set the training seed
set_seed(42)

PROJECT_DIR = Path(__file__).resolve().parent.parent
# override with env vars on Kaggle, e.g. DATA_DIR=/kaggle/working/amasum_hf
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_DIR / "datasets" / "amasum_hf"))
NEG_FINE_TUNE = os.environ.get("NEG_FINE_TUNE", "false").lower() == "true"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", PROJECT_DIR / "models" / "trained1"))
FINAL_DIR = Path(os.environ.get("FINAL_DIR", PROJECT_DIR / "models" / "trained2"))

checkpoint = "allenai/PRIMERA-multinews" if not NEG_FINE_TUNE else MODEL_DIR

ds = load_from_disk(DATA_DIR)
# print(ds)
# print(ds["train"][0])

# fp16 needs a GPU; fall back to full precision on CPU
accelerator = Accelerator(mixed_precision="fp16" if torch.cuda.is_available() else "no")

# create the tokenizer
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
# create the model
model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)

def tokenize_function(batch):
    sources = [" <doc-sep> ".join(doc) for doc in batch["documents"]]
    # 4096 is the max token length for PRIMERA
    model_inputs = tokenizer(sources, max_length=4096, truncation=True)

    labels = tokenizer(text_target=batch["verdict"], max_length=256, truncation=True)
    model_inputs["labels"] = labels["input_ids"]

    # PRIMERA expects global attention on the first token and each <doc-sep
    doc_sep_id = tokenizer.convert_tokens_to_ids("<doc-sep>")
    model_inputs["global_attention_mask"] = [
        [1 if i == 0 or token_id == doc_sep_id else 0 for i, token_id in enumerate(ids)]
        for ids in model_inputs["input_ids"]
    ]

    return model_inputs

with accelerator.main_process_first():
    tokenized = ds.map(tokenize_function, batched=True, remove_columns=ds["train"].column_names)
tokenized.set_format("torch")

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
# to include padding for the global attention mask
def collate_function(features):
    global_masks = [f.pop("global_attention_mask") for f in features]
    batch = data_collator(features)
    batch["global_attention_mask"] = pad_sequence(global_masks, batch_first=True, padding_value=0)
    return batch

train_dataloader = DataLoader(tokenized["train"], shuffle=True, batch_size=2, collate_fn=collate_function)
# per-epoch validation generates summaries, which is slow: use a fixed subset (VAL_SUBSET=0 for the full set)
VAL_SUBSET = int(os.environ.get("VAL_SUBSET", 300))
val_ds = tokenized["valid"]
if not NEG_FINE_TUNE:
    if 0 < VAL_SUBSET < len(val_ds):
        val_ds = val_ds.select(range(VAL_SUBSET))
    val_splits = {"": val_ds}
else:
    # the mixed valid set is all negative files first, then the amasum ones (see prepare_dataset.py)
    val_splits = {
        "positive": val_ds.select(range(100)),
        "amasum": val_ds.select(range(100, 200)),
        "mixed": val_ds.select(range(200, 300)),
        "neg": val_ds.select(range(300, 400)),
    }

val_dataloaders = {
    name: DataLoader(split, shuffle=False, batch_size=2, collate_fn=collate_function)
    for name, split in val_splits.items()
}

# only allow training for the last six layers head
for param in model.parameters():
    param.requires_grad = False
for params in model.led.decoder.layers[-6:].parameters():
    params.requires_grad = True

trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = AdamW(trainable, lr=4e-5 if not NEG_FINE_TUNE else 2e-5)

# custom mode to stops dropout from frozen layers
def set_train_mode(model):
    model.train()
    # led isn't in an accelerator wrapped model
    base = accelerator.unwrap_model(model)
    base.led.encoder.eval()
    base.led.decoder.layers[:-6].eval()

model, optimizer, train_dataloader = accelerator.prepare(
    model, optimizer, train_dataloader
)

val_dataloaders = {name: accelerator.prepare(dl) for name, dl in val_dataloaders.items()}

# calculate training steps
num_epochs = 2
num_training_steps = num_epochs * len(train_dataloader)

lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=int(0.05 * num_training_steps),
    num_training_steps=num_training_steps
)

# checkpointing: only the trainable params + optimizer/scheduler state
# on Kaggle set CKPT_DIR=/kaggle/working/checkpoints so checkpoints persist in the notebook output
CKPT_DIR = Path(os.environ.get("CKPT_DIR", PROJECT_DIR / "checkpoints"))
KEEP_LAST = 2  # how many checkpoints to keep on disk

def save_checkpoint(step, epoch):
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return
    base = accelerator.unwrap_model(model)
    trainable_state = {
        name: p.detach().cpu() for name, p in base.named_parameters() if p.requires_grad
    }
    ckpt = {
        "model": trainable_state,
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "step": step,
        "epoch": epoch,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    accelerator.save(ckpt, CKPT_DIR / f"step_{step:07d}.pt")

    # delete older checkpoints (zero-padded names sort chronologically)
    for old in sorted(CKPT_DIR.glob("step_*.pt"))[:-KEEP_LAST]:
        old.unlink()

def load_checkpoint(path):
    """Load trainable weights + optimizer/scheduler state on top of the base model. Returns the step."""
    ckpt = torch.load(path, map_location="cpu")
    base = accelerator.unwrap_model(model)
    # strict=False: the frozen weights aren't in the file, they come from the base checkpoint
    _, unexpected = base.load_state_dict(ckpt["model"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected}")
    optimizer.load_state_dict(ckpt["optimizer"])
    lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
    return ckpt["step"]

def latest_checkpoint():
    ckpts = sorted(CKPT_DIR.glob("step_*.pt"))
    return ckpts[-1] if ckpts else None

# evaluation: validation loss + ROUGE on generated summaries
nltk.download("punkt_tab", quiet=True)
rouge = evaluate.load("rouge")

def postprocess(texts):
    # rougeLsum expects one sentence per line
    return ["\n".join(nltk.sent_tokenize(t.strip())) for t in texts]

def evaluate_model(dataloaders, max_new_tokens=256, num_beams=4):
    """Evaluate each named dataloader separately; metric keys are prefixed with the name (e.g. neg_rouge1)."""
    results = {}
    for name, dataloader in dataloaders.items():
        metrics = evaluate_split(dataloader, name, max_new_tokens, num_beams)
        prefix = f"{name}_" if name else ""
        results.update({f"{prefix}{k}": v for k, v in metrics.items()})
    return results

def evaluate_split(dataloader, name, max_new_tokens, num_beams):
    model.eval()
    base = accelerator.unwrap_model(model)  # generate() lives on the unwrapped model
    losses = []

    desc = f"validating {name}".strip()
    for batch in tqdm(dataloader, desc=desc, disable=not accelerator.is_local_main_process):
        with torch.no_grad():
            # validation loss (teacher-forced)
            loss = model(**batch).loss
            losses.append(accelerator.gather_for_metrics(loss.repeat(batch["input_ids"].size(0))))

            # real summaries; PRIMERA needs the global attention mask here too
            # the unwrapped model isn't autocast-wrapped, so enable fp16 explicitly
            with accelerator.autocast():
                generated = base.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    global_attention_mask=batch["global_attention_mask"],
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                )

        # pad to the same length on every process before gathering
        generated = accelerator.pad_across_processes(generated, dim=1, pad_index=tokenizer.pad_token_id)
        labels = accelerator.pad_across_processes(batch["labels"], dim=1, pad_index=-100)
        generated, labels = accelerator.gather_for_metrics((generated, labels))

        # the collator puts -100 in the labels, which the tokenizer can't decode
        labels = torch.where(labels != -100, labels, tokenizer.pad_token_id)

        preds = postprocess(tokenizer.batch_decode(generated, skip_special_tokens=True))
        refs = postprocess(tokenizer.batch_decode(labels, skip_special_tokens=True))
        rouge.add_batch(predictions=preds, references=refs)

    results = {k: round(v * 100, 2) for k, v in rouge.compute(use_stemmer=True).items()}
    results["val_loss"] = round(torch.cat(losses).mean().item(), 4)
    return results

save_every = 500  # steps

# TODO: change this line if resuming training
resume_from = None

# the current step - 0 if not loaded
global_step = 0
if resume_from is not None:
    global_step = load_checkpoint(resume_from)
    accelerator.print(f"Resumed from {resume_from} at step {global_step}")

# get the cool progress bar yay
progress_bar = tqdm(range(num_training_steps), initial=global_step)

# the dimensions of output.logits is (batch-size, target_seq_length, vocab_size)
# batch = next(iter(train_dataloader))
# output = model(**batch)
# predictions = torch.argmax(output.logits, dim=1)
# pprint(output.logits)
# print(output.logits.shape)

# training loop
steps_per_epoch = len(train_dataloader)
for epoch in range(global_step // steps_per_epoch, num_epochs):
    set_train_mode(model)

    # when resuming mid-epoch, skip the batches already trained on
    skip = global_step - epoch * steps_per_epoch
    epoch_dataloader = accelerator.skip_first_batches(train_dataloader, skip) if skip > 0 else train_dataloader

    for batch in epoch_dataloader:
        loss = model(**batch).loss
        accelerator.backward(loss)

        optimizer.step()
        lr_scheduler.step()

        optimizer.zero_grad()

        progress_bar.update(1)
        global_step += 1

        if global_step % save_every == 0:
            save_checkpoint(global_step, epoch)

    # always checkpoint at the end of an epoch
    save_checkpoint(global_step, epoch)

    # validate after each epoch
    metrics = evaluate_model(val_dataloaders)
    accelerator.print(f"epoch {epoch}: {metrics}")

    # save each epoch training
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        epoch_dir = FINAL_DIR / f"epoch_{epoch}"
        accelerator.unwrap_model(model).save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)

accelerator.wait_for_everyone()
accelerator.end_training()

"""
trained on amasum_modified_hf:
epoch 0: {'rouge1': np.float64(30.82), 'rouge2': np.float64(8.85), 'rougeL': np.float64(18.5), 'rougeLsum': np.float64(26.3), 'val_loss': 2.6441}
epoch 1: {'rouge1': np.float64(32.43), 'rouge2': np.float64(9.33), 'rougeL': np.float64(18.91), 'rougeLsum': np.float64(27.33), 'val_loss': 2.5839}

fine-tuned on mixed - new:
epoch 0: 
{
'positive_rouge1': np.float64(40.71), 'positive_rouge2': np.float64(17.75), 'positive_rougeL': np.float64(28.55), 'positive_rougeLsum': np.float64(36.12), 'positive_val_loss': 1.0461, 
'amasum_rouge1': np.float64(31.51), 'amasum_rouge2': np.float64(8.54), 'amasum_rougeL': np.float64(18.84), 'amasum_rougeLsum': np.float64(26.93), 'amasum_val_loss': 2.7219, 
'mixed_rouge1': np.float64(40.6), 'mixed_rouge2': np.float64(17.76), 'mixed_rougeL': np.float64(29.19), 'mixed_rougeLsum': np.float64(36.55), 'mixed_val_loss': 0.9595, 
'neg_rouge1': np.float64(35.88), 'neg_rouge2': np.float64(15.26), 'neg_rougeL': np.float64(25.05), 'neg_rougeLsum': np.float64(31.63), 'neg_val_loss': 1.0431
}

epoch 1: 
{
'positive_rouge1': np.float64(43.56), 'positive_rouge2': np.float64(19.86), 'positive_rougeL': np.float64(30.34), 'positive_rougeLsum': np.float64(38.07), 'positive_val_loss': 0.9282, 
'amasum_rouge1': np.float64(32.17), 'amasum_rouge2': np.float64(8.95), 'amasum_rougeL': np.float64(19.2), 'amasum_rougeLsum': np.float64(27.49), 'amasum_val_loss': 2.7444, 
'mixed_rouge1': np.float64(41.25), 'mixed_rouge2': np.float64(18.89), 'mixed_rougeL': np.float64(29.79), 'mixed_rougeLsum': np.float64(36.79), 'mixed_val_loss': 0.8494, 
'neg_rouge1': np.float64(36.76), 'neg_rouge2': np.float64(15.35), 'neg_rougeL': np.float64(25.55), 'neg_rougeLsum': np.float64(31.67), 'neg_val_loss': 0.9333
}

fine-tuned on mixed - old:
{
'mixed_rouge1': np.float64(40.17), 'mixed_rouge2': np.float64(16.38), 'mixed_rougeL': np.float64(27.72), 'mixed_rougeLsum': np.float64(36.01), 'mixed_val_loss': 0.9598, 
'neg_rouge1': np.float64(35.36), 'neg_rouge2': np.float64(14.1), 'neg_rougeL': np.float64(24.25), 'neg_rougeLsum': np.float64(31.01), 'neg_val_loss': 1.0457, 
'amasum_rouge1': np.float64(34.09), 'amasum_rouge2': np.float64(9.3), 'amasum_rougeL': np.float64(19.86), 'amasum_rougeLsum': np.float64(28.73), 'amasum_val_loss': 2.714
}
epoch 1: {
'mixed_rouge1': np.float64(41.72), 'mixed_rouge2': np.float64(18.38), 'mixed_rougeL': np.float64(30.0), 'mixed_rougeLsum': np.float64(37.2), 'mixed_val_loss': 0.8664, 
'neg_rouge1': np.float64(36.2), 'neg_rouge2': np.float64(15.18), 'neg_rougeL': np.float64(25.03), 'neg_rougeLsum': np.float64(31.87), 'neg_val_loss': 0.9402, 
'amasum_rouge1': np.float64(34.02), 'amasum_rouge2': np.float64(9.28), 'amasum_rougeL': np.float64(20.12), 'amasum_rougeLsum': np.float64(28.63), 'amasum_val_loss': 2.7395
}

fine-tuned on mixed - old:
epoch 1:
{
'neg_rouge1': np.float64(38.41), 'neg_rouge2': np.float64(20.58), 'neg_rougeL': np.float64(29.66), 'neg_rougeLsum': np.float64(29.57), 'neg_val_loss': 0.9747,
'amasum_rouge1': np.float64(21.6), 'amasum_rouge2': np.float64(4.07), 'amasum_rougeL': np.float64(15.79), 'amasum_rougeLsum': np.float64(16.39), 'amasum_val_loss': 3.0493
}

epoch 2:
{
'neg_rouge1': np.float64(40.72), 'neg_rouge2': np.float64(23.1), 'neg_rougeL': np.float64(31.6), 'neg_rougeLsum': np.float64(31.52), 'neg_val_loss': 0.7716,
'amasum_rouge1': np.float64(21.31), 'amasum_rouge2': np.float64(4.08), 'amasum_rougeL': np.float64(15.93), 'amasum_rougeLsum': np.float64(16.45), 'amasum_val_loss': 3.1148
}

epoch 3:
{
'neg_rouge1': np.float64(41.45), 'neg_rouge2': np.float64(23.62), 'neg_rougeL': np.float64(31.91), 'neg_rougeLsum': np.float64(31.88), 'neg_val_loss': 0.7578,
'amasum_rouge1': np.float64(21.91), 'amasum_rouge2': np.float64(4.04), 'amasum_rougeL': np.float64(15.81), 'amasum_rougeLsum': np.float64(16.37), 'amasum_val_loss': 3.2055
}
"""
