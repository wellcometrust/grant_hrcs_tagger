import math
import re

import click
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer
import wandb

import utils


class MLMCollator:
    """Pads a batch and applies BERT-style masking.

    Of the selected tokens: 80% become [MASK], 10% a random token, 10% unchanged.
    Set `generator` to a seeded torch.Generator for repeatable masks.
    """

    def __init__(self, tokenizer, mlm_probability):
        self.pad_id = tokenizer.pad_token_id
        self.mask_id = tokenizer.mask_token_id
        self.special_ids = torch.tensor(tokenizer.all_special_ids)
        self.vocab_size = len(tokenizer)
        self.p = mlm_probability
        self.generator = None

    def __call__(self, batch):
        g = self.generator
        input_ids = torch.nn.utils.rnn.pad_sequence(
            batch, batch_first=True, padding_value=self.pad_id
        )
        lengths = torch.tensor([len(x) for x in batch])
        attention_mask = (torch.arange(input_ids.size(1)) < lengths[:, None]).long()

        prob = torch.full(input_ids.shape, self.p)
        prob[torch.isin(input_ids, self.special_ids) | (attention_mask == 0)] = 0.0
        masked = torch.bernoulli(prob, generator=g).bool()

        labels = input_ids.clone()
        labels[~masked] = -100

        to_mask = torch.bernoulli(torch.full(input_ids.shape, 0.8), generator=g).bool() & masked
        input_ids[to_mask] = self.mask_id

        to_random = (
            torch.bernoulli(torch.full(input_ids.shape, 0.5), generator=g).bool()
            & masked
            & ~to_mask
        )
        random_ids = torch.randint(self.vocab_size, input_ids.shape, generator=g)
        input_ids[to_random] = random_ids[to_random]

        return {"input_ids": input_ids, "attention_mask": attention_mask}, labels


def evaluate(model, loader, device, seed=0):
    """Mean MLM loss per masked token. Masks are reseeded so every epoch is
    scored on identical masks and results are comparable."""
    model.eval()
    loader.collate_fn.generator = torch.Generator().manual_seed(seed)
    total_loss, total_tokens = 0.0, 0

    with torch.inference_mode():
        for inputs, labels in tqdm(loader, desc="Eval"):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels).loss
            n = (labels != -100).sum().item()
            total_loss += loss.item() * n
            total_tokens += n

    return total_loss / total_tokens


def linear_warmup_decay(warmup_steps, total_steps):
    def schedule(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return schedule


@click.command()
@click.argument("train-path")
@click.argument("holdout-paths", nargs=-1)
@click.option("--extra-path", default=None, help="Extra unlabelled grants, e.g. data/raw/nihr_all.parquet")
@click.option("--output-dir", default="data/model/modernbert-base-dapt")
@click.option("--model-name", default="answerdotai/ModernBERT-base")
@click.option("--max-length", default=1024)
@click.option("--epochs", default=3)
@click.option("--lr", default=5e-5)
@click.option("--batch-size", default=8)
@click.option("--grad-accum", default=8)
@click.option("--mlm-probability", default=0.3)
@click.option("--lowercase/--cased", default=True, help="Match the fine-tuning preprocessing")
def run_dapt(train_path, holdout_paths, extra_path, output_dir, model_name, max_length,
             epochs, lr, batch_size, grad_accum, mlm_probability, lowercase):
    device = utils.init_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    texts = load_corpus(train_path, holdout_paths, extra_path, lowercase)

    # 2% of documents held back to track MLM loss / perplexity
    perm = torch.randperm(len(texts), generator=torch.Generator().manual_seed(42)).tolist()
    n_eval = max(len(texts) // 50, 200)
    eval_ds = ChunkedTextDataset([texts[i] for i in perm[:n_eval]], tokenizer, max_length)
    train_ds = ChunkedTextDataset([texts[i] for i in perm[n_eval:]], tokenizer, max_length)
    print(f"{len(train_ds)} train chunks, {len(eval_ds)} eval chunks")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=MLMCollator(tokenizer, mlm_probability),
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=batch_size, shuffle=False,
        collate_fn=MLMCollator(tokenizer, mlm_probability),
    )

    # sparse_prediction: compute vocab logits only at masked positions,
    # which cuts the MLM head's memory by roughly 1 / mlm_probability
    model = AutoModelForMaskedLM.from_pretrained(
        model_name, attn_implementation="sdpa", sparse_prediction=True
    )
    model.to(device)

    # No weight decay on norm weights or biases
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if "norm" in name or name.endswith("bias") else decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )

    total_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, linear_warmup_decay(int(0.06 * total_steps), total_steps)
    )

    wandb.init(project="grant_hrcs_tagger", job_type="dapt", config=click.get_current_context().params)

    best_loss = evaluate(model, eval_loader, device)
    print(f"Perplexity before: {math.exp(best_loss):.2f}")
    wandb.log({"epoch": 0, "eval_loss": best_loss, "perplexity": math.exp(best_loss)})
    best_state = None
    global_step = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step, (inputs, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}"), 1):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels).loss / grad_accum

            loss.backward()

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 50 == 0:
                    wandb.log({
                        "train_loss": loss.item() * grad_accum,
                        "lr": scheduler.get_last_lr()[0],
                        "step": global_step,
                    })

        eval_loss = evaluate(model, eval_loader, device)
        print(f"Epoch {epoch}: eval loss {eval_loss:.4f}, perplexity {math.exp(eval_loss):.2f}")
        wandb.log({"epoch": epoch + 1, "eval_loss": eval_loss, "perplexity": math.exp(eval_loss)})

        if eval_loss < best_loss:
            best_loss = eval_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        print("Warning: no epoch beat the base model's eval loss; saving final weights anyway.")
    else:
        model.load_state_dict(best_state)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    wandb.finish()


if __name__ == "__main__":
    run_dapt()
