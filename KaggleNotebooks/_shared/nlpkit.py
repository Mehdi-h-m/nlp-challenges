"""
nlpkit.py - shared transformer fine-tuning harness for the 10-challenge marathon.

One place holds all the plumbing that notebook 04 wrote out by hand:
seeding, device setup, datasets with dynamic padding, fp16 training loop,
logit prediction, and metrics. Each `solve_<slug>.py` driver stays thin:
it only defines HOW to load that competition's data and HOW to format its
submission - the actual science (architecture, loss, schedule) lives here.

Usage from a driver script:
    import nlpkit as nk
    nk.set_seed(42); device = nk.get_device()
    ...
Run drivers with:  python -I scripts/solve_<slug>.py
"""

import gc
import random
import sys
import time
from pathlib import Path

# Windows logs are opened in cp1252 by default; kaggle CLI output contains
# unicode (progress bars, emoji) that would crash every print(). Force UTF-8.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
SUB_DIR = ROOT / 'submissions'


# ----------------------------------------------------------------------------
# basics
# ----------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(0)
        print(f'device: {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM)')
    else:
        print('device: cpu  <-- WARNING: training will be extremely slow')
    return device


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_root(marker='data'):
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / marker).is_dir():
            return p
    raise FileNotFoundError(f"No '{marker}/' found above {Path.cwd()}")


def np_str(x):
    """pandas 3 loads CSV strings as pyarrow-backed arrays; their .values is an
    ArrowExtensionArray that breaks sklearn indexing and some tokenizers.
    Force a plain numpy object array of python str."""
    if isinstance(x, np.ndarray):
        return np.asarray(x, dtype=object)
    return x.fillna('').astype(str).to_numpy(dtype=object, na_value='')


# ----------------------------------------------------------------------------
# data plumbing
# ----------------------------------------------------------------------------
class TextDataset(Dataset):
    """encodings: HF BatchEncoding of lists; labels: float2d (multilabel/reg),
    int1d (multiclass) or float1d (single-target regression)."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: self.encodings[k][i] for k in ('input_ids', 'attention_mask')}
        # integer labels -> torch.long (CrossEntropy); float labels -> torch.float (BCE/MSE)
        dtype = torch.long if np.issubdtype(type(self.labels[i]), np.integer) else torch.float
        item['labels'] = torch.tensor(self.labels[i], dtype=dtype)
        return item


def make_collate(tokenizer, with_labels=True):
    """Dynamic padding: pad each batch to the longest sequence in THAT batch."""

    def collate(batch):
        enc = tokenizer.pad(
            {'input_ids': [b['input_ids'] for b in batch],
             'attention_mask': [b['attention_mask'] for b in batch]},
            padding=True, return_tensors='pt')
        if with_labels:
            enc['labels'] = torch.stack([b['labels'] for b in batch])
        return enc

    return collate


def tokenize_texts(tokenizer, texts, max_len):
    return tokenizer(list(texts), truncation=True, max_length=max_len)


# ----------------------------------------------------------------------------
# training / inference
# ----------------------------------------------------------------------------
def train_loop(model, loader, epochs=1, lr=2e-5, weight_decay=0.01,
               warmup_steps=500, device=None, log_every=500, task='multilabel'):
    """Generic fp16 fine-tuning loop. Loss comes from the HF model itself
    (BCEWithLogits for multilabel float labels; CrossEntropy when the model's
    problem_type='single_label_classification' gets int labels; MSE for
    regression config). Returns nothing - model is updated in place."""
    from transformers import get_scheduler

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    total_steps = len(loader) * epochs
    scheduler = get_scheduler('linear', optimizer=optimizer,
                              num_warmup_steps=min(warmup_steps, total_steps // 10),
                              num_training_steps=total_steps)
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    model.train()
    step, run_loss = 0, 0.0
    t0 = time.time()

    for epoch in range(epochs):
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.autocast('cuda', dtype=torch.float16):
                    out = model(**batch)
                    loss = out.loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(**batch)
                loss = out.loss
                loss.backward()
                optimizer.step()
            scheduler.step()

            run_loss += loss.item()
            step += 1
            if log_every and step % log_every == 0:
                elapsed = time.time() - t0
                eta_min = (total_steps - step) / (step / elapsed) / 60
                print(f'  step {step:6d}/{total_steps} | loss {run_loss / log_every:.4f} | '
                      f'{step / elapsed:.2f} steps/s | ETA {eta_min:.0f} min', flush=True)
                run_loss = 0.0

    print(f'  training done in {(time.time() - t0) / 60:.1f} min', flush=True)


def predict_logits(model, dataset, tokenizer, device, batch_size=64, task='multilabel'):
    """Returns logits as float numpy (N, C). sigmoid/softmax applied by caller."""
    loader = DataLoader(dataset, batch_size=batch_size,
                        collate_fn=make_collate(tokenizer, with_labels=True))
    model.eval()
    out = []
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if device.type == 'cuda':
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(input_ids=batch['input_ids'],
                                   attention_mask=batch['attention_mask']).logits
            else:
                logits = model(input_ids=batch['input_ids'],
                               attention_mask=batch['attention_mask']).logits
            out.append(logits.float().cpu())
    print(f'  predicted {sum(len(b) for b in out):,} rows in {(time.time() - t0) / 60:.1f} min',
          flush=True)
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------
# metrics (no scipy dependency)
# ----------------------------------------------------------------------------
def auc_per_class(y_true, probs):
    from sklearn.metrics import roc_auc_score
    return [roc_auc_score(y_true[:, i], probs[:, i])
            for i in range(y_true.shape[1])]


def mean_auc(y_true, probs):
    aucs = auc_per_class(y_true, probs)
    for a in aucs:
        print(f'    AUC {a:.4f}', flush=True)
    m = float(np.mean(aucs))
    print(f'    MEAN AUC {m:.4f}', flush=True)
    return m


def rmse(y_true, preds):
    return float(np.sqrt(np.mean((y_true - preds) ** 2)))


def spearman_per_col(y_true, preds):
    """Spearman correlation via pandas ranking (rank then Pearson)."""
    yt, yp = pd.DataFrame(y_true), pd.DataFrame(preds)
    return [float(yt[c].rank().corr(yp[i].rank()))
            for i, c in enumerate(yt.columns)]


# ----------------------------------------------------------------------------
# submission helper
# ----------------------------------------------------------------------------
def save_submission(path, ids, columns, matrix, id_col='id'):
    sub = pd.DataFrame(matrix, columns=columns)
    sub.insert(0, id_col, ids)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    print(f'  wrote {path} ({path.stat().st_size / 1024 / 1024:.1f} MB)', flush=True)
    return path


def kaggle_submit(competition, filepath, message):
    import os
    import subprocess
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}
    r = subprocess.run(
        ['python', '-m', 'kaggle', 'competitions', 'submit',
         '-c', competition, '-f', str(filepath), '-m', message],
        capture_output=True, text=True, timeout=600,
        encoding='utf-8', errors='replace', env=env)
    tail = (r.stdout or r.stderr).strip().splitlines()
    print('  submit:', ' | '.join(tail[-2:]) if tail else '(no output)', flush=True)
    if r.returncode != 0:
        print('  SUBMIT FAILED:', (r.stderr or '')[-500:], flush=True)
    return r.returncode == 0


def kaggle_last_score(competition):
    import os
    import subprocess
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}
    r = subprocess.run(
        ['python', '-m', 'kaggle', 'competitions', 'submissions', '-c', competition],
        capture_output=True, text=True, timeout=180,
        encoding='utf-8', errors='replace', env=env)
    lines = [l for l in (r.stdout or '').splitlines() if l.strip()]
    return lines[2] if len(lines) > 2 else '(pending/no score yet)'
