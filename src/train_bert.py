import os
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)

# =====================================
# CONFIGURATION
# =====================================

MODEL_NAME = "google-bert/bert-base-uncased"
DATA_DIR = "dataset/bert_processed"
EXT_PATH = "dataset/external_validation/Phishing_validation_emails_v4.csv"
SAVE_DIR = "models/bert_phishing_model"
RESULT_PATH = "results/bert_metrics.json"

MAX_LEN = 256
EPOCHS = 3
BATCH_SIZE = 8
GRAD_ACCUM = 4  # effective batch size = 32
LR = 2e-5
WEIGHT_DECAY = 0.01
SEED = 42
# NOTE: Label convention for BERT track is Safe=0, Phishing=1

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs("results", exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)


def evaluate(model, loader):
    model.eval()
    probs, preds, labels = [], [], []
    with torch.no_grad():
        for batch in loader:
            input_ids, attn_mask, y = [b.to(device, non_blocking=True) for b in batch]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            p_phish = torch.softmax(logits.float(), dim=-1)[:, 1]
            probs.append(p_phish.cpu().numpy())
            preds.append((p_phish >= 0.5).long().cpu().numpy())
            labels.append(y.cpu().numpy())
    probs = np.concatenate(probs)
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return {
        "accuracy_pct": round(float(accuracy_score(labels, preds) * 100), 2),
        "phishing_precision_pct": round(float(precision_score(labels, preds, pos_label=1, zero_division=0) * 100), 2),
        "phishing_recall_pct": round(float(recall_score(labels, preds, pos_label=1, zero_division=0) * 100), 2),
        "phishing_f1_pct": round(float(f1_score(labels, preds, pos_label=1, zero_division=0) * 100), 2),
        "roc_auc_pct": round(float(roc_auc_score(labels, probs) * 100), 2),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[1, 0]).tolist(),  # [[TP_ph, FN_ph], [FP_ph, TN_ph]]
    }, probs, labels


def main():
    t_start = time.time()
    print("Loading pre-tokenized BERT tensors...", flush=True)
    train_enc = torch.load(f"{DATA_DIR}/train_bert.pt", map_location="cpu", weights_only=False)
    test_enc = torch.load(f"{DATA_DIR}/test_bert.pt", map_location="cpu", weights_only=False)

    all_ids = train_enc["input_ids"]
    all_mask = train_enc["attention_mask"]
    all_y = train_enc["labels"]

    idx = np.arange(len(all_y))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=SEED, stratify=all_y.numpy())

    tr_ds = TensorDataset(all_ids[tr_idx], all_mask[tr_idx], all_y[tr_idx])
    va_ds = TensorDataset(all_ids[va_idx], all_mask[va_idx], all_y[va_idx])
    te_ds = TensorDataset(test_enc["input_ids"], test_enc["attention_mask"], test_enc["labels"])

    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=32, shuffle=False, pin_memory=True)

    print(f"Loading pretrained model: {MODEL_NAME} (local cache)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, local_files_only=True
    ).to(device)

    no_decay = ["bias", "LayerNorm.weight"]
    grouped_params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = AdamW(grouped_params, lr=LR)
    total_steps = (len(tr_loader) // GRAD_ACCUM + 1) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = -1.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(tr_loader, start=1):
            input_ids, attn_mask, y = [b.to(device, non_blocking=True) for b in batch]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=y).loss / GRAD_ACCUM
            scaler.scale(loss).backward()
            total_loss += loss.item() * GRAD_ACCUM
            if step % GRAD_ACCUM == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        avg_loss = total_loss / len(tr_loader)
        val_m, _, _ = evaluate(model, va_loader)
        print(
            f"Epoch {epoch}/{EPOCHS} | loss={avg_loss:.4f} | val_acc={val_m['accuracy_pct']:.2f}% "
            f"| val_ph_f1={val_m['phishing_f1_pct']:.2f}% | val_auc={val_m['roc_auc_pct']:.2f}% "
            f"| {time.time() - ep_t0:.1f}s",
            flush=True
        )
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val": val_m})
        if val_m["phishing_f1_pct"] > best_f1:
            best_f1 = val_m["phishing_f1_pct"]
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            print(f"  -> Saved new best checkpoint to {SAVE_DIR} (val_ph_f1={best_f1:.2f}%)", flush=True)

    # Reload best checkpoint for final evaluation
    best_model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR).to(device)
    test_m, test_probs, test_labels = evaluate(best_model, te_loader)

    # External Validation v4
    ext_df = pd.read_csv(EXT_PATH)
    ext_enc = tokenizer(
        ext_df["email_text"].astype(str).tolist(),
        padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt"
    )
    ext_y = torch.tensor(np.where(ext_df["email_type"] == "Phishing Email", 1, 0), dtype=torch.long)
    ext_loader = DataLoader(
        TensorDataset(ext_enc["input_ids"], ext_enc["attention_mask"], ext_y),
        batch_size=32, shuffle=False, pin_memory=True
    )
    ext_m, ext_probs, ext_labels = evaluate(best_model, ext_loader)

    elapsed = round(time.time() - t_start, 1)
    results = {
        "model": MODEL_NAME,
        "label_mapping": {"Safe Email": 0, "Phishing Email": 1},
        "save_dir": SAVE_DIR,
        "epochs": EPOCHS,
        "batch_size_effective": BATCH_SIZE * GRAD_ACCUM,
        "lr": LR,
        "elapsed_sec": elapsed,
        "history": history,
        "test_050": test_m,
        "ext_v4_050": ext_m,
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    np.save("results/bert_test_phish_prob.npy", test_probs)
    np.save("results/bert_ext_phish_prob.npy", ext_probs)

    print("\n========== BERT FINAL RESULTS ==========", flush=True)
    print(f"Test   (N=3503): Acc={test_m['accuracy_pct']:.2f}% | PhP={test_m['phishing_precision_pct']:.2f}% | PhR={test_m['phishing_recall_pct']:.2f}% | PhF1={test_m['phishing_f1_pct']:.2f}% | AUC={test_m['roc_auc_pct']:.2f}% | CM={test_m['confusion_matrix']}", flush=True)
    print(f"Ext v4 (N=2000): Acc={ext_m['accuracy_pct']:.2f}% | PhP={ext_m['phishing_precision_pct']:.2f}% | PhR={ext_m['phishing_recall_pct']:.2f}% | PhF1={ext_m['phishing_f1_pct']:.2f}% | AUC={ext_m['roc_auc_pct']:.2f}% | CM={ext_m['confusion_matrix']}", flush=True)
    print(f"Total elapsed: {elapsed:.1f}s | Saved: {SAVE_DIR}", flush=True)


if __name__ == "__main__":
    main()
