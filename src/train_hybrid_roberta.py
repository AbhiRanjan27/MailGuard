import os
import re
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)

# =====================================
# CONFIGURATION
# =====================================

MODEL_NAME = "FacebookAI/roberta-base"
DATA_DIR = "dataset/hybrid_processed"
EXT_PATH = "dataset/external_validation/Phishing_validation_emails_v4.csv"
SAVE_PATH = "models/hybrid_roberta_model.pt"
RESULT_PATH = "results/hybrid_roberta_metrics.json"

MAX_LEN = 256
NUM_FEATURES = 18
FEATURE_CLIP = 10.0  # clip extreme z-score outliers (e.g., http_count=1543.75)
EPOCHS = 3
BATCH_SIZE = 8
GRAD_ACCUM = 4
LR = 2e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 0.01
SEED = 42
# NOTE: Label convention for Hybrid RoBERTa track is Safe=0, Phishing=1

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)


class HybridRoBERTa(nn.Module):
    def __init__(self, model_name, num_features=18):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        hidden = self.encoder.config.hidden_size
        self.feat_net = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden + 32, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2),
        )

    def forward(self, input_ids, attention_mask, features):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = out.last_hidden_state[:, 0, :]
        feat_emb = self.feat_net(features)
        combined = torch.cat([cls_emb, feat_emb], dim=-1)
        return self.classifier(combined)


# Feature extraction matching dataset/hybrid_processed/feature_names.json
SUSPICIOUS_KW = ["login", "verify", "update", "secure", "account", "password", "confirm", "banking", "signin", "authentication"]
URGENCY_KW = ["urgent", "immediately", "asap", "suspend", "expire", "deadline", "action required", "act now", "limited time"]
MONEY_KW = ["money", "dollar", "bank", "cash", "credit", "payment", "invoice", "refund", "wire", "reward", "prize", "free", "$", "usd"]


def extract_hybrid_features(texts, mean, scale):
    rows = []
    for raw in texts:
        s = str(raw)
        low = s.lower()
        words = s.split()
        email_len = len(s)
        word_count = len(words)
        avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0
        urls = re.findall(r'https?://[^\s<>"\']+|www\.[^\s<>"\']+', s, flags=re.IGNORECASE)
        url_count = len(urls)
        email_addr_count = len(re.findall(r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b', s))
        https_count = sum(1 for u in urls if u.lower().startswith("https://"))
        http_count = sum(1 for u in urls if u.lower().startswith("http://"))
        ip_url_count = len(re.findall(r'https?://\d{1,3}(?:\.\d{1,3}){3}', s, flags=re.IGNORECASE))
        susp = sum(low.count(k) for k in SUSPICIOUS_KW)
        urg = sum(low.count(k) for k in URGENCY_KW)
        mon = sum(low.count(k) for k in MONEY_KW)
        excl = s.count("!")
        ques = s.count("?")
        upper = sum(1 for c in s if c.isupper())
        digits = sum(1 for c in s if c.isdigit())
        special = sum(1 for c in s if not c.isalnum() and not c.isspace())
        upper_ratio = upper / email_len if email_len else 0.0
        digit_ratio = digits / email_len if email_len else 0.0
        rows.append([
            email_len, word_count, avg_word_len, url_count, email_addr_count,
            https_count, http_count, ip_url_count, susp, urg, mon,
            excl, ques, upper, digits, special, upper_ratio, digit_ratio
        ])
    arr = np.asarray(rows, dtype=np.float32)
    arr = (arr - mean) / scale
    arr = np.clip(arr, -FEATURE_CLIP, FEATURE_CLIP)
    return torch.tensor(arr, dtype=torch.float32)


def evaluate(model, loader, criterion):
    model.eval()
    probs, preds, labels = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids, attn_mask, feats, y = [b.to(device, non_blocking=True) for b in batch]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(input_ids, attn_mask, feats)
                loss = criterion(logits, y)
            total_loss += loss.item()
            p_phish = torch.softmax(logits.float(), dim=-1)[:, 1]
            probs.append(p_phish.cpu().numpy())
            preds.append((p_phish >= 0.5).long().cpu().numpy())
            labels.append(y.cpu().numpy())
    probs = np.concatenate(probs)
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return {
        "loss": round(float(total_loss / len(loader)), 4),
        "accuracy_pct": round(float(accuracy_score(labels, preds) * 100), 2),
        "phishing_precision_pct": round(float(precision_score(labels, preds, pos_label=1, zero_division=0) * 100), 2),
        "phishing_recall_pct": round(float(recall_score(labels, preds, pos_label=1, zero_division=0) * 100), 2),
        "phishing_f1_pct": round(float(f1_score(labels, preds, pos_label=1, zero_division=0) * 100), 2),
        "roc_auc_pct": round(float(roc_auc_score(labels, probs) * 100), 2),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[1, 0]).tolist(),
    }, probs


def main():
    t_start = time.time()
    print("Loading pre-tokenized Hybrid RoBERTa tensors...", flush=True)
    tr_data = torch.load(f"{DATA_DIR}/train_hybrid.pt", map_location="cpu", weights_only=False)
    te_data = torch.load(f"{DATA_DIR}/test_hybrid.pt", map_location="cpu", weights_only=False)

    tr_feats = torch.clamp(tr_data["features"].float(), -FEATURE_CLIP, FEATURE_CLIP)
    te_feats = torch.clamp(te_data["features"].float(), -FEATURE_CLIP, FEATURE_CLIP)
    all_y = tr_data["labels"]

    idx = np.arange(len(all_y))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=SEED, stratify=all_y.numpy())

    tr_ds = TensorDataset(tr_data["input_ids"][tr_idx], tr_data["attention_mask"][tr_idx], tr_feats[tr_idx], all_y[tr_idx])
    va_ds = TensorDataset(tr_data["input_ids"][va_idx], tr_data["attention_mask"][va_idx], tr_feats[va_idx], all_y[va_idx])
    te_ds = TensorDataset(te_data["input_ids"], te_data["attention_mask"], te_feats, te_data["labels"])

    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=32, shuffle=False, pin_memory=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    model = HybridRoBERTa(MODEL_NAME, NUM_FEATURES).to(device)
    criterion = nn.CrossEntropyLoss()

    no_decay = ["bias", "LayerNorm.weight"]
    grouped_params = [
        {"params": [p for n, p in model.encoder.named_parameters() if not any(nd in n for nd in no_decay)], "lr": LR, "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.encoder.named_parameters() if any(nd in n for nd in no_decay)], "lr": LR, "weight_decay": 0.0},
        {"params": list(model.feat_net.parameters()) + list(model.classifier.parameters()), "lr": HEAD_LR, "weight_decay": WEIGHT_DECAY},
    ]
    optimizer = AdamW(grouped_params)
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
            input_ids, attn_mask, feats, y = [b.to(device, non_blocking=True) for b in batch]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(input_ids, attn_mask, feats)
                loss = criterion(logits, y) / GRAD_ACCUM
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
        val_m, _ = evaluate(model, va_loader, criterion)
        print(
            f"Epoch {epoch}/{EPOCHS} | loss={avg_loss:.4f} | val_acc={val_m['accuracy_pct']:.2f}% "
            f"| val_ph_f1={val_m['phishing_f1_pct']:.2f}% | val_auc={val_m['roc_auc_pct']:.2f}% "
            f"| {time.time() - ep_t0:.1f}s",
            flush=True
        )
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val": val_m})
        if val_m["phishing_f1_pct"] > best_f1:
            best_f1 = val_m["phishing_f1_pct"]
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Saved new best checkpoint to {SAVE_PATH} (val_ph_f1={best_f1:.2f}%)", flush=True)

    model.load_state_dict(torch.load(SAVE_PATH, map_location=device, weights_only=True))
    test_m, test_probs = evaluate(model, te_loader, criterion)

    # External validation v4
    with open(f"{DATA_DIR}/scaler_config.json", "r", encoding="utf-8") as f:
        sc = json.load(f)
    mean = np.asarray(sc["mean"], dtype=np.float32)
    scale = np.asarray(sc["scale"], dtype=np.float32)

    ext_df = pd.read_csv(EXT_PATH)
    ext_enc = tokenizer(
        ext_df["email_text"].astype(str).tolist(),
        padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt"
    )
    ext_feats = extract_hybrid_features(ext_df["email_text"].tolist(), mean, scale)
    ext_y = torch.tensor(np.where(ext_df["email_type"] == "Phishing Email", 1, 0), dtype=torch.long)
    ext_loader = DataLoader(
        TensorDataset(ext_enc["input_ids"], ext_enc["attention_mask"], ext_feats, ext_y),
        batch_size=32, shuffle=False, pin_memory=True
    )
    ext_m, ext_probs = evaluate(model, ext_loader, criterion)

    elapsed = round(time.time() - t_start, 1)
    results = {
        "model": f"{MODEL_NAME} + 18 Engineered Features",
        "label_mapping": {"Safe Email": 0, "Phishing Email": 1},
        "save_path": SAVE_PATH,
        "feature_clip": FEATURE_CLIP,
        "epochs": EPOCHS,
        "batch_size_effective": BATCH_SIZE * GRAD_ACCUM,
        "lr_encoder": LR,
        "lr_head": HEAD_LR,
        "elapsed_sec": elapsed,
        "history": history,
        "test_050": test_m,
        "ext_v4_050": ext_m,
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    np.save("results/hybrid_roberta_test_phish_prob.npy", test_probs)
    np.save("results/hybrid_roberta_ext_phish_prob.npy", ext_probs)

    print("\n========== HYBRID RoBERTa FINAL RESULTS ==========", flush=True)
    print(f"Test   (N=3503): Acc={test_m['accuracy_pct']:.2f}% | PhP={test_m['phishing_precision_pct']:.2f}% | PhR={test_m['phishing_recall_pct']:.2f}% | PhF1={test_m['phishing_f1_pct']:.2f}% | AUC={test_m['roc_auc_pct']:.2f}% | CM={test_m['confusion_matrix']}", flush=True)
    print(f"Ext v4 (N=2000): Acc={ext_m['accuracy_pct']:.2f}% | PhP={ext_m['phishing_precision_pct']:.2f}% | PhR={ext_m['phishing_recall_pct']:.2f}% | PhF1={ext_m['phishing_f1_pct']:.2f}% | AUC={ext_m['roc_auc_pct']:.2f}% | CM={ext_m['confusion_matrix']}", flush=True)
    print(f"Total elapsed: {elapsed:.1f}s | Saved: {SAVE_PATH}", flush=True)


if __name__ == "__main__":
    main()
