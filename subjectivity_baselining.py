import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax

# Helper function (normalize whitespace, handle non-strings)
def clean_text(x: str) -> str:
    if not isinstance(x, str):
        return ""
    x = x.strip()
    x = " ".join(x.split())
    return x

# load dataset
df = pd.read_csv("./comments_sample.csv")
df["body_clean"] = df["body"].astype(str).map(clean_text)

# Drop empty / deleted / removed
bad = {"[deleted]", "[removed]", ""}
df = df[~df["body_clean"].str.lower().isin(bad)].copy()

# Load model + tokenizer
tokenizer = AutoTokenizer.from_pretrained("GroNLP/mdebertav3-subjectivity-english")
model = AutoModelForSequenceClassification.from_pretrained("GroNLP/mdebertav3-subjectivity-english")

# Move model to device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Get label mapping
id2label = model.config.id2label  

# Inference loop
texts = df["body_clean"].tolist()
batch_size = 16

# Prediction storage
pred_labels = []
pred_confs = []

with torch.no_grad():
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)

        out = model(**enc)
        probs = softmax(out.logits, dim=-1)

        conf, pred_idx = torch.max(probs, dim=-1)

        for c, idx in zip(conf.cpu().tolist(), pred_idx.cpu().tolist()):
            pred_labels.append(id2label[int(idx)])
            pred_confs.append(float(c))

df["pred_label"] = pred_labels
df["pred_conf"] = pred_confs

# Save results
df.to_csv("./comments_sample_with_subjectivity.csv", index=False)

# Print summary stats
print(f"Saved predictions to ./comments_sample_with_subjectivity.csv")
print("\nLabel distribution:")
print(df["pred_label"].value_counts(dropna=False))
print("\nAvg confidence by label:")
print(df.groupby("pred_label")["pred_conf"].mean().sort_values(ascending=False))

# Show a few most-subjective / most-objective examples (by confidence)
for target_label in ["LABEL_1", "LABEL_0"]:
    if (df["pred_label"] == target_label).any():
        print(f"\nTop 5 '{target_label}' examples by confidence:")
        top = df[df["pred_label"] == target_label].sort_values("pred_conf", ascending=False).head(5)
        for _, r in top.iterrows():
            sub = r.get("subreddit", "")
            print(f"- conf={r['pred_conf']:.3f} subreddit={sub} | {r['body_clean'][:160]}")
