#!/usr/bin/env python3
"""
Subjectivity inference + optional tiny manual evaluation.

Runs GroNLP/mdebertav3-subjectivity-english on a CSV of Reddit comments,
saves per-row predictions, and (optionally) creates a small manual-eval CSV
and computes accuracy once you fill in gold labels.

Input dataset: /mnt/data/comments_sample.csv  (expects a 'body' column)  :contentReference[oaicite:0]{index=0}

Usage:
  python subjectivity_run.py
  python subjectivity_run.py --manual_eval_k 30
  # After labeling manual_eval_sample.csv (add gold_label column), run:
  python subjectivity_run.py --score_manual manual_eval_sample.csv
"""

import argparse
import datetime
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.nn.functional import softmax
from transformers import AutoTokenizer, AutoModelForSequenceClassification


DEFAULT_IN_PATH = "./comments_sample.csv"
DEFAULT_OUT_PATH = "./comments_sample_with_subjectivity.csv"
DEFAULT_MODEL = "GroNLP/mdebertav3-subjectivity-english"


def clean_text(x: str) -> str:
    if not isinstance(x, str):
        return ""
    x = x.strip()
    x = " ".join(x.split())  # normalize whitespace
    return x


def load_dataframe(in_path: str) -> pd.DataFrame:
    df = pd.read_csv(in_path)
    if "body" not in df.columns:
        raise ValueError(f"Expected a 'body' column in {in_path}, got columns: {list(df.columns)}")
    df["body_clean"] = df["body"].astype(str).map(clean_text)

    # Drop empty / deleted / removed
    bad = {"[deleted]", "[removed]", ""}
    df = df[~df["body_clean"].str.lower().isin(bad)].copy()
    return df


def run_inference(
    df: pd.DataFrame,
    model_name: str,
    batch_size: int,
    max_length: int,
    device_str: str = "auto",
) -> pd.DataFrame:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    model.to(device)
    model.eval()

    # Map predicted index -> label name
    id2label = model.config.id2label  # e.g., {0: 'OBJ', 1: 'SUBJ'} (may vary)

    texts = df["body_clean"].tolist()
    pred_labels, pred_confs, pred_indices = [], [], []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)

            out = model(**enc)
            probs = softmax(out.logits, dim=-1)  # (B, num_labels)
            conf, pred_idx = torch.max(probs, dim=-1)

            for c, idx in zip(conf.cpu().tolist(), pred_idx.cpu().tolist()):
                pred_indices.append(int(idx))
                pred_labels.append(str(id2label[int(idx)]))
                pred_confs.append(float(c))

    df = df.copy()
    df["pred_idx"] = pred_indices
    df["pred_label"] = pred_labels
    df["pred_conf"] = pred_confs
    df["model_name"] = model_name
    df["run_utc"] = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    return df


def print_quick_report(df: pd.DataFrame) -> None:
    print("\nLabel distribution:")
    print(df["pred_label"].value_counts(dropna=False))

    print("\nAvg confidence by label:")
    print(df.groupby("pred_label")["pred_conf"].mean().sort_values(ascending=False))

    # Print top examples by confidence for the two most common labels
    labels = df["pred_label"].value_counts().index.tolist()[:2]
    for lab in labels:
        print(f"\nTop 5 '{lab}' examples by confidence:")
        top = df[df["pred_label"] == lab].sort_values("pred_conf", ascending=False).head(5)
        for _, r in top.iterrows():
            sub = r["subreddit"] if "subreddit" in r and pd.notna(r["subreddit"]) else ""
            txt = r["body_clean"][:160]
            print(f"- conf={r['pred_conf']:.3f} subreddit={sub} | {txt}")


def make_manual_eval_sample(df: pd.DataFrame, k: int, out_path: str, seed: int) -> None:
    k = min(k, len(df))
    sample = df.sample(n=k, random_state=seed).copy()
    # Keep it minimal and easy to label
    cols = []
    for c in ["id", "subreddit", "created_utc", "body_clean", "pred_label", "pred_conf"]:
        if c in sample.columns:
            cols.append(c)
    sample = sample[cols]
    sample["gold_label"] = ""  # user fills: SUBJ/OBJ (or whatever labels your model outputs)
    sample.to_csv(out_path, index=False)
    print(f"\nCreated manual eval file: {out_path}")
    print("Fill in the 'gold_label' column, then run:")
    print(f"  python {Path(sys.argv[0]).name} --score_manual {out_path}")


def score_manual(manual_csv_path: str) -> None:
    df = pd.read_csv(manual_csv_path)
    required = {"pred_label", "gold_label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{manual_csv_path} must contain columns: {sorted(required)}")

    # Clean gold labels (strip whitespace)
    df["gold_label"] = df["gold_label"].astype(str).str.strip()
    df = df[df["gold_label"] != ""].copy()

    if len(df) == 0:
        print("No gold labels found (gold_label column is empty). Fill it in and re-run.")
        return

    acc = (df["pred_label"] == df["gold_label"]).mean()
    print(f"\nManual accuracy (n={len(df)}): {acc:.3f}")

    # Confusion matrix
    print("\nConfusion matrix:")
    print(pd.crosstab(df["gold_label"], df["pred_label"], rownames=["Gold"], colnames=["Pred"]))

    # Show mistakes (up to 10)
    if "body_clean" in df.columns:
        mistakes = df[df["pred_label"] != df["gold_label"]].copy()
        if len(mistakes) > 0:
            print("\nExamples of mistakes (up to 10):")
            show = mistakes.head(10)
            for _, r in show.iterrows():
                txt = str(r["body_clean"])[:180]
                print(f"- gold={r['gold_label']} pred={r['pred_label']} | {txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", default=DEFAULT_IN_PATH, help="Input CSV (expects 'body' column).")
    ap.add_argument("--out_path", default=DEFAULT_OUT_PATH, help="Output CSV with predictions.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HF model name.")
    ap.add_argument("--batch_size", type=int, default=16, help="Batch size for inference.")
    ap.add_argument("--max_length", type=int, default=256, help="Max token length.")
    ap.add_argument("--device", default="auto", help="auto, cpu, or cuda.")
    ap.add_argument("--manual_eval_k", type=int, default=0, help="Create a manual eval CSV with K rows.")
    ap.add_argument("--manual_eval_out", default="manual_eval_sample.csv", help="Path for manual eval CSV.")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for sampling.")
    ap.add_argument("--score_manual", default=None, help="If set, compute accuracy from a labeled manual eval CSV.")
    args = ap.parse_args()

    if args.score_manual:
        score_manual(args.score_manual)
        return

    df = load_dataframe(args.in_path)
    if len(df) == 0:
        print("No usable rows after filtering. Check your input CSV.")
        return

    df_pred = run_inference(
        df=df,
        model_name=args.model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device_str=args.device,
    )

    df_pred.to_csv(args.out_path, index=False)
    print(f"Saved predictions to: {args.out_path}")
    print_quick_report(df_pred)

    if args.manual_eval_k and args.manual_eval_k > 0:
        make_manual_eval_sample(df_pred, args.manual_eval_k, args.manual_eval_out, args.seed)


if __name__ == "__main__":
    main()
