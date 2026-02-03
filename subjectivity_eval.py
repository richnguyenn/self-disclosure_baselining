#!/usr/bin/env python
import sqlite3
import json
import csv
import logging
import argparse
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

try:
    import nltk
    from nltk.tokenize import sent_tokenize
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    HAVE_NLTK = True
except ImportError:
    HAVE_NLTK = False

try:
    from transformers import pipeline
    HAVE_TRANSFORMERS = True
except ImportError:
    HAVE_TRANSFORMERS = False

try:
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def simple_sentence_split(text: str) -> List[str]:
    """Fallback sentence splitter using regex."""
    import re
    # Split on sentence boundaries
    sentences = re.split(r'[.!?]+(?:\s+|$)', text)
    # Clean and filter
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def split_into_sentences(text: str, max_sentences: int = 3) -> List[str]:
    """Split text into sentences, limiting to max_sentences."""
    if HAVE_NLTK:
        try:
            sentences = sent_tokenize(text)
        except Exception:
            sentences = simple_sentence_split(text)
    else:
        sentences = simple_sentence_split(text)
    
    return sentences[:max_sentences]


def normalize_text(text: str) -> str:
    """Normalize whitespace and remove control characters."""
    import unicodedata
    # Remove control characters
    text = ''.join(ch for ch in text if unicodedata.category(ch)[0] != 'C' or ch in '\n\t')
    # Normalize whitespace
    text = ' '.join(text.split())
    return text


def sample_comments(
    db_path: str,
    sample_size: int = 100,
    subreddit: Optional[str] = None,
    min_len: int = 20,
    seed: int = 0
) -> List[Dict]:
    """Sample comments from SQLite database."""
    random.seed(seed)
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Build query
    where_clauses = [
        "body IS NOT NULL",
        "body NOT IN ('[deleted]', '[removed]')",
        f"LENGTH(body) >= {min_len}"
    ]
    
    if subreddit:
        where_clauses.append(f"LOWER(subreddit) = LOWER('{subreddit}')")
    
    where_clause = " AND ".join(where_clauses)
    
    # Get total count
    count_query = f"SELECT COUNT(*) as cnt FROM comments WHERE {where_clause}"
    cursor.execute(count_query)
    total_count = cursor.fetchone()['cnt']
    logger.info(f"Total matching comments in DB: {total_count}")
    
    if total_count == 0:
        logger.warning("No comments found matching criteria.")
        return []
    
    # Sample using ORDER BY RANDOM()
    sample_query = f"""
        SELECT id, author, body, subreddit, created_utc, score, parent_id, link_id, controversiality
        FROM comments
        WHERE {where_clause}
        ORDER BY RANDOM()
        LIMIT {sample_size}
    """
    
    cursor.execute(sample_query)
    rows = cursor.fetchall()
    conn.close()
    
    comments = [dict(row) for row in rows]
    logger.info(f"Sampled {len(comments)} comments")
    return comments


def load_comments_from_csv(csv_path: str, min_len: int = 20) -> List[Dict]:
    """Load comments from a CSV file for offline processing."""
    comments: List[Dict] = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            body = row.get('body') or row.get('comment_body') or ''
            if not body:
                continue
            if body in ('[deleted]', '[removed]'):
                continue
            if len(body) < min_len:
                continue
            comments.append({
                'id': row.get('id') or row.get('comment_id') or '',
                'author': row.get('author') or '',
                'body': body,
                'subreddit': row.get('subreddit') or row.get('subreddit_name') or '',
                'created_utc': int(row.get('created_utc') or 0),
                'score': int(row.get('score') or 0),
                'parent_id': row.get('parent_id') or '',
                'link_id': row.get('link_id') or '',
                'controversiality': int(row.get('controversiality') or 0),
            })
    logger.info(f"Loaded {len(comments)} comments from CSV: {csv_path}")
    return comments


def preprocess_and_split(
    comments: List[Dict],
    max_sentences_per_comment: int = 3
) -> List[Dict]:
    """Convert comments to sentence-level records."""
    sentences_data = []
    
    for comment in comments:
        body = normalize_text(comment['body'])
        sentences = split_into_sentences(body, max_sentences_per_comment)
        
        for sent_idx, sentence in enumerate(sentences):
            if len(sentence.strip()) > 0:  # Skip empty
                sentences_data.append({
                    'comment_id': comment['id'],
                    'subreddit': comment['subreddit'],
                    'created_utc': comment['created_utc'],
                    'sentence_idx': sent_idx,
                    'sentence_text': sentence,
                    'author': comment['author'],
                    'score': comment['score'],
                })
    
    logger.info(f"Extracted {len(sentences_data)} sentences from {len(comments)} comments")
    return sentences_data


def classify_sentences(
    sentences_data: List[Dict],
    device: str = 'cpu',
    batch_size: int = 16
) -> List[Dict]:
    """Run subjectivity classifier on sentences."""
    if not HAVE_TRANSFORMERS:
        raise ImportError("transformers package required. Install with: pip install transformers")
    
    # Initialize pipeline
    model_name = "GroNLP/mdebertav3-subjectivity-english"
    logger.info(f"Loading model: {model_name}")
    
    # Determine actual device
    if device == 'auto':
        import torch
        actual_device = 0 if torch.cuda.is_available() else -1  # -1 = CPU
    else:
        actual_device = -1 if device == 'cpu' else 0
    
    clf = pipeline(
        "text-classification",
        model=model_name,
        device=actual_device
    )
    
    # Extract texts
    texts = [s['sentence_text'] for s in sentences_data]
    
    logger.info(f"Running inference on {len(texts)} sentences (batch_size={batch_size})")
    results = clf(texts, batch_size=batch_size)
    
    # Attach predictions
    for i, (sent_data, pred) in enumerate(zip(sentences_data, results)):
        sent_data['predicted_label'] = pred['label']
        sent_data['confidence'] = pred['score']
    
    logger.info("Inference complete")
    return sentences_data


def compute_summary_stats(sentences_data: List[Dict]) -> Dict:
    """Compute summary statistics."""
    stats = {
        'total_sentences': len(sentences_data),
        'subj_count': 0,
        'obj_count': 0,
        'subj_pct': 0.0,
        'obj_pct': 0.0,
        'mean_confidence': 0.0,
        'by_subreddit': defaultdict(lambda: {'SUBJ': 0, 'OBJ': 0})
    }
    
    total_conf = 0.0
    for sent in sentences_data:
        label = sent['predicted_label']
        conf = sent['confidence']
        total_conf += conf
        
        if label == 'SUBJ':
            stats['subj_count'] += 1
        else:
            stats['obj_count'] += 1
        
        stats['by_subreddit'][sent['subreddit']][label] += 1
    
    if len(sentences_data) > 0:
        stats['mean_confidence'] = total_conf / len(sentences_data)
        stats['subj_pct'] = 100.0 * stats['subj_count'] / len(sentences_data)
        stats['obj_pct'] = 100.0 * stats['obj_count'] / len(sentences_data)
    
    return stats


def save_predictions(sentences_data: List[Dict], out_path: str):
    """Save predictions to CSV."""
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'comment_id', 'subreddit', 'created_utc', 'sentence_idx',
                'sentence_text', 'predicted_label', 'confidence', 'author', 'score'
            ]
        )
        writer.writeheader()
        writer.writerows(sentences_data)
    
    logger.info(f"Predictions saved to {out_path}")


def print_qualitative_report(sentences_data: List[Dict], stats: Dict, top_n: int = 5):
    """Print summary and qualitative examples."""
    print("\n" + "="*80)
    print("SUBJECTIVITY CLASSIFICATION REPORT")
    print("="*80)
    
    print(f"\nOverall Statistics:")
    print(f"  Total sentences: {stats['total_sentences']}")
    print(f"  Subjective (SUBJ): {stats['subj_count']} ({stats['subj_pct']:.1f}%)")
    print(f"  Objective (OBJ): {stats['obj_count']} ({stats['obj_pct']:.1f}%)")
    print(f"  Mean confidence: {stats['mean_confidence']:.3f}")
    
    print(f"\nBy Subreddit:")
    for sub, counts in sorted(stats['by_subreddit'].items()):
        total = counts['SUBJ'] + counts['OBJ']
        pct_subj = 100.0 * counts['SUBJ'] / total if total > 0 else 0
        print(f"  {sub}: {counts['SUBJ']}/{total} SUBJ ({pct_subj:.1f}%)")
    
    # Top subjective
    sorted_by_subj = sorted(
        [s for s in sentences_data if s['predicted_label'] == 'SUBJ'],
        key=lambda x: x['confidence'],
        reverse=True
    )
    
    if sorted_by_subj:
        print(f"\nTop {top_n} Most Subjective Sentences:")
        for i, sent in enumerate(sorted_by_subj[:top_n], 1):
            print(f"  {i}. [{sent['subreddit']}] ({sent['confidence']:.3f})")
            print(f"     \"{sent['sentence_text'][:100]}...\"")
    
    # Top objective
    sorted_by_obj = sorted(
        [s for s in sentences_data if s['predicted_label'] == 'OBJ'],
        key=lambda x: x['confidence'],
        reverse=True
    )
    
    if sorted_by_obj:
        print(f"\nTop {top_n} Most Objective Sentences:")
        for i, sent in enumerate(sorted_by_obj[:top_n], 1):
            print(f"  {i}. [{sent['subreddit']}] ({sent['confidence']:.3f})")
            print(f"     \"{sent['sentence_text'][:100]}...\"")
    
    # Random examples
    if len(sentences_data) > 0:
        random_samples = random.sample(sentences_data, min(3, len(sentences_data)))
        print(f"\nRandom Examples:")
        for i, sent in enumerate(random_samples, 1):
            print(f"  {i}. [{sent['predicted_label']}] {sent['subreddit']} ({sent['confidence']:.3f})")
            print(f"     \"{sent['sentence_text'][:100]}...\"")
    
    print("\n" + "="*80)


def manual_eval_mode(sentences_data: List[Dict], k: int = 30) -> Optional[Dict]:
    """Interactive manual evaluation mode."""
    if not HAVE_SKLEARN:
        logger.warning("scikit-learn not available; skipping manual evaluation.")
        return None
    
    # Sample or use first k
    eval_samples = sentences_data[:k] if len(sentences_data) >= k else sentences_data
    
    print(f"\n[MANUAL EVALUATION MODE]")
    print(f"You will label {len(eval_samples)} sentences.")
    print(f"Type 's' for SUBJ, 'o' for OBJ, or 'skip' to skip.\n")
    
    gold_labels = []
    pred_labels = []
    
    for i, sent in enumerate(eval_samples):
        print(f"\n[{i+1}/{len(eval_samples)}] {sent['subreddit']}")
        print(f"Text: {sent['sentence_text']}")
        print(f"Model prediction: {sent['predicted_label']} ({sent['confidence']:.3f})")
        
        while True:
            user_input = input("Your label (s/o/skip): ").strip().lower()
            if user_input in ['s', 'o', 'skip']:
                break
            print("Invalid input. Enter 's', 'o', or 'skip'.")
        
        if user_input != 'skip':
            gold_label = 'SUBJ' if user_input == 's' else 'OBJ'
            gold_labels.append(gold_label)
            pred_labels.append(sent['predicted_label'])
    
    if not gold_labels:
        logger.warning("No labels provided.")
        return None
    
    # Compute metrics
    acc = accuracy_score(gold_labels, pred_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold_labels, pred_labels, average='weighted'
    )
    
    metrics = {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'num_labeled': len(gold_labels)
    }
    
    print(f"\n[MANUAL EVALUATION RESULTS]")
    print(f"Accuracy: {acc:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1 Score: {f1:.3f}")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description='Classify Reddit comments for subjectivity.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        '--db_path',
        default='/home/public/reddit/reddit.db',
        help='Path to SQLite database (default: /home/public/reddit/reddit.db)'
    )
    parser.add_argument(
        '--input_csv',
        default=None,
        help='Optional: use an existing CSV of comments instead of querying the database'
    )
    parser.add_argument(
        '--subreddit',
        default=None,
        help='Filter to specific subreddit (case-insensitive, optional)'
    )
    parser.add_argument(
        '--sample_size',
        type=int,
        default=100,
        help='Number of comments to sample (default: 100)'
    )
    parser.add_argument(
        '--min_len',
        type=int,
        default=20,
        help='Minimum comment body length in chars (default: 20)'
    )
    parser.add_argument(
        '--max_sentences_per_comment',
        type=int,
        default=3,
        help='Max sentences to extract per comment (default: 3)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed (default: 0)'
    )
    parser.add_argument(
        '--out_path',
        default='subjectivity_preds.csv',
        help='Output CSV path (default: subjectivity_preds.csv)'
    )
    parser.add_argument(
        '--save_sample_csv',
        default=None,
        help='Optional: save the sampled comments to this CSV before inference'
    )
    parser.add_argument(
        '--device',
        default='cpu',
        choices=['cpu', 'auto'],
        help='Device to use: cpu or auto (default: cpu)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Batch size for inference (default: 16)'
    )
    parser.add_argument(
        '--manual_eval_k',
        type=int,
        default=0,
        help='If > 0, enable manual labeling on first K sentences (default: 0, off)'
    )
    
    args = parser.parse_args()
    
    # Check dependencies
    if not HAVE_TRANSFORMERS:
        logger.error("transformers package required. Install with: pip install transformers")
        return 1
    
    # Load comments either from CSV or DB
    try:
        if args.input_csv:
            comments = load_comments_from_csv(
                args.input_csv,
                min_len=args.min_len
            )
        else:
            comments = sample_comments(
                args.db_path,
                sample_size=args.sample_size,
                subreddit=args.subreddit,
                min_len=args.min_len,
                seed=args.seed
            )
    except Exception as e:
        logger.error(f"Failed to load comments: {e}")
        return 1
    
    if not comments:
        logger.warning("No comments to process.")
        return 0

    # Optionally persist sampled comments for reuse
    if args.save_sample_csv:
        sample_path = args.save_sample_csv
        with open(sample_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    'id', 'author', 'body', 'subreddit', 'created_utc',
                    'score', 'parent_id', 'link_id', 'controversiality'
                ]
            )
            writer.writeheader()
            writer.writerows(comments)
        logger.info(f"Sampled comments saved to {sample_path}")
    
    # Preprocess
    sentences_data = preprocess_and_split(
        comments,
        max_sentences_per_comment=args.max_sentences_per_comment
    )
    
    if not sentences_data:
        logger.warning("No sentences extracted.")
        return 0
    
    # Classify
    try:
        sentences_data = classify_sentences(
            sentences_data,
            device=args.device,
            batch_size=args.batch_size
        )
    except Exception as e:
        logger.error(f"Classification failed: {e}")
        return 1
    
    # Compute stats
    stats = compute_summary_stats(sentences_data)
    
    # Save results
    save_predictions(sentences_data, args.out_path)
    
    # Print report
    print_qualitative_report(sentences_data, stats)
    
    # Optional manual evaluation
    if args.manual_eval_k > 0:
        manual_eval_mode(sentences_data, k=args.manual_eval_k)
    
    logger.info("Done!")
    return 0


if __name__ == '__main__':
    exit(main())
