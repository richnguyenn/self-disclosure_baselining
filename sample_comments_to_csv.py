#!/usr/bin/env python
"""
Sample Reddit comments from a SQLite database and write them to CSV.

Usage:
    python sample_comments_to_csv.py \
        --db_path /home/public/reddit/reddit.db \
        --sample_size 100 \
        --out_path comments_sample.csv

Optional filters:
    --subreddit amitheasshole   # case-insensitive
    --min_len 20                # minimum body length
    --seed 0                    # RNG seed
"""

import argparse
import csv
import logging
import random
import sqlite3
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def sample_comments(
    db_path: str,
    sample_size: int = 100,
    subreddit: Optional[str] = None,
    min_len: int = 20,
    seed: int = 0,
    skip_count: bool = False,
) -> List[Dict]:
    random.seed(seed)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    where = [
        "body IS NOT NULL",
        "body NOT IN ('[deleted]', '[removed]')",
        f"LENGTH(body) >= {min_len}",
    ]
    if subreddit:
        where.append("LOWER(subreddit) = LOWER(?)")
        params = (subreddit,)
    else:
        params = ()
    where_clause = " AND ".join(where)

    # Count (optional)
    if not skip_count:
        cur.execute(f"SELECT COUNT(*) AS cnt FROM comments WHERE {where_clause}", params)
        total = cur.fetchone()["cnt"]
        logger.info(f"Total matching comments: {total}")
        if total == 0:
            conn.close()
            return []

    # Sample
    cur.execute(
        f"""
        SELECT id, author, body, subreddit, created_utc, score, parent_id, link_id, controversiality
        FROM comments
        WHERE {where_clause}
        ORDER BY RANDOM()
        LIMIT {sample_size}
        """,
        params,
    )
    rows = cur.fetchall()
    conn.close()
    comments = [dict(r) for r in rows]
    logger.info(f"Sampled {len(comments)} comments")
    return comments


def save_to_csv(comments: List[Dict], out_path: str):
    fields = [
        "id",
        "author",
        "body",
        "subreddit",
        "created_utc",
        "score",
        "parent_id",
        "link_id",
        "controversiality",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comments)
    logger.info(f"Wrote {len(comments)} rows to {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Sample Reddit comments to CSV")
    ap.add_argument("--db_path", default="/home/public/reddit/reddit.db", help="Path to SQLite DB")
    ap.add_argument("--sample_size", type=int, default=100, help="Number of comments to sample")
    ap.add_argument("--subreddit", default=None, help="Optional subreddit filter (case-insensitive)")
    ap.add_argument("--min_len", type=int, default=20, help="Minimum body length")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    ap.add_argument("--out_path", default="comments_sample.csv", help="Output CSV path")
    ap.add_argument("--skip_count", action="store_true", help="Skip COUNT(*) to avoid long scans on huge tables")
    args = ap.parse_args()

    comments = sample_comments(
        db_path=args.db_path,
        sample_size=args.sample_size,
        subreddit=args.subreddit,
        min_len=args.min_len,
        seed=args.seed,
        skip_count=args.skip_count,
    )

    if not comments:
        logger.warning("No comments sampled; nothing written.")
        return 0

    save_to_csv(comments, args.out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
