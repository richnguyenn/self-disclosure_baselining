import sqlite3

DB_PATH = "/home/public/reddit/reddit.db"

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# 1. List tables
cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
print("Tables:")
for row in cur.fetchall():
    print(row[0])

print("\n---\n")

# 2. Inspect comments schema (adjust table name if needed)
cur.execute("PRAGMA table_info(comments);")
print("Comments table schema:")
for row in cur.fetchall():
    print(row)

print("\n---\n")

# 3. Sample rows
cur.execute("SELECT id, subreddit, body FROM comments LIMIT 5;")
for row in cur.fetchall():
    print(row)

conn.close()
