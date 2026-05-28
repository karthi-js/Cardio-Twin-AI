"""
Run this ONCE to migrate your existing database.db to add the new columns.
Usage: python migrate.py
"""
import sqlite3

DB = "database.db"

conn = sqlite3.connect(DB)
cur  = conn.cursor()

# Check existing columns
cur.execute("PRAGMA table_info(users)")
existing = {row[1] for row in cur.fetchall()}
print("Existing columns:", existing)

# Add missing columns safely
migrations = [
    ("full_name", "TEXT DEFAULT ''"),
    ("email",     "TEXT DEFAULT ''"),
    ("address",   "TEXT DEFAULT ''"),
]

for col, typedef in migrations:
    if col not in existing:
        cur.execute(f"ALTER TABLE users ADD COLUMN {col} {typedef}")
        print(f"✅ Added column: {col}")
    else:
        print(f"⏭  Already exists: {col}")

conn.commit()
conn.close()
print("\nDone. Your database.db is now up to date.")
