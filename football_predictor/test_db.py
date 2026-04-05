from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent
db_path = BASE_DIR / "data" / "football.db"

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM matches")
print(cursor.fetchone())