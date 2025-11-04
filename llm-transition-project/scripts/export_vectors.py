import os
import json
import sqlite3

def export_vectors(db_path: str, output_path: str):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT id, emb FROM docs WHERE done=1")
    rows = cursor.fetchall()

    vectors = {row[0]: row[1] for row in rows}

    with open(output_path, 'w') as f:
        json.dump(vectors, f)

    conn.close()

if __name__ == "__main__":
    DB_PATH = "path/to/your/vector/database.sqlite"
    OUTPUT_PATH = "path/to/your/output/vectors.json"
    export_vectors(DB_PATH, OUTPUT_PATH)