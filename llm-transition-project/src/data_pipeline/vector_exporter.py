import os
import json
import numpy as np
import sqlite3

class VectorExporter:
    def __init__(self, db_path: str, export_path: str):
        self.db_path = db_path
        self.export_path = export_path

    def connect_db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def fetch_vectors(self) -> np.ndarray:
        conn = self.connect_db()
        cursor = conn.cursor()
        cursor.execute("SELECT emb FROM docs WHERE done=1")
        vectors = [np.frombuffer(row[0], dtype=np.float32) for row in cursor.fetchall()]
        conn.close()
        return np.array(vectors)

    def export_vectors(self) -> None:
        vectors = self.fetch_vectors()
        with open(self.export_path, 'w') as f:
            json.dump(vectors.tolist(), f)

if __name__ == "__main__":
    db_path = "path/to/your/database.sqlite"
    export_path = "path/to/exported/vectors.json"
    exporter = VectorExporter(db_path, export_path)
    exporter.export_vectors()