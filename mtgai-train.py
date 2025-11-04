#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import io
import re
import json
import gzip
import shutil
import time
import sqlite3
import hashlib
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import requests
import numpy as np
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer
try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None

import pdfplumber

# -----------------------
# Configuration
# -----------------------

SCRYFALL_BULK_URL = "https://api.scryfall.com/bulk-data"
DATA_DIR = "rag_source"
DB_PATH = "mtg_vectorstore.sqlite"

# Embedding model: multilingual, supports "query:" / "passage:" prefixes and normalization
EMB_MODEL_NAME = "intfloat/multilingual-e5-base"

# Optional cross-encoder reranker for second-stage scoring
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

# Chunking
CARD_CHUNK_SIZE = 512
RULE_CHUNK_SIZE = 800
RULE_CHUNK_OVERLAP = 120

# Retrieval sizes (if using optional query functions)
VEC_TOP_K = 60
BM25_TOP_K = 60
FINAL_CONTEXT_K = 12

# Wizards rules pages / PDFs
WIZ_RULES_EN = "https://magic.wizards.com/en/rules"  # used to discover latest CR PDF
CR_PDF_FALLBACKS = [
    # latest known 2025 links (try newest first)
    "https://media.wizards.com/2025/downloads/MagicCompRules%2020250725.pdf",
    "https://media.wizards.com/2025/downloads/MagicCompRules%2020250606.pdf",
]
RULEBOOK_EN_PDF = "https://media.wizards.com/images/magic/resources/rules/EN_MTGM14_PrintedRulebook_LR.pdf"
RULEBOOK_DE_PDF = "https://media.wizards.com/images/magic/resources/rules/DE_MTGM14_Rulebook_Web.pdf"
CR_DE_COMMUNITY = "https://magic.freizeitspieler.de/MagicCompRules_20210215_DE.pdf"  # optional mirror

# -----------------------
# Utilities
# -----------------------

def iso2ts(iso: str) -> int:
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())

def get_bulk_meta(type_name: str) -> Tuple[str, str]:
    resp = requests.get(SCRYFALL_BULK_URL, timeout=60)
    resp.raise_for_status()
    bulk = resp.json()
    obj = next(x for x in bulk["data"] if x["type"] == type_name)
    return obj["download_uri"], obj["updated_at"]

def _save_and_maybe_gunzip(local_path: str, content: bytes) -> str:
    open(local_path, "wb").write(content)
    if local_path.endswith(".gz"):
        with gzip.open(local_path, "rb") as f_in, open(local_path[:-3], "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(local_path)
        local_path = local_path[:-3]
    return local_path

def download_if_newer(type_name: str, local_path: str) -> str:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    url, remote_time = get_bulk_meta(type_name)
    need = True
    meta_path = local_path + ".meta"
    if os.path.exists(local_path) and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            local_meta = json.load(f)
        need = iso2ts(remote_time) > iso2ts(local_meta.get("updated_at", "1970-01-01T00:00:00Z"))
    if need:
        print(f"Lade Bulk {type_name} ...")
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        local_real = _save_and_maybe_gunzip(local_path, r.content)
        with open(local_real + ".meta", "w", encoding="utf-8") as f:
            json.dump({"updated_at": remote_time, "source_url": url}, f)
        return local_real
    else:
        print(f"{type_name} ist aktuell")
        return local_path if os.path.exists(local_path) else (local_path[:-3] if local_path.endswith(".gz") else local_path)

def chunk_text(text: str, size: int, overlap: int = 0) -> List[str]:
    t = (text or "").replace("\r", "").strip()
    if not t:
        return []
    chunks = []
    start = 0
    n = len(t)
    step = max(1, size - overlap)
    while start < n:
        end = min(n, start + size)
        piece = t[start:end].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks

def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()

# -----------------------
# Database
# -----------------------

def ensure_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS docs (
            id INTEGER PRIMARY KEY,
            card_id TEXT,
            chunk_idx INT,
            text TEXT,
            emb BLOB,
            done INT DEFAULT 0,
            source_type TEXT,   -- 'card', 'ruling', 'rules_en', 'rules_de'
            lang TEXT,          -- 'en' or 'de'
            title TEXT,         -- for rules PDFs
            section TEXT,       -- for rules sections if parsed
            uri TEXT            -- source URI (e.g., Scryfall)
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS idx_docs_done ON docs(done)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_docs_src_lang ON docs(source_type, lang)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_docs_card ON docs(card_id)")
    # Ensure FTS virtual table is recreated with FTS4
    c.execute("DROP TABLE IF EXISTS docs_fts")
    c.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts4(
            text, content=`docs`
        )
    """)
    c.executescript("""
        DROP TRIGGER IF EXISTS docs_ai;
        DROP TRIGGER IF EXISTS docs_ad;
        DROP TRIGGER IF EXISTS docs_au;

        CREATE TRIGGER docs_ai AFTER INSERT ON docs BEGIN
            INSERT INTO docs_fts(rowid, text) VALUES (new.id, new.text);
        END;
        CREATE TRIGGER docs_ad AFTER DELETE ON docs BEGIN
            DELETE FROM docs_fts WHERE rowid = old.id;
        END;
        CREATE TRIGGER docs_au AFTER UPDATE ON docs BEGIN
            DELETE FROM docs_fts WHERE rowid = old.id;
            INSERT INTO docs_fts(rowid, text) VALUES (new.id, new.text);
        END;
    """)
    c.execute("INSERT INTO docs_fts(rowid, text) SELECT id, text FROM docs WHERE id NOT IN (SELECT rowid FROM docs_fts)")
    conn.commit()
    return conn

def unprocessed_chunks(conn: sqlite3.Connection) -> List[Tuple[int, str]]:
    c = conn.cursor()
    c.execute("SELECT id, text FROM docs WHERE done=0")
    return c.fetchall()

def insert_doc(conn: sqlite3.Connection,
               card_id: str,
               chunk_idx: int,
               text: str,
               source_type: str,
               lang: str,
               title: Optional[str] = None,
               section: Optional[str] = None,
               uri: Optional[str] = None) -> None:
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO docs(card_id, chunk_idx, text, done, source_type, lang, title, section, uri)
        VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?)
        """,
        (card_id, chunk_idx, text, source_type, lang, title, section, uri)
    )

def mark_done(conn: sqlite3.Connection, ids: List[int], embs: np.ndarray) -> None:
    c = conn.cursor()
    for idx, e in zip(ids, embs):
        c.execute("UPDATE docs SET emb=?, done=1 WHERE id=?", (e.tobytes(), idx))
    conn.commit()

# -----------------------
# Loaders
# -----------------------

def load_rulings(path: str) -> Dict[str, List[dict]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rulings: Dict[str, List[dict]] = {}
    for r in data:
        oid = r.get("oracle_id")
        if oid:
            rulings.setdefault(oid, []).append(r)
    return rulings

def build_card_entries(card: dict,
                       rulings_map: Dict[str, List[dict]],
                       printed_by_oracle: Dict[str, List[dict]]) -> List[dict]:
    entries = []
    base = f"Name: {card.get('name','')}\nType: {card.get('type_line','')}\nOracle: {card.get('oracle_text','')}".strip()
    if base:
        for ch in chunk_text(base, CARD_CHUNK_SIZE, 0):
            entries.append({
                "text": ch,
                "source_type": "card",
                "lang": "en",
                "uri": card.get("scryfall_uri"),
                "section": None
            })
    oid = card.get("oracle_id")
    for pr in printed_by_oracle.get(oid, []):
        ptxt = pr.get("printed_text")
        if ptxt:
            name = pr.get("printed_name") or card.get("name", "")
            txt = f"Name: {name}\nType: {card.get('type_line','')}\nPrinted: {ptxt}".strip()
            for ch in chunk_text(txt, CARD_CHUNK_SIZE, 0):
                entries.append({
                    "text": ch,
                    "source_type": "card",
                    "lang": pr.get("lang", "en"),
                    "uri": pr.get("uri"),
                    "section": None
                })
    if oid and oid in rulings_map:
        for r in rulings_map[oid]:
            rtxt = f"Ruling {r.get('published_at','')}: {r.get('comment','')}".strip()
            if rtxt:
                for ch in chunk_text(rtxt, CARD_CHUNK_SIZE, 0):
                    entries.append({
                        "text": ch,
                        "source_type": "ruling",
                        "lang": "en",
                        "uri": r.get("source_uri", ""),
                        "section": r.get("published_at")
                    })
    return entries

def extract_text_from_pdf(path: str) -> str:
    all_text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                all_text.append(text)
    return "\n".join(all_text)

def process_rules_pdfs(directory: str, conn: sqlite3.Connection) -> None:
    files = [f for f in os.listdir(directory) if f.lower().endswith(".pdf")]
    for pdf_file in tqdm(files, desc="PDF-Dateien (Regeln)"):
        path = os.path.join(directory, pdf_file)
        base = os.path.splitext(pdf_file)[0]
        lang = "de" if "_de" in pdf_file.lower() else "en"
        source_type = "rules_de" if lang == "de" else "rules_en"
        title = base
        text = extract_text_from_pdf(path)
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        combined = "\n".join(paragraphs)
        chunks = chunk_text(combined, RULE_CHUNK_SIZE, RULE_CHUNK_OVERLAP)
        for i, ch in enumerate(chunks):
            insert_doc(conn,
                       card_id=f"{source_type}:{title}",
                       chunk_idx=i,
                       text=ch,
                       source_type=source_type,
                       lang=lang,
                       title=title,
                       section=None,
                       uri=None)
    conn.commit()

# -----------------------
# Rules PDF downloader
# -----------------------

def discover_latest_cr_pdf() -> Optional[str]:
    try:
        r = requests.get(WIZ_RULES_EN, timeout=60)
        r.raise_for_status()
        # find any hrefs that contain 'MagicCompRules' and '.pdf'
        links = re.findall(r'href=[\'"]([^\'"]+MagicCompRules[^\'"]+\.pdf)[\'"]', r.text, flags=re.IGNORECASE)
        if links:
            # Prefer absolute links; if relative, join with base
            href = links[0]
            if href.startswith("//"):
                return "https:" + href
            if href.startswith("http"):
                return href
            # unlikely relative; construct absolute
            return requests.compat.urljoin(WIZ_RULES_EN, href)
    except Exception:
        return None
    return None

def _headers_meta(headers: requests.structures.CaseInsensitiveDict) -> dict:
    return {
        "last_modified": headers.get("Last-Modified"),
        "etag": headers.get("ETag")
    }

def download_pdf_if_newer(url: str, out_path: str) -> Optional[str]:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    meta_path = out_path + ".meta"
    old_meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                old_meta = json.load(f)
        except Exception:
            old_meta = {}
    try:
        # Try HEAD first
        h = requests.head(url, timeout=30, allow_redirects=True)
        if h.status_code >= 400:
            # Some servers don't allow HEAD reliably; fallback to GET for meta
            h = requests.get(url, stream=True, timeout=60)
            h.raise_for_status()
            headers = _headers_meta(h.headers)
            content = h.content
        else:
            headers = _headers_meta(h.headers)
            # Compare
            if old_meta and (old_meta.get("etag") and headers.get("etag") == old_meta.get("etag")):
                print(f"PDF aktuell (ETag): {out_path}")
                return out_path
            if old_meta and (old_meta.get("last_modified") and headers.get("last_modified") == old_meta.get("last_modified")):
                print(f"PDF aktuell (Last-Modified): {out_path}")
                return out_path
            # Need to GET
            g = requests.get(url, timeout=600)
            g.raise_for_status()
            content = g.content
        with open(out_path, "wb") as f:
            f.write(content)
        with open(meta_path, "w", encoding="utf-8") as f:
            meta = headers or {}
            meta["source_url"] = url
            json.dump(meta, f)
        print(f"Geladen: {out_path}")
        return out_path
    except Exception as e:
        print(f"Warnung: Konnte PDF nicht laden {url}: {e}")
        return None

def download_rules_pdfs() -> List[str]:
    downloaded = []

    # Discover latest EN Comprehensive Rules from rules page; fallback to known 2025 URLs
    cr_url = discover_latest_cr_pdf()
    if not cr_url:
        for fb in CR_PDF_FALLBACKS:
            # Try fallbacks in order
            test = download_pdf_if_newer(fb, os.path.join(DATA_DIR, "cr_en.pdf"))
            if test:
                downloaded.append(test)
                cr_url = fb
                break
    if cr_url:
        path = os.path.join(DATA_DIR, "cr_en.pdf")
        test = download_pdf_if_newer(cr_url, path)
        if test and test not in downloaded:
            downloaded.append(test)

    # EN basic rulebook (intro)
    rb_en = download_pdf_if_newer(RULEBOOK_EN_PDF, os.path.join(DATA_DIR, "rulebook_en.pdf"))
    if rb_en:
        downloaded.append(rb_en)

    # DE basic rulebook (intro)
    rb_de = download_pdf_if_newer(RULEBOOK_DE_PDF, os.path.join(DATA_DIR, "rulebook_de.pdf"))
    if rb_de:
        downloaded.append(rb_de)

    # Optional DE comprehensive translation mirror
    cr_de = download_pdf_if_newer(CR_DE_COMMUNITY, os.path.join(DATA_DIR, "cr_de_unofficial.pdf"))
    if cr_de:
        downloaded.append(cr_de)

    return downloaded

# -----------------------
# Embeddings
# -----------------------

def encode_passages(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    prefixed = [f"passage: {t}" for t in texts]
    embs = model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
    return embs.astype(np.float32)

def resume_embedding() -> None:
    conn = ensure_db()
    rows = unprocessed_chunks(conn)
    if not rows:
        print("Nichts zu embeddieren.")
        conn.close()
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(EMB_MODEL_NAME, device=device)
    batch = 256
    for i in tqdm(range(0, len(rows), batch), desc="Embeddings erzeugen"):
        chunk_ids, chunk_txts = zip(*rows[i: i + batch])
        embs = encode_passages(model, list(chunk_txts))
        mark_done(conn, list(chunk_ids), embs)
    conn.close()

# -----------------------
# Optional Retrieval (Hybrid + Rerank)
# -----------------------

def classify_query(q: str) -> Dict[str, Tuple[str, ...]]:
    ql = q.lower()
    rules_hint = any(k in ql for k in [
        "how", "when", "priority", "stack", "combat", "attack", "block",
        "trigger", "resolve", "commander", "turn", "phase", "step", "layers",
        "ersetz", "verhind", "zustandsbasierte", "angriff", "blocken", "priorität"
    ])
    if rules_hint:
        return {"source_type": ("rules_en", "rules_de")}
    return {"source_type": ("card", "ruling", "rules_en", "rules_de")}

def embed_query(q: str, model: SentenceTransformer) -> np.ndarray:
    e = model.encode([f"query: {q}"], normalize_embeddings=True, show_progress_bar=False)
    return e.astype(np.float32)[0]

def vector_candidates(conn: sqlite3.Connection,
                      q_emb: np.ndarray,
                      allowed_src: Tuple[str, ...],
                      top_k: int) -> List[Tuple[int, float]]:
    c = conn.cursor()
    placeholders = ",".join("?" for _ in allowed_src)
    c.execute(f"SELECT id, emb FROM docs WHERE done=1 AND source_type IN ({placeholders})", allowed_src)
    candidates = []
    q = q_emb
    for rid, blob in c.fetchall():
        if not blob:
            continue
        v = np.frombuffer(blob, dtype=np.float32)
        score = float(np.dot(q, v))  # normalized vectors
        candidates.append((rid, score))
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[:top_k]

def bm25_candidates(conn: sqlite3.Connection,
                    query_text: str,
                    allowed_src: Tuple[str, ...],
                    top_k: int) -> List[int]:
    c = conn.cursor()
    term = query_text.replace('"', ' ')
    placeholders = ",".join("?" for _ in allowed_src)
    c.execute(f"""
        SELECT d.id
        FROM docs_fts f
        JOIN docs d ON d.id = f.rowid
                WHERE f MATCH ?
          AND d.source_type IN ({placeholders})
        LIMIT {top_k}
    """, (term, *allowed_src))
    return [r[0] for r in c.fetchall()]

def fetch_docs(conn: sqlite3.Connection, ids: List[int]) -> List[dict]:
    if not ids:
        return []
    c = conn.cursor()
    placeholders = ",".join("?" for _ in ids)
    c.execute(f"""
        SELECT id, text, source_type, lang, title, section, uri
        FROM docs
        WHERE id IN ({placeholders})
    """, ids)
    rows = c.fetchall()
    out = []
    for r in rows:
        out.append({
            "id": r[0], "text": r[1], "source_type": r[2], "lang": r[3],
            "title": r[4], "section": r[5], "uri": r[6]
        })
    return out

def cross_encoder_rerank(query: str, docs: List[dict], top_k: int) -> List[dict]:
    if CrossEncoder is None:
        return docs[:top_k]
    model = CrossEncoder(RERANK_MODEL_NAME)
    pairs = [(query, d["text"]) for d in docs]
    scores = model.predict(pairs)
    scored = list(zip(docs, scores))
    scored.sort(key=lambda x: float(x[1]), reverse=True)
    return [d for d, _ in scored[:top_k]]

def retrieve(conn: sqlite3.Connection,
             q: str,
             emb_model: Optional[SentenceTransformer] = None,
             vec_top_k: int = VEC_TOP_K,
             bm25_top_k: int = BM25_TOP_K,
             final_k: int = FINAL_CONTEXT_K) -> List[dict]:
    route = classify_query(q)
    allowed_src = route["source_type"]
    if emb_model is None:
        emb_model = SentenceTransformer(EMB_MODEL_NAME)
    q_emb = embed_query(q, emb_model)
    vec_ids = vector_candidates(conn, q_emb, allowed_src, vec_top_k)
    bm25_ids = bm25_candidates(conn, q, allowed_src, bm25_top_k)
    id_set = [i for i, _ in vec_ids] + bm25_ids
    id_set = list(dict.fromkeys(id_set))
    docs = fetch_docs(conn, id_set)
    docs = cross_encoder_rerank(q, docs, final_k)
    return docs

# -----------------------
# Main build pipeline
# -----------------------

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Starte Datenprüfung und Chunking ...")

    # 1) Download bulks
    oracle_path = download_if_newer("oracle_cards", os.path.join(DATA_DIR, "oracle_cards.json"))
    all_cards_path = download_if_newer("all_cards", os.path.join(DATA_DIR, "all_cards.json"))
    rulings_path = download_if_newer("rulings", os.path.join(DATA_DIR, "rulings.json"))

    # 2) Load
    with open(oracle_path, "r", encoding="utf-8") as f:
        oracle_cards = json.load(f)
    with open(all_cards_path, "r", encoding="utf-8") as f:
        all_cards = json.load(f)
    rulings_map = load_rulings(rulings_path)

    # 3) Build printing map (EN & DE)
    printed_by_oracle: Dict[str, List[dict]] = {}
    for ac in all_cards:
        lang = ac.get("lang")
        if lang not in ("en", "de"):
            continue
        oid = ac.get("oracle_id")
        if not oid:
            continue
        entry = {
            "lang": lang,
            "printed_name": ac.get("printed_name"),
            "printed_text": ac.get("printed_text"),
            "uri": ac.get("scryfall_uri"),
            "set": ac.get("set")
        }
        printed_by_oracle.setdefault(oid, []).append(entry)

    # 4) Index into DB (cards + rulings + printed)
    conn = ensure_db()
    c = conn.cursor()

    existing_oracles = set(r[0] for r in c.execute("SELECT DISTINCT card_id FROM docs WHERE source_type IN ('card','ruling')"))
    to_add = [card for card in oracle_cards if card.get("oracle_id") not in existing_oracles]

    for card in tqdm(to_add, desc="Neue Karten + Rulings"):
        oracle_id = card.get("oracle_id")
        entries = build_card_entries(card, rulings_map, printed_by_oracle)
        group_idx = 0
        for e in entries:
            insert_doc(conn,
                       card_id=oracle_id,
                       chunk_idx=group_idx,
                       text=e["text"],
                       source_type=e["source_type"],
                       lang=e["lang"],
                       title=None,
                       section=e["section"],
                       uri=e["uri"])
            group_idx += 1
    conn.commit()

    # 5) Download rules PDFs (EN CR discovered, EN/DE rulebooks, DE community CR)
    print("Lade Regel-PDFs ...")
    got = download_rules_pdfs()
    print(f"Regel-PDFs: {len(got)} Dateien bereit")

    # 6) Ingest rules PDFs in DATA_DIR (language inferred from filename suffix _en/_de)
    process_rules_pdfs(DATA_DIR, conn)
    conn.close()

    print("Erzeuge fehlende Embeddings ...")
    resume_embedding()
    print("Fertig – Vectorstore ist auf Stand.")

if __name__ == "__main__":
    main()
