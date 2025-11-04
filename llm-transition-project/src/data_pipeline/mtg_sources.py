"""Utilities for collecting Magic: The Gathering data and converting it into
instruction-style records suitable for language-model fine-tuning.

The module reuses the Scryfall bulk endpoints to download cards, printings, and
rulings, and also ingests locally cached PDF rulebooks located in
``rag_source``. The output of :func:`collect_instruction_records` is a list of
``{"prompt": str, "response": str, "source": str, "metadata": dict}``
structures that downstream scripts can serialise into JSONL for supervised
fine-tuning.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional

import pdfplumber
import requests
from tqdm import tqdm

SCRYFALL_BULK_URL = "https://api.scryfall.com/bulk-data"
CR_PDF_FALLBACKS = [
    "https://media.wizards.com/2025/downloads/MagicCompRules%2020250725.pdf",
    "https://media.wizards.com/2025/downloads/MagicCompRules%2020250606.pdf",
]
RULEBOOK_EN_PDF = "https://media.wizards.com/images/magic/resources/rules/EN_MTGM14_PrintedRulebook_LR.pdf"
RULEBOOK_DE_PDF = "https://media.wizards.com/images/magic/resources/rules/DE_MTGM14_Rulebook_Web.pdf"
CR_DE_COMMUNITY = "https://magic.freizeitspieler.de/MagicCompRules_20210215_DE.pdf"
WIZ_RULES_EN = "https://magic.wizards.com/en/rules"

CARD_CHUNK_SIZE = 512
RULE_CHUNK_SIZE = 1024
RULE_CHUNK_OVERLAP = 120

@dataclass
class MTGRecord:
    prompt: str
    response: str
    source: str
    metadata: Dict[str, Optional[str]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "prompt": self.prompt,
            "response": self.response,
            "source": self.source,
            "metadata": self.metadata,
        }


def _iso2ts(raw: str) -> int:
    return int(datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp())


def _chunk_text(text: str, size: int, overlap: int = 0) -> List[str]:
    cleaned = (text or "").replace("\r", "").strip()
    if not cleaned:
        return []
    out: List[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + size)
        chunk = cleaned[start:end].strip()
        if chunk:
            out.append(chunk)
        start += step
    return out


def _save_and_unzip(path: str, content: bytes) -> str:
    with open(path, "wb") as handle:
        handle.write(content)
    if path.endswith(".gz"):
        target = path[:-3]
        with gzip.open(path, "rb") as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.remove(path)
        path = target
    return path


def _download_if_newer(type_name: str, local_path: str) -> str:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    response = requests.get(SCRYFALL_BULK_URL, timeout=60)
    response.raise_for_status()
    bulk = response.json()
    entry = next(item for item in bulk["data"] if item["type"] == type_name)
    url, remote_time = entry["download_uri"], entry["updated_at"]

    need_download = True
    meta_path = f"{local_path}.meta"
    if os.path.exists(local_path) and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as meta_file:
            local_meta = json.load(meta_file)
        need_download = _iso2ts(remote_time) > _iso2ts(local_meta.get("updated_at", "1970-01-01T00:00:00Z"))

    if not need_download:
        return local_path

    print(f"Downloading Scryfall bulk {type_name} …")
    payload = requests.get(url, timeout=600)
    payload.raise_for_status()
    out_path = _save_and_unzip(local_path, payload.content)
    with open(f"{out_path}.meta", "w", encoding="utf-8") as meta_file:
        json.dump({"updated_at": remote_time, "source_url": url}, meta_file)
    return out_path


def _extract_text_from_pdf(path: str) -> str:
    pieces: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if text:
                pieces.append(text)
    return "\n".join(pieces)


def _discover_latest_cr_pdf() -> Optional[str]:
    try:
        response = requests.get(WIZ_RULES_EN, timeout=60)
        response.raise_for_status()
        links = re.findall(r"href=['\"]([^'\"]+MagicCompRules[^'\"]+\.pdf)['\"]", response.text, flags=re.IGNORECASE)
        if not links:
            return None
        href = links[0]
        if href.startswith("//"):
            return "https:" + href
        if href.startswith("http"):
            return href
        return requests.compat.urljoin(WIZ_RULES_EN, href)
    except Exception:
        return None


def _download_pdf_if_newer(url: str, out_path: str) -> Optional[str]:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    meta_path = f"{out_path}.meta"
    old_meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as meta_file:
                old_meta = json.load(meta_file)
        except Exception:
            old_meta = {}

    try:
        head = requests.head(url, timeout=30, allow_redirects=True)
        if head.status_code >= 400:
            head = requests.get(url, timeout=600)
            head.raise_for_status()
            headers = head.headers
            content = head.content
        else:
            headers = head.headers
            if old_meta:
                if headers.get("ETag") and headers.get("ETag") == old_meta.get("etag"):
                    return out_path
                if headers.get("Last-Modified") and headers.get("Last-Modified") == old_meta.get("last_modified"):
                    return out_path
            payload = requests.get(url, timeout=600)
            payload.raise_for_status()
            content = payload.content
        with open(out_path, "wb") as handle:
            handle.write(content)
        with open(meta_path, "w", encoding="utf-8") as meta_file:
            json.dump(
                {
                    "source_url": url,
                    "etag": headers.get("ETag"),
                    "last_modified": headers.get("Last-Modified"),
                },
                meta_file,
            )
        return out_path
    except Exception as exc:  # pragma: no cover - network instability
        print(f"Warning: unable to download {url}: {exc}")
        return None


def _ensure_rule_pdfs(data_dir: str) -> List[str]:
    files: List[str] = []
    latest = _discover_latest_cr_pdf()
    if latest:
        target = _download_pdf_if_newer(latest, os.path.join(data_dir, "cr_en.pdf"))
        if target:
            files.append(target)
    else:
        for candidate in CR_PDF_FALLBACKS:
            target = _download_pdf_if_newer(candidate, os.path.join(data_dir, "cr_en.pdf"))
            if target:
                files.append(target)
                break
    for url, out_name in [
        (RULEBOOK_EN_PDF, "rulebook_en.pdf"),
        (RULEBOOK_DE_PDF, "rulebook_de.pdf"),
        (CR_DE_COMMUNITY, "cr_de_unofficial.pdf"),
    ]:
        target = _download_pdf_if_newer(url, os.path.join(data_dir, out_name))
        if target:
            files.append(target)
    return files


def _load_json(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_rulings(path: str) -> Dict[str, List[dict]]:
    rulings: Dict[str, List[dict]] = {}
    for entry in _load_json(path):
        oracle_id = entry.get("oracle_id")
        if not oracle_id:
            continue
        rulings.setdefault(oracle_id, []).append(entry)
    return rulings


def _build_printed_by_oracle(all_cards: Iterable[dict]) -> Dict[str, List[dict]]:
    printed: Dict[str, List[dict]] = {}
    for card in all_cards:
        lang = card.get("lang")
        if lang not in ("en", "de"):
            continue
        oracle_id = card.get("oracle_id")
        if not oracle_id:
            continue
        printed.setdefault(oracle_id, []).append(
            {
                "lang": lang,
                "printed_name": card.get("printed_name"),
                "printed_text": card.get("printed_text"),
                "set": card.get("set"),
            }
        )
    return printed


def _card_records(card: dict, rulings: Dict[str, List[dict]], printed_by_oracle: Dict[str, List[dict]], include_printed: bool) -> Iterable[MTGRecord]:
    name = card.get("name", "")
    oracle_text = card.get("oracle_text") or ""
    oracle_id = card.get("oracle_id") or ""

    if oracle_text:
        yield MTGRecord(
            prompt=f"Question: What does the Magic: The Gathering card \"{name}\" do?\nAnswer:",
            response=oracle_text.strip(),
            source="card",
            metadata={"oracle_id": oracle_id, "lang": "en"},
        )

    if include_printed:
        for printed in printed_by_oracle.get(oracle_id, []):
            printed_text = printed.get("printed_text")
            if not printed_text:
                continue
            lang = printed.get("lang", "en").upper()
            yield MTGRecord(
                prompt=f"Question: Provide the {lang} printed text for \"{name}\".\nAnswer:",
                response=printed_text.strip(),
                source="printed",
                metadata={"oracle_id": oracle_id, "lang": printed.get("lang", "en")},
            )

    for ruling in rulings.get(oracle_id, []):
        comment = ruling.get("comment")
        if not comment:
            continue
        pub_date = ruling.get("published_at", "unknown date")
        yield MTGRecord(
            prompt=f"Question: According to official rulings on {pub_date}, how does \"{name}\" behave?\nAnswer:",
            response=comment.strip(),
            source="ruling",
            metadata={"oracle_id": oracle_id, "published_at": pub_date},
        )


def _rule_records(pdf_path: str) -> Iterable[MTGRecord]:
    text = _extract_text_from_pdf(pdf_path)
    if not text:
        return []
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    lang = "de" if "_de" in base.lower() else "en"
    chunks = _chunk_text(text, RULE_CHUNK_SIZE, RULE_CHUNK_OVERLAP)
    for idx, chunk in enumerate(chunks):
        yield MTGRecord(
            prompt=f"Question: Provide the official Magic rules excerpt {idx+1} from {base}.\nAnswer:",
            response=chunk,
            source="rules",
            metadata={"lang": lang, "title": base, "chunk_index": str(idx)},
        )


def collect_instruction_records(
    data_dir: str,
    include_printed: bool = False,
    include_rules: bool = True,
) -> List[Dict[str, object]]:
    """Gather training records ready for JSONL export.

    Parameters
    ----------
    data_dir:
        Directory where Scryfall assets and rule PDFs will be cached.
    include_printed:
        Whether to include printed text in non-English languages. Enabling this
        significantly increases dataset size.
    include_rules:
        When true, rule PDFs are downloaded (if necessary) and chunked into
        instruction-response pairs.
    """
    os.makedirs(data_dir, exist_ok=True)

    oracle_path = _download_if_newer("oracle_cards", os.path.join(data_dir, "oracle_cards.json"))
    all_cards_path = _download_if_newer("all_cards", os.path.join(data_dir, "all_cards.json"))
    rulings_path = _download_if_newer("rulings", os.path.join(data_dir, "rulings.json"))

    oracle_cards = list(_load_json(oracle_path))
    all_cards = list(_load_json(all_cards_path))
    rulings = _load_rulings(rulings_path)
    printed_by_oracle = _build_printed_by_oracle(all_cards)

    records: List[MTGRecord] = []
    for card in tqdm(oracle_cards, desc="Building card records"):
        records.extend(
            _card_records(card, rulings, printed_by_oracle, include_printed)
        )

    if include_rules:
        pdf_paths = _ensure_rule_pdfs(data_dir)
        for pdf in tqdm(pdf_paths, desc="Processing rule PDFs"):
            records.extend(_rule_records(pdf))

    return [rec.to_dict() for rec in records]