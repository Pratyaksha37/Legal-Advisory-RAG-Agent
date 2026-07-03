"""Rebuild all indexes from PDFs — structured JSON with cross-references as metadata."""

import json, re, sys, pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import fitz
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import faiss
import numpy as np

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
CORPUS_DIR = DATA_DIR / "corpus"
INDEX_DIR = DATA_DIR / "indexes"
FAISS_DIR = INDEX_DIR / "faiss"
BM25_DIR = INDEX_DIR / "bm25"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CONST_ALT_NAMES = {
    "14": "Right to Equality",
    "15": "Prohibition of discrimination on grounds of religion race caste sex or place of birth",
    "16": "Equality of opportunity in matters of public employment",
    "17": "Abolition of Untouchability",
    "18": "Abolition of titles",
    "19": "Freedom of speech",
    "20": "Protection in respect of conviction for offences",
    "21": "Right to Life and Personal Liberty",
    "21A": "Right to Education",
    "22": "Protection against arrest and detention",
    "23": "Prohibition of traffic in human beings and forced labour",
    "24": "Prohibition of employment of children in factories",
    "25": "Freedom of conscience and free profession practice and propagation of religion",
    "26": "Freedom to manage religious affairs",
    "27": "Freedom as to payment of taxes for promotion of any particular religion",
    "28": "Freedom as to attendance at religious instruction",
    "29": "Protection of interests of minorities",
    "30": "Right of minorities to establish and administer educational institutions",
    "32": "Right to Constitutional Remedies",
}


def extract_text(path: str) -> str:
    doc = fitz.open(path)
    pages = []
    for i in range(len(doc)):
        text = doc[i].get_text()
        eng = re.sub(r'[^\x20-\x7E\n]', '', text)
        lines = []
        for line in eng.split('\n'):
            stripped = line.strip()
            if stripped and not re.match(r'^\d+$', stripped) and len(stripped) > 2:
                lines.append(stripped)
        pages.append('\n'.join(lines))
    doc.close()
    return '\n'.join(pages)


def parse_ipc_bns(text: str, act_name: str) -> list[dict]:
    provisions = []
    seen = set()
    chunk_size = 500  # max chars per provision

    # Remove preamble/contents up to first section
    m = re.search(r'\b1\.\s+[A-Z]', text)
    if m:
        text = text[m.start():]

    # Split on section boundaries like "1. Title" or "511. Repeal"
    # Match "number. " where number is followed by uppercase letter
    parts = re.split(r'(?=\b(\d+[A-Z]?)\.\s+[A-Z])', text)

    current = None
    for part in parts:
        m = re.match(r'\b(\d+[A-Z]?)\.\s+([A-Z].*)', part, re.DOTALL)
        if m:
            if current:
                provisions.append(current)
            num = m.group(1)
            body = m.group(2).strip()
            # Title is first ~80 chars or first sentence
            title_end = body.find('.  ')
            title = body[:title_end+1].strip() if title_end > 20 else body[:80].strip()
            content = body[title_end+3:].strip() if title_end > 20 else body[80:].strip()
            content = content[:chunk_size]
            current = {
                'act_name': act_name,
                'type': 'section',
                'number': num,
                'title': title.strip('. '),
                'content': content,
                'cross_references': [],
            }
        elif current:
            current['content'] += ' ' + part.strip()
            if len(current['content']) > chunk_size:
                current['content'] = current['content'][:chunk_size]

    if current:
        provisions.append(current)

    provisions = [p for p in provisions if len(p['content']) > 20]
    return provisions


def parse_constitution(text: str) -> list[dict]:
    provisions = []

    # Find where each article starts: "N. Word..."
    starts = list(re.finditer(r'\n(\d+[A-Z]?)\.\s+([A-Z])', text))

    for i, m in enumerate(starts):
        num = m.group(1)
        base_num = num.rstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
        if not base_num.isdigit() or int(base_num) > 400:
            continue

        start_pos = m.start() + 1
        end_pos = starts[i + 1].start() + 1 if i + 1 < len(starts) else len(text)
        raw = text[start_pos:end_pos]

        # Skip entries where the title doesn't look like a proper article heading
        # (schedule entries are short, amendment notes start with "Ins."/"Subs.")
        skip_prefix = len(num) + 2  # "N. " prefix
        raw_title = raw[skip_prefix:].strip()
        first_word = raw_title.split()[0] if raw_title else ""
        if first_word.lower() in ("ins", "subs", "omitted", "added", "entries"):
            continue

        # Actual articles have content > one line (schedule entries are single items)
        lines = raw.strip().split('\n')
        if len(lines) < 3:
            continue

        # Find title: everything up to the second ". (N)" or ".Uppercase"
        seps = list(re.finditer(r'\.\s*(?:\(\d+[A-Z]?\)\s*)?[A-Z]', raw))
        sep = seps[1] if len(seps) >= 2 else (seps[0] if seps else None)
        if not sep:
            continue

        title = raw[skip_prefix:sep.start() + 1]
        title = re.sub(r'\s+', ' ', title).strip().rstrip('.')
        content = raw[sep.start() + 1:]
        content = re.sub(r'\s*\(\d+[A-Z]?\)\)?\s*', '', content)
        content = re.sub(r'\s+', ' ', content).strip()
        content = re.sub(r'THE CONSTITUTION OF INDIA.*?(?=Part\s|$)', '', content)
        content = re.sub(r'_{3,}', '', content)

        full = f"{title}. {content}" if content else title
        full = re.sub(r'\s+', ' ', full).strip()

        if len(full) < 60 or len(title) < 3:
            continue

        provisions.append({
            'act_name': 'Constitution of India',
            'type': 'article',
            'number': num,
            'title': title,
            'content': full,
            'cross_references': [],
        })

    # Deduplicate: keep the entry that looks most like a real article
    # Real articles have: clause markers in content, short title, legal keywords
    def article_score(p):
        c = p['content']
        t = p['title']
        score = 0
        if re.search(r'\((?:[1-9]|[a-z])\)', c): score += 8
        if re.search(r'right|freedom|liberty|equality|citizen', c[:200].lower()):
            score += 6
        if re.search(r'(?:State|President|Parliament|Supreme Court|High Court)\s+shall', c):
            score += 4
        if any(w in t.lower() for w in ['right','freedom','liberty','equality',
            'prohibition','protection','discrimination','abolition',
            'duties']):
            score += 5
        if re.search(r'(?:[1-9]|A|B|C|D)\.\s+\[', c):
            score -= 3
        score += min(len(c) / 400, 3)
        return score

    seen_nums = {}
    for p in provisions:
        n = p['number']
        if n not in seen_nums or article_score(p) > article_score(seen_nums[n]):
            seen_nums[n] = p
    return list(seen_nums.values())


def parse_generic(text: str, act_name: str) -> list[dict]:
    """Fallback parser for unrecognized PDFs: one chunk per ~500 char window."""
    provisions = []
    seen = set()
    chunk_size = 500
    overlap = 50

    # Strip non-ASCII noise, collapse whitespace
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    pos = 0
    idx = 0
    while pos < len(text):
        end = min(pos + chunk_size, len(text))
        snippet = text[pos:end].strip()
        if len(snippet) > 50:
            heading = snippet[:60].strip()
            provisions.append({
                'act_name': act_name,
                'type': 'segment',
                'number': str(idx),
                'title': heading,
                'content': snippet,
                'cross_references': [],
            })
            idx += 1
        pos += chunk_size - overlap

    return provisions


def find_cross_references(text: str) -> list[str]:
    refs = []
    patterns = [
        (r'(?:section|sec\.?)\s+(\d+[A-Z]?(?:A|B|C|D|E|F)?)\s+of\s+(?:the\s+)?Indian\s+Penal\s+Code', 'IPC'),
        (r'(?:section|sec\.?)\s+(\d+[A-Z]?(?:A|B|C|D|E|F)?)\s+of\s+(?:the\s+)?Bharatiya\s+Nyaya\s+Sanhita', 'BNS'),
        (r'Article\s+(\d+[A-Z]?(?:A|B|C|D|E|F)?)', 'Constitution'),
    ]
    for pattern, act in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            refs.append(f"{act} - {match.group(0).strip()}")
    return list(set(refs))


def build():
    print("=" * 60)
    print("LEGAL RAG — INDEX BUILDER")
    print("=" * 60)

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    BM25_DIR.mkdir(parents=True, exist_ok=True)
    (CORPUS_DIR / "raw").mkdir(parents=True, exist_ok=True)

    all_provisions = []

    # Map filenames to (parser, act_name)
    PARSERS = {
        "IPC.pdf": ("ipc_bns", "Indian Penal Code, 1860"),
        "Bharatiya Nyaya Sanhita (BNS).pdf": ("ipc_bns", "Bharatiya Nyaya Sanhita, 2023"),
        "Constitution.pdf": ("constitution", "Constitution of India"),
        "CrCP.pdf": ("ipc_bns", "Code of Criminal Procedure, 1973"),
    }

    print("\n[1/5] Extracting PDFs...")
    for fname in sorted(RAW_DIR.iterdir()):
        if not fname.suffix.lower() == ".pdf":
            continue
        info = PARSERS.get(fname.name)
        if not info:
            parser_type = "generic"
            act_name = fname.stem
            print(f"  {fname.name} → {act_name}  (generic parser)")
        else:
            parser_type, act_name = info
            print(f"  {fname.name} → {act_name}")
        text = extract_text(str(fname))
        if parser_type == "constitution":
            provisions = parse_constitution(text)
        elif parser_type == "generic":
            provisions = parse_generic(text, act_name)
        else:
            provisions = parse_ipc_bns(text, act_name)
        print(f"    → {len(provisions)} provisions")
        all_provisions.extend(provisions)

    # 2. Cross-references
    print("[4/5] Extracting cross-references...")
    for p in all_provisions:
        refs = find_cross_references(p['content'])
        p['cross_references'] = refs

    print(f"  Total: {len(all_provisions)} provisions")
    print(f"  Cross-refs found: {sum(len(p['cross_references']) for p in all_provisions)}")

    # 3. Build chunks.json
    print("[3/5] Building chunks.json...")
    chunks = []
    for i, p in enumerate(all_provisions):
        chunk_text = f"{p['title']}. {p['content']}" if p['title'] else p['content']
        chunk_text = re.sub(r'\s+', ' ', chunk_text).strip()
        chunk = {
            "chunk_id": f"chk/{i:08x}",
            "document_id": f"doc/{p['act_name'].lower().replace(' ', '_').replace(',', '').replace('.', '')}",
            "parent_id": None,
            "text": chunk_text,
            "heading": (
                f"Article {p['number']}: {p['title']} {'/ ' + CONST_ALT_NAMES.get(p['number'], '') if CONST_ALT_NAMES.get(p['number'], '') else ''}"
                if p['act_name'] == "Constitution of India"
                else f"{p['type'].title()} {p['number']}: {p['title']}"
            ),
            "hierarchy_level": 2,
            "chunk_type": p['type'],
            "metadata": {
                "source_doc_title": p['act_name'],
                "act_name": p['act_name'],
                "section_number": p['number'],
                "cross_references": p['cross_references'],
            }
        }
        chunks.append(chunk)

    # Save chunks
    chunks_path = CORPUS_DIR / "chunks.json"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    print(f"  Saved chunks.json ({len(chunks)} provisions)")

    # 4. Embed + FAISS
    print("[4/5] Embedding with all-MiniLM-L6-v2...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    dim = embeddings.shape[1]
    ids = np.arange(len(embeddings), dtype=np.int64)
    base_index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index = faiss.IndexIDMap(base_index)
    index.add_with_ids(embeddings, ids)

    faiss.write_index(index, str(FAISS_DIR / "index.faiss"))
    id_to_chunk = {}
    chunk_to_id = {}
    for idx, c in enumerate(chunks):
        chunk_id = c["chunk_id"]
        id_to_chunk[str(idx)] = chunk_id
        chunk_to_id[chunk_id] = idx
    mapping = {
        "id_to_chunk": id_to_chunk,
        "chunk_to_id": chunk_to_id,
    }
    with open(FAISS_DIR / "index_mapping.json", "w") as f:
        json.dump(mapping, f)
    print(f"  FAISS: {index.ntotal} vectors, dim {dim}")

    # 5. BM25
    print("[5/5] Building BM25 index...")
    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)
    chunk_ids = [c["chunk_id"] for c in chunks]
    with open(BM25_DIR / "bm25_index.pkl", "wb") as f:
        pickle.dump(bm25, f)
    with open(BM25_DIR / "bm25_corpus.pkl", "wb") as f:
        pickle.dump({"chunk_ids": chunk_ids, "tokenized_corpus": tokenized}, f)
    print(f"  BM25: {len(tokenized)} docs")

    from collections import Counter
    counts = Counter(p['act_name'] for p in all_provisions)
    print(f"\n✅ DONE — Summary:")
    for name, count in counts.most_common():
        print(f"  {name}: {count}")


if __name__ == "__main__":
    build()
