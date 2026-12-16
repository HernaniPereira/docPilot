# Phase 2 — Ingestion pipeline (plan)

**Status:** 🟨 in progress (Step 4: parsers) · **Time:** weeks 2–3, about 6–8 h/week · **Plan source:** [DocPilot Plan, Phase 2](../DocPilot%20Plan.md#phase-2-ingestion-pipeline-week-23)

## Goal

Turn a folder of real documents (PDFs and Markdown) into searchable chunks in Postgres: parse → chunk → embed in batches → store, with file, page and section on every chunk. Running the pipeline twice must be safe. Unchanged files are skipped, changed files are re-ingested, and deleted files lose their chunks.

Phase 1 searched 50 hand-written sentences held in a NumPy array. This phase replaces the array with Postgres + pgvector and the sentences with real documents, using the model chosen in Phase 1: **`ollama/bge-m3`** (1024 dimensions, multilingual, up to 8192 tokens). You'll find out that the hard part of RAG is often getting clean text into good chunks, more than the search itself. Phase 3 builds answers on top of these chunks.

## What you'll have at the end

| Deliverable | Path |
| --- | --- |
| Postgres + pgvector in Docker | `docker-compose.yml` |
| Schema (`documents`, `chunks`, HNSW index) | `src/docpilot/schema.sql` |
| DB connection + schema setup | `src/docpilot/db.py` |
| PDF and Markdown parsers (PyMuPDF, Docling) | `src/docpilot/ingest/parsers.py` |
| Chunkers (fixed + overlap, by heading) | `src/docpilot/ingest/chunkers.py` |
| Idempotent ingest command | `uv run docpilot-ingest ./data` (`src/docpilot/ingest/pipeline.py`) |
| Random chunk viewer | `uv run docpilot-chunks --sample 20` (`src/docpilot/ingest/sample.py`) |
| Top-5 vector search in SQL | `uv run docpilot-retrieve` (`src/docpilot/retrieval/vector.py`) |
| 10 test questions with the expected file and page | `experiments/phase2/questions.jsonl` |
| Parser comparison and notes | `experiments/phase2/RESULTS.md` |

The plan names the command `python ingest.py ./data`. Here it is registered as `docpilot-ingest`, like `docpilot-search` in Phase 1. Your documents stay in `data/`, which Git ignores. `experiments/phase2/` only holds questions and notes, so it is committed.

## Before you start

- [ ] Docker Desktop running.
- [ ] `bge-m3` still pulled in Ollama: `ollama list | grep bge-m3`.
- [ ] A corpus in `data/`, about 5–15 files from the same banking domain as Phase 1, so you can judge results instantly:
  - at least **one PDF with tables**, such as a fee schedule (preçário)
  - at least **one long PDF with sections**, such as account terms and conditions
  - ideally **one multi-column or scanned PDF**, to see parsing break
  - **2–3 Markdown files**, such as FAQs or your own notes
- [ ] Add dependencies:
  ```bash
  uv add "psycopg[binary]" pgvector pymupdf docling
  ```
- [ ] Add `DATABASE_URL=postgresql://docpilot:docpilot@localhost:5432/docpilot` to `.env` and `.env.example`. This is a local development password and must not be reused anywhere else.

> **Note:** Docling is large. It installs PyTorch and downloads layout and OCR models on first use, so the first run takes several minutes. PyMuPDF is a small, fast library with no models.

---

## Step 1 — Learn the concepts (≈2 h)

Read and write a short note in your own words for each:

- [ ] **Text layer vs scanned:** a "digital" PDF stores characters with positions, so extracting text is cheap. A scanned PDF is just images of pages and needs **OCR**. A page where `get_text()` returns almost nothing is probably scanned.
- [ ] **PDF layout traps:** a PDF stores text positions, not reading order. **Multi-column** pages can interleave the two columns. **Tables** come out as a flat stream of cells. **Headers and footers** (bank name, page number) repeat on every page and pollute chunks.
- [ ] **Chunking strategies:**
  - *fixed size + overlap*: cut every N characters with an overlap, so a sentence cut at a boundary still appears whole in one chunk
  - *recursive*: split on paragraphs first, then lines, then sentences, only as far as needed to fit the size
  - *by heading/section*: one chunk per section, split further only if it is too long
- [ ] **Why chunk size matters:** chunks that are too big mix several topics into one vector, making it fuzzy (the Phase 1 lesson, at a larger scale). Chunks that are too small lose context, so "the fee is €5" no longer says *which* fee. `bge-m3` accepts 8192 tokens, but that is a limit, not a target.
- [ ] **Metadata:** file, page, section, doc type and date are stored next to each chunk. Citations in Phase 3 need file and page, and filters in later phases need the rest.
- [ ] **Idempotent ingestion:** running twice gives the same result as running once. The tool is a **content hash** (SHA-256) per file: same hash means skip. A different hash means delete the old chunks and insert new ones. A file that is gone means delete its document.
- [ ] **pgvector + HNSW:** the `vector(1024)` column type and the distance operators `<=>` (cosine distance = 1 − cosine similarity), `<#>` (negative inner product) and `<->` (Euclidean). **HNSW** is an *approximate* nearest-neighbour index: a layered graph that finds near-best results without comparing against every row. Its trade-off is a small loss of recall in exchange for speed. Parameters: `m`, `ef_construction` (build time) and `hnsw.ef_search` (query time).

**Check:** you can explain why one 5,000-token chunk for a whole chapter retrieves worse than ten 500-token chunks, even though the model accepts it.

## Step 2 — Postgres + pgvector in Docker (≈1 h)

Create `docker-compose.yml`:

```yaml
services:
  postgres:
    image: pgvector/pgvector:pg17
    environment:
      POSTGRES_USER: docpilot
      POSTGRES_PASSWORD: docpilot
      POSTGRES_DB: docpilot
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U docpilot"]
      interval: 5s
      retries: 10

volumes:
  pgdata:
```

- [ ] `docker compose up -d`, then `docker compose ps` shows `healthy`.
- [ ] Connect: `docker compose exec postgres psql -U docpilot`, then run `CREATE EXTENSION IF NOT EXISTS vector;` and `SELECT '[1,2,3]'::vector <=> '[1,2,4]'::vector;`.

**Check:** the query returns a small number (cosine distance), and data survives `docker compose down` followed by `up` (the named volume keeps it).

## Step 3 — Schema (≈1 h)

Write `src/docpilot/schema.sql`. Every statement uses `IF NOT EXISTS`, so `db.py` can run the file on every start:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id              bigserial PRIMARY KEY,
    path            text UNIQUE NOT NULL,          -- relative to the data folder
    sha256          text NOT NULL,
    doc_type        text NOT NULL,                 -- pdf | markdown
    parser          text NOT NULL,                 -- pymupdf | docling | markdown
    embedding_model text NOT NULL,                 -- ollama/bge-m3
    status          text NOT NULL DEFAULT 'pending', -- pending | done | failed
    error           text,
    ingested_at     timestamptz
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    doc_id      bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index int NOT NULL,
    content     text NOT NULL,
    embedding   vector(1024) NOT NULL,             -- bge-m3
    page        int,
    section     text,
    metadata    jsonb NOT NULL DEFAULT '{}',
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
```

In `src/docpilot/db.py`:

- [ ] `connect()`: read `DATABASE_URL`, open a `psycopg` connection, call `register_vector(conn)` from `pgvector.psycopg` so NumPy arrays go in and out of `vector` columns directly.
- [ ] `init_schema(conn)`: execute `schema.sql`.

Why this shape:

- `documents` holds one row per file. The hash, status and model live there, and `ON DELETE CASCADE` removes a file's chunks along with it.
- `embedding_model` is recorded so you never mix vectors from two models (the Phase 1 sanity check). `vector(1024)` also rejects a 768-dimension `nomic` vector outright.
- `status` and `error` are what the upload UI will show in Phase 3.

> **Gotcha:** scripts in `/docker-entrypoint-initdb.d` only run when the volume is **empty**, so a schema change there silently does nothing on an existing database. Running `schema.sql` from Python avoids that. For a real schema change during this phase, `docker compose down -v` (wipes the data) and re-ingest. Migrations come later.

## Step 4 — Parse PDFs two ways and compare (≈3 h)

In `src/docpilot/ingest/parsers.py`, both PDF parsers return the same shape, so the rest of the pipeline doesn't care which one ran:

```python
@dataclass
class Block:
    text: str
    page: int              # 1-based
    section: str | None    # nearest heading, if known
    kind: str = "text"     # text | table | heading
```

- [ ] **`parse_pymupdf(path) -> list[Block]`:** `pymupdf.open(path)`, one block per page with `page.get_text()`. Then:
  - strip **headers/footers**: drop lines that appear on more than half of the pages
  - flag pages with fewer than ~20 characters as *probably scanned* and print a warning (PyMuPDF does no OCR)
- [ ] **`parse_docling(path) -> list[Block]`:** `DocumentConverter().convert(path)`, then walk `result.document.iterate_items()`. Take the page from `item.prov[0].page_no`, keep the current heading as `section`, and export each table as Markdown (`table.export_to_markdown()`) in a single `kind="table"` block.
- [ ] **`parse_markdown(path) -> list[Block]`:** one block per heading section, with `section` = the heading path (e.g. `"Cartões > Perda e roubo"`) and `page=None`.
- [ ] Add `--parser pymupdf|docling` to the ingest command (Step 6). Markdown files always use `parse_markdown`.

Compare both parsers on **your PDF with tables** (and the multi-column one if you have it). Dump each output to a text file and read it side by side:

| | PyMuPDF | Docling |
| --- | --- | --- |
| Time for the table PDF | | |
| Table rows still readable (row label next to its value)? | | |
| Multi-column reading order correct? | | |
| Headers/footers removed? | | |
| Section headings detected? | | |
| Scanned page handled? | | |

**Check:** you can point at one table row and say which parser kept "Manutenção de conta" next to its "€5,00", and which one scattered them.

## Step 5 — Chunking (≈2 h)

In `src/docpilot/ingest/chunkers.py`, a chunk carries its text plus the metadata of the block it came from:

- [ ] **`chunk_fixed(text, size=1500, overlap=200)`:** cut by characters, but move each cut back to the nearest paragraph or sentence end so words and sentences stay whole. This is the recursive idea in its simplest form.
- [ ] **`chunk_blocks(blocks, size=1500, overlap=200)`:** walk the parser's blocks. Merge small consecutive blocks from the same section until they reach `size`, split blocks that are too big with `chunk_fixed`, and **never split a table** (a big table becomes one chunk, or one chunk per group of rows with the header row repeated).
- [ ] Each chunk keeps `page` (the page where it starts), `section`, and `metadata` such as `{"kind": "table", "pages": [3, 4]}`.
- [ ] **Prepend context to the text you embed:** `"{file title} > {section}\n\n{content}"`. A chunk that says only "the fee is €5" then also carries *which* fee. Store the plain `content` for display and embed the version with context.

1,500 characters is about 350–450 tokens of Portuguese text. Start there and adjust after reading chunks in Step 7.

**Check:** no chunk is empty, no chunk is above about 2× `size` (except whole tables), and every PDF chunk has a page.

## Step 6 — Embed and upsert: the ingest command (≈3 h)

`src/docpilot/ingest/pipeline.py`, registered in `pyproject.toml`:

```toml
[project.scripts]
docpilot = "docpilot:main"
docpilot-search = "docpilot.retrieval.semantic:main"
docpilot-ingest = "docpilot.ingest.pipeline:main"
docpilot-chunks = "docpilot.ingest.sample:main"
docpilot-retrieve = "docpilot.retrieval.vector:main"
```

For each `.pdf` and `.md` file under the folder:

- [ ] Compute the SHA-256 of the file bytes.
- [ ] **Skip** if a `documents` row exists with the same `path`, same `sha256`, same `embedding_model` and `status = 'done'`.
- [ ] Otherwise parse → chunk → **embed in batches** (e.g. 32 chunks per `litellm.embedding` call, reusing `embed()` from Phase 1, which normalizes the vectors).
- [ ] Write in **one transaction**: upsert the `documents` row (`INSERT … ON CONFLICT (path) DO UPDATE`), `DELETE FROM chunks WHERE doc_id = …`, insert the new chunks, set `status = 'done'` and `ingested_at = now()`. If anything fails halfway, the old chunks stay intact.
- [ ] If a file fails (corrupt PDF, Ollama down), set `status = 'failed'`, store the `error` and move on to the next file.
- [ ] After the loop, **delete stale documents**: rows whose `path` is no longer in the folder (their chunks go by cascade).
- [ ] `--force` re-ingests everything. You need it after changing the parser or the chunk size, because the file hash doesn't change then.
- [ ] Print a summary at the end:

```text
$ uv run docpilot-ingest ./data --parser docling
preçário.pdf            ingerido   48 chunks  (12.3 s)
condições-gerais.pdf    ingerido  131 chunks  (41.0 s)
faq-cartoes.md          ingerido    9 chunks  (0.8 s)
3 ingeridos · 0 ignorados · 0 removidos · 0 falhados · 188 chunks no total
```

> **Gotcha:** Ollama can silently truncate input longer than the model's context window instead of failing. With ~400-token chunks you are far from 8192, but it's one more reason not to send whole chapters.

**Check, the idempotency test:**

1. Run it twice. The second run prints `3 ignorados` and `SELECT count(*) FROM chunks` is unchanged.
2. Edit one Markdown file and run again. Only that file is re-ingested.
3. Move one file out of `data/` and run again. Its document and chunks are gone.

## Step 7 — Read 20 random chunks (≈1 h)

`uv run docpilot-chunks --sample 20` runs `SELECT … ORDER BY random() LIMIT 20` and prints each chunk with its file, page, section and length.

- [ ] Actually read all 20, and note every bad chunk you see. Typical problems:
  - repeated header or footer text
  - a table flattened into a word soup
  - a sentence cut in half, or a chunk that is only a heading
  - two unrelated topics in one chunk
  - wrong page number or missing section
- [ ] Fix the worst problem (parser setting, header filter, chunk size), re-run with `--force`, sample again.

**Check:** at least 18 of 20 chunks are something you'd be happy to show as a citation.

## Step 8 — Top 5 chunks with SQL (≈1 h)

In `src/docpilot/retrieval/vector.py`, embed the question with the **same model** and run:

```sql
SELECT d.path, c.page, c.section,
       1 - (c.embedding <=> %(q)s) AS score,
       left(c.content, 160) AS preview
FROM chunks c
JOIN documents d ON d.id = c.doc_id
ORDER BY c.embedding <=> %(q)s
LIMIT 5;
```

This is the same ranking as Phase 1's `vectors @ query_vector` + `argsort`, now run by Postgres. Order by the distance (`<=>`), not by the computed score, or Postgres can't use the HNSW index.

```text
$ uv run docpilot-retrieve
Pergunta: quanto custa a manutenção da conta?
 0.74  preçário.pdf p.3  Contas à ordem > Comissões      Comissão de manutenção de conta: 5,00 € por mês…
 0.69  condições-gerais.pdf p.12  Encargos               A comissão de manutenção é cobrada mensalmente…
 …
```

- [ ] Write `experiments/phase2/questions.jsonl`, 10 questions about **your** documents with the file and page that should come back:
  ```json
  {"question": "quanto custa a manutenção da conta?", "expected_path": "preçário.pdf", "expected_page": 3, "type": "table"}
  ```
  Mix them: a few answered by plain text, a few by a table, one or two with an exact code or amount, and one with no answer. These become the seed of the Phase 5 golden set.
- [ ] Run all 10 and record whether the expected chunk is in the top 5 (hit@5) and at what rank.
- [ ] Optional: run `EXPLAIN ANALYZE` on the query. With only a few hundred rows the planner may prefer a sequential scan. That's fine, because an exact scan is cheap at this size. Try `SET enable_seqscan = off` to see the HNSW index used.

**Check:** most table and text questions find their chunk in the top 5.

## Step 9 — Write it up (≈30 min)

- [ ] Fill in `experiments/phase2/RESULTS.md`: the parser comparison table, the chunk size you chose and why, the bad chunks from Step 7 and what you did about each, and the hit@5 results for the 10 questions.
- [ ] Pick the default parser and say why.
- [ ] Update the Progress table in the plan: Phase 2 ⬜ → ✅.
- [ ] Update `README.md` with how to start Postgres and run `docpilot-ingest` and `docpilot-retrieve`.
- [ ] Commit (without `data/`).

---

## ✅ Done when

- [ ] `docker compose up -d` starts Postgres with pgvector, and the schema has an HNSW index on `chunks.embedding`.
- [ ] `uv run docpilot-ingest ./data` is safe to run twice: the second run skips everything, an edited file is re-ingested, and a deleted file's chunks are removed.
- [ ] Every chunk has file and section, and every PDF chunk has a page.
- [ ] Both PyMuPDF and Docling were tried on a PDF with tables, and the comparison is written down.
- [ ] You read 20 random chunks and fixed what was wrong with them.
- [ ] One SQL query returns the top 5 chunks for any question (`uv run docpilot-retrieve`).

## Out of scope (comes later)

| Not now | Where |
| --- | --- |
| Generating answers with citations from the chunks | Phase 3 |
| Upload endpoint (`POST /api/documents`) and status in the UI | Phase 3 |
| Tracing ingestion and search in Langfuse | Phase 4 |
| Golden set, hit@k and MRR over many questions | Phase 5 |
| Full-text index and hybrid search for exact codes | Phase 6 |
| Reranking | Phase 6 |
| CSVs (they go to DuckDB, not embeddings) | Phase 7 |
| Background worker, queue, schema migrations | Later, if needed |

## Questions to answer in RESULTS.md

1. Which parser handled your table PDF better, and what did it cost in time and install size? Which one is the default, and when would you use the other?
2. What chunk size did you settle on? Show one question that improved and one that got worse when you changed it.
3. What did the bad chunks in your sample have in common? Was the cause parsing or chunking?
4. Did prepending `file > section` to the embedded text change any results?
5. Did an exact code or amount question (like `invoice #A-1043` in Phase 1) find its chunk in real documents? If not, what does that tell you about Phase 6?
6. What would happen if you switched to `nomic-embed-text` now? (Hint: think about `vector(1024)` and the `embedding_model` column.)
