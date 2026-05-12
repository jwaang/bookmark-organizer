# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Single-file Python tool (`organize.py`) that takes a Netscape bookmark export (1k-2k URLs), dedupes/dead-link-checks/LLM-classifies them into a clean folder taxonomy, and maintains the result as a canonical library that can grow incrementally. OpenAI `gpt-4o-mini` via Structured Outputs for classification.

## Commands

All commands run through the project venv:

```bash
# One-time setup
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env  # then add OPENAI_API_KEY

# Smoke-test parser/dedupe (no LLM, no network) — useful when changing parser/normalization
.venv/bin/python -c "from organize import parse_bookmarks, dedupe; \
  bms = parse_bookmarks(open('/path/to/export.html').read()); \
  print(len(bms), '→', len(dedupe(bms)))"

# Run pipeline
.venv/bin/python organize.py bootstrap <export.html>            # stages 1-4 (parse, dedupe, dead-check, propose taxonomy)
.venv/bin/python organize.py bootstrap <export.html> --approve  # stages 5-8 + lock taxonomy + write library
.venv/bin/python organize.py merge <new_export.html>            # diff + classify only new + re-emit
.venv/bin/python organize.py add <url> [--title "..."]          # single URL flow
.venv/bin/python organize.py rebuild                            # re-emit HTML/report/glance only, no LLM, no network
.venv/bin/python organize.py recheck                            # re-run dead-link checks across the whole library + re-emit
.venv/bin/python organize.py classify-unclear [--fetch-timeout 20]  # reclassify any item with folder=None or confidence<0.5
```

`rebuild` is the safe iteration loop: hand-edit `library.json` or `taxonomy.json`, run `rebuild`, no API cost. Use it before reaching for `recheck` / `classify-unclear` (which both spend money/network).

There is no test suite. Verification is by running smoke tests (parser/dedupe in isolation; `rebuild` against a hand-crafted `library.json`).

## Architecture

### Two-phase lifecycle

1. **Bootstrap** (`cmd_bootstrap`): full 8-stage pipeline against an unorganized export. Resumable via `state.cache.json` (keyed to input file SHA) — every stage saves state on completion, re-runs skip completed stages.
2. **Incremental** (`cmd_merge` / `cmd_add` / `cmd_rebuild`): reads the canonical `library.json` + `taxonomy.json`, classifies only new URLs, regenerates derived artifacts. `state.cache.json` is no longer consulted once the library exists.

### Single source of truth: `library.json`

After the first successful `--approve`, `library.json` becomes authoritative. `bookmarks_organized.html`, `report.md`, and `glance.md` are **derived artifacts** — every command (including `add` and `merge`) re-emits all three from the current library. Hand-edit `library.json` and run `rebuild` to apply changes without LLM calls.

### Stage pipeline (bootstrap)

1. Parse — regex state-machine over the Netscape format (NOT BeautifulSoup; the format's `<p>` placement is malformed for tree parsers). Strips `ICON=` data URIs first (60%+ of file bytes).
2. Dedupe — group by `normalize_url()` (strip `www.`, drop fragment, drop trailing `/`, drop tracking params, http→https). Keeps the longest non-truncated title.
3. Dead-link check — `aiohttp` HEAD with GET fallback on 405, 50 concurrent. **Conservative: only HTTP 404/410 → `dead=True`.** Timeouts, 401/403/429/5xx, connection errors → alive. This avoids burying ~300 of 1.5k items in Review/Dead just because Twitter/X/Cloudflare bot-blocks our HEAD requests. (See `_check_one`'s `DEAD_STATUSES = {404, 410}`.)
4. Taxonomy proposal — stratified sample of 200 → LLM proposes 8-15 flat folders → writes `proposed_taxonomy.json` and **exits**. User edits, re-runs with `--approve`.
5. Pass-1 classify — batched (25/call, 10 concurrent), title+URL only, Structured Outputs with `ClassificationItem`.
6. Pass-2 classify — for items with `confidence < LOW_CONFIDENCE` (0.6), fetch page (direct GET → Jina Reader fallback, see below), extract title/meta/body snippet, re-classify.
7. Subfolder split — for each folder with >`SUBFOLDER_THRESHOLD` (30) items, LLM proposes 2-6 subfolders and assigns. **Skips folders that already have any subfolder assigned** (re-splitting overwrites correct assignments and produces nonsense subfolder names; explicit re-split requires clearing `subfolder` to `None` first).
8. Decision-rules generation + emit — one LLM call on the 30 lowest-confidence classified items produces 5-10 disambiguation rules; write `taxonomy.json` (locked) + `library.json` + emit HTML/report/glance.

### Glance file (`glance.md`)

Designed to drop into any LLM prompt as the system message for incremental classification. Contains: folder list with counts, descriptions, subfolders with counts, 3-5 sampled high-confidence example titles per folder, and the decision rules from `taxonomy.json`. Regenerated on every command so examples stay current.

For incremental commands (`merge`, `add`), `_build_classify_system_prompt_v2(glance_text)` wraps the glance content in classification instructions and passes it to the SAME `classify_pass1` / `classify_pass2` functions used by bootstrap (via the `system_prompt=` keyword override). The classification path is unified — only the system prompt differs between bootstrap (taxonomy-only) and incremental (glance-based, includes subfolders + rules).

### State model

- `Bookmark` dataclass (`organize.py:68`) — single source of truth for every field a bookmark carries through the pipeline. New fields can be added with default values; `bookmarks_from_state()` filters unknown keys, so older state caches/libraries remain loadable.
- `state.cache.json` — bootstrap-only resume cache, keyed to input SHA. Discarded once `library.json` exists.
- `proposed_taxonomy.json` — pre-approval, hand-editable.
- `taxonomy.json` — locked taxonomy + decision_rules + locked_at.
- `library.json` — canonical bookmark store (versioned payload with `bookmarks: [...]`).

### OpenAI integration

- Single client factory `get_client()` reads `OPENAI_API_KEY` from `.env`.
- All LLM calls use `client.beta.chat.completions.parse(...)` with Pydantic models (`ClassificationBatch`, `TaxonomyProposal`, `DecisionRules`, `SubfolderSplit` + nested `SubfolderAssignment`) for guaranteed schema compliance. Strict mode requires every nested object schema to have explicit fields (no untyped `dict`/`list[dict]`) — see the `SubfolderAssignment` typed nested model.
- `MODEL = "gpt-4o-mini"` — change in one place. Prompt caching kicks in automatically when the system prompt exceeds ~1024 tokens (the glance-based prompt always does).
- Concurrency caps: `LLM_CONCURRENCY = 10`, batch size 25; HTTP `DEAD_CHECK_CONCURRENCY = 50`, `PAGE_FETCH_CONCURRENCY = 50`.

### Page fetching: direct → Jina Reader fallback

Used by pass-2 classification, `merge`, `add`, and `classify-unclear`.

`_fetch_one` tries direct `aiohttp` GET first. If the response is an error or the extracted snippet is shorter than `JINA_MIN_SNIPPET` (100 chars — typical sign of a JS-only page or login wall), it falls back to **Jina Reader** (`https://r.jina.ai/<url>`), which renders the page in a headless browser and returns clean markdown. This is what lets the tool extract content from Twitter/X, Cloudflare-protected pages, and other bot-hostile sites.

- Anonymous use is fine for typical 1-2k libraries; set `JINA_API_KEY` env var for higher rate limits.
- Separate semaphore: `JINA_CONCURRENCY = 10` (vs. `PAGE_FETCH_CONCURRENCY = 50` for direct) — be polite to Jina's service.
- `JINA_TIMEOUT = 30s` — Jina renders in a headless browser, give it room.
- The Jina response format starts with `Title:`, `URL Source:`, `Published Time:`, then `Markdown Content:` — `_fetch_via_jina` parses this layout via `_JINA_TITLE_RE` / `_JINA_BODY_RE`.
- Disable per-call by passing `use_jina=False` to `_fetch_one` / `fetch_title_and_snippet`.

### Subcommand dispatch

`main()` uses argparse subparsers but also has a backward-compat shim: bare `organize.py <html>` (no subcommand) is rewritten to `bootstrap <html>` before parsing. When adding a new subcommand, register it on `sub` and add an `if args.cmd == ...` branch.

### What to avoid

- Don't switch the parser to BeautifulSoup — the Netscape format's `<DT>` / `<DL>` / `<p>` interleaving doesn't nest cleanly. The regex state machine is intentional.
- Don't add fields to `Bookmark` without defaults — old `state.cache.json` / `library.json` files would fail to load.
- Don't remove the `system_prompt=` keyword on `classify_pass1` / `classify_pass2` — it's the seam between bootstrap (taxonomy prompt) and incremental (glance prompt).
- Don't write directly to `bookmarks_organized.html` — always go through `emit_all()` so HTML, report, and glance stay in sync with `library.json`.
- Don't broaden `DEAD_STATUSES` beyond `{404, 410}` — earlier versions flagged 4xx-blocked / timeouts as dead and buried hundreds of alive links. The conservative direction is correct.
- Don't call `split_subfolders` expecting it to re-split already-split folders — it intentionally skips them. To force a re-split of a folder, clear `bookmark.subfolder = None` on every item in that folder first, then call.
- Don't use untyped `dict` / `list[dict]` in any Pydantic model passed to `client.beta.chat.completions.parse(response_format=...)` — strict mode rejects it. Use a typed nested `BaseModel` (see `SubfolderAssignment` for the pattern).
