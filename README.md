# Bookmark Organizer

Dedupe, dead-link-check, and LLM-classify a Netscape bookmarks export into a clean flat folder structure. Once bootstrapped, grow the library incrementally without re-organizing from scratch.

Built for the case where you've accumulated 1,000+ bookmarks across dozens of nested folders and want to start over with a flat 8-15 folder taxonomy that the LLM derives from your actual content.

## What you get

After running, the project directory contains:

| File | Purpose |
| --- | --- |
| `bookmarks_organized.html` | Drop into Chrome/Brave/Arc/Firefox import |
| `glance.md` | Folder reference for LLMs (and you) — drop into any prompt to classify a new URL |
| `library.json` | Canonical store of every bookmark + classification — source of truth |
| `taxonomy.json` | Locked taxonomy + LLM-derived decision rules (hand-editable) |
| `report.md` | Per-bookmark audit table (sortable, spot-checkable) |

`bookmarks_organized.html`, `glance.md`, and `report.md` are all derived from `library.json` and regenerated on every command.

## Setup

```bash
git clone https://github.com/jwaang/bookmark-organizer.git
cd bookmark-organizer
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # then edit .env to add your OPENAI_API_KEY
```

Optional: set `JINA_API_KEY` in `.env` to lift Jina Reader rate limits (used as a fallback for bot-blocked pages — anonymous use works fine for libraries up to a few thousand URLs).

## Initial bootstrap

```bash
# Stage 1: parse, dedupe, dead-link check, propose taxonomy
python organize.py bootstrap path/to/bookmarks_export.html
# → writes proposed_taxonomy.json, exits

# Edit proposed_taxonomy.json (rename folders, add/remove, tighten descriptions),
# then re-run with --approve to classify and emit.
python organize.py bootstrap path/to/bookmarks_export.html --approve
```

End-to-end runtime for ~1,500 bookmarks: ~5-10 minutes. OpenAI cost: ~$0.10-0.20 (gpt-4o-mini).

## Incremental usage

Once `library.json` exists, never re-bootstrap. Use whichever fits the moment:

```bash
# Periodically, after saving bookmarks normally in your browser:
python organize.py merge path/to/fresh_export.html
# → diffs vs library, classifies only new URLs, re-emits everything

# Add one URL on the fly (good for shortcuts/extensions):
python organize.py add https://example.com/article
# → prints folder + confidence, appends to library, re-emits

# Re-run dead-link checks across the whole library:
python organize.py recheck

# Re-classify any items currently in Review/Unclear:
python organize.py classify-unclear

# Re-emit HTML/report/glance from library.json (no LLM, no network):
python organize.py rebuild
```

`merge` is idempotent — re-running with the same export does nothing.

## How classification works

1. **Parse + dedupe** — regex state-machine over the Netscape format; URL normalization strips `www.`, fragments, and tracking params.
2. **Dead-link check** — async HTTP HEAD/GET, conservative: only HTTP 404/410 marks dead. Timeouts / 403 / 429 / 5xx leave the bookmark alive (better to under-flag than bury alive links).
3. **Taxonomy proposal** — LLM samples 200 bookmarks and proposes 8-15 folders. You edit, then approve.
4. **Pass-1 classify** — title + URL, batched via OpenAI Structured Outputs.
5. **Pass-2 classify** — for low-confidence items, fetch the page (direct GET → [Jina Reader](https://jina.ai/reader/) fallback for JS-only / bot-blocked sites) and re-classify with the page snippet as context.
6. **Subfolder split** — folders with >30 items get auto-split into 2-6 subfolders.
7. **Decision rules** — one extra LLM call extracts 5-10 disambiguation rules from the lowest-confidence borderline items. Saved to `taxonomy.json` and surfaced in `glance.md`.

## Hand-editing

The cheapest iteration loop is: edit `library.json` (or `taxonomy.json`), then `python organize.py rebuild`. No LLM calls, no network, takes seconds.

## Backward compat

`python organize.py path/to/bookmarks.html` (no subcommand) is an alias for `bootstrap path/to/bookmarks.html`.

## Architecture

See [`CLAUDE.md`](./CLAUDE.md) for code-level architecture notes, state model, and gotchas to avoid when modifying `organize.py`.

## License

MIT
