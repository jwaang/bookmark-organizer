"""Bookmark organizer: dedupe, dead-link check, LLM classify, emit clean HTML.

Usage:
    python organize.py bootstrap <bookmarks.html>             # initial: parse, dedupe, dead-check, propose taxonomy
    python organize.py bootstrap <bookmarks.html> --approve   # classify, emit, write canonical library + locked taxonomy
    python organize.py merge <new_bookmarks.html>             # diff vs library, classify only new, append, re-emit
    python organize.py add <url> [--title "..."]              # classify single URL, append, re-emit
    python organize.py rebuild                                # re-emit HTML/report/glance from library (no LLM)

    python organize.py <bookmarks.html>                       # backward-compat alias for `bootstrap`
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime as dt
import hashlib
import html
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qsl, urlencode, urlparse

import aiohttp
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from tqdm.asyncio import tqdm as atqdm

# ───────────────────────── constants ─────────────────────────

PROJECT_DIR = Path(__file__).resolve().parent
STATE_PATH = PROJECT_DIR / "state.cache.json"
TAXONOMY_PATH = PROJECT_DIR / "proposed_taxonomy.json"   # pre-approval draft
TAXONOMY_LOCKED_PATH = PROJECT_DIR / "taxonomy.json"     # locked, with decision_rules
LIBRARY_PATH = PROJECT_DIR / "library.json"              # canonical store after first --approve
HTML_OUT = PROJECT_DIR / "bookmarks_organized.html"
REPORT_OUT = PROJECT_DIR / "report.md"
GLANCE_OUT = PROJECT_DIR / "glance.md"

MODEL = "gpt-4o-mini"
DEAD_CHECK_CONCURRENCY = 50
DEAD_CHECK_TIMEOUT = 10
PAGE_FETCH_CONCURRENCY = 50
PAGE_FETCH_TIMEOUT = 8
PAGE_FETCH_MAX_BYTES = 200_000
LLM_CONCURRENCY = 10
LLM_BATCH_SIZE = 25
LOW_CONFIDENCE = 0.6
UNCLEAR_FLOOR = 0.5
SUBFOLDER_THRESHOLD = 30
TAXONOMY_SAMPLE_SIZE = 200

# Jina Reader (https://jina.ai/reader/) — headless render → clean markdown.
# Used as fallback when direct fetch fails or returns a useless snippet.
JINA_READER_PREFIX = "https://r.jina.ai/"
JINA_TIMEOUT = 30
JINA_CONCURRENCY = 10
JINA_MIN_SNIPPET = 100  # if direct fetch returns less than this, try Jina

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "ref", "ref_src", "ref_url", "fbclid", "gclid", "mc_cid", "mc_eid",
    "igshid", "_ga", "yclid", "msclkid", "vero_conv", "vero_id",
}

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

# ───────────────────────── models ─────────────────────────


@dataclass
class Bookmark:
    url: str
    title: str
    original_path: list[str]
    add_date: int | None = None
    norm_url: str = ""
    merged_count: int = 1
    merged_paths: list[list[str]] = field(default_factory=list)
    dead: bool = False
    http_status: int | None = None
    final_url: str | None = None
    folder: str | None = None
    subfolder: str | None = None
    confidence: float | None = None
    reason: str | None = None
    pass2_used: bool = False
    source: str = "bootstrap"          # bootstrap | merge | add
    added_at: str | None = None        # ISO timestamp set when entering library


# ───────────────────────── url normalization ─────────────────────────


def normalize_url(url: str) -> str:
    try:
        u = urlparse(url.strip())
    except Exception:
        return url.strip().lower()
    scheme = (u.scheme or "").lower()
    if scheme not in ("http", "https"):
        return url.strip().lower()
    host = u.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    qs = [
        (k, v)
        for k, v in parse_qsl(u.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS
    ]
    qs.sort()
    query = urlencode(qs)
    path = u.path.rstrip("/") or "/"
    return f"https://{host}{path}{('?' + query) if query else ''}"


# ───────────────────────── parser ─────────────────────────

_TOKEN_RE = re.compile(
    r'<DT><H3(?P<h3attrs>[^>]*)>(?P<folder>.*?)</H3>'
    r'|<DT><A\s+HREF="(?P<url>[^"]+)"(?P<aattrs>[^>]*)>(?P<title>.*?)</A>'
    r'|</DL>',
    re.IGNORECASE | re.DOTALL,
)
_ADD_DATE_RE = re.compile(r'ADD_DATE="(\d+)"', re.IGNORECASE)
_ICON_RE = re.compile(r'\s+ICON="[^"]*"', re.IGNORECASE)


def parse_bookmarks(html_text: str) -> list[Bookmark]:
    # Strip ICON= attrs (huge data URIs, irrelevant) — speeds regex
    html_text = _ICON_RE.sub("", html_text)
    bookmarks: list[Bookmark] = []
    folder_stack: list[str] = []
    for m in _TOKEN_RE.finditer(html_text):
        if m.group("folder") is not None:
            folder_stack.append(html.unescape(m.group("folder")).strip())
        elif m.group("url") is not None:
            url = html.unescape(m.group("url")).strip()
            if not url or url.startswith(("javascript:", "place:", "about:")):
                continue
            title = html.unescape(m.group("title")).strip() or url
            attrs = m.group("aattrs") or ""
            md = _ADD_DATE_RE.search(attrs)
            add_date = int(md.group(1)) if md else None
            # Skip the synthetic top-level "Bookmarks" wrapper from the path
            path = [p for p in folder_stack if p.lower() != "bookmarks"]
            bookmarks.append(
                Bookmark(
                    url=url,
                    title=title,
                    original_path=path,
                    add_date=add_date,
                    norm_url=normalize_url(url),
                )
            )
        else:
            if folder_stack:
                folder_stack.pop()
    return bookmarks


# ───────────────────────── dedupe ─────────────────────────


def dedupe(bookmarks: list[Bookmark]) -> list[Bookmark]:
    groups: dict[str, list[Bookmark]] = defaultdict(list)
    for b in bookmarks:
        groups[b.norm_url].append(b)
    out: list[Bookmark] = []
    for norm, items in groups.items():
        if len(items) == 1:
            items[0].merged_paths = [items[0].original_path]
            out.append(items[0])
            continue
        # Keep longest non-truncated title, prefer titles without "..."
        def title_score(b: Bookmark) -> tuple[int, int]:
            t = b.title
            return (0 if t.endswith("…") or "..." in t else 1, len(t))
        best = max(items, key=title_score)
        best.merged_count = len(items)
        best.merged_paths = [it.original_path for it in items]
        out.append(best)
    return out


# ───────────────────────── dead-link check ─────────────────────────


async def _check_one(
    sess: aiohttp.ClientSession, sem: asyncio.Semaphore, b: Bookmark
) -> None:
    """Mark dead ONLY on definitive 404/410. Treat 4xx-blocked, 5xx, timeouts as alive
    (user can verify in browser). Conservative: better to under-flag than to bury
    alive links in Review/Dead."""
    DEAD_STATUSES = {404, 410}
    async with sem:
        try:
            async with sess.head(
                b.url, allow_redirects=True, timeout=aiohttp.ClientTimeout(total=DEAD_CHECK_TIMEOUT)
            ) as r:
                # Many sites refuse HEAD or block bots on HEAD; fall back to a tiny GET
                if r.status == 405 or r.status >= 400:
                    async with sess.get(
                        b.url,
                        allow_redirects=True,
                        timeout=aiohttp.ClientTimeout(total=DEAD_CHECK_TIMEOUT),
                        headers={"Range": "bytes=0-1023"},
                    ) as g:
                        b.http_status = g.status
                        b.final_url = str(g.url)
                        b.dead = g.status in DEAD_STATUSES
                        return
                b.http_status = r.status
                b.final_url = str(r.url)
                b.dead = r.status in DEAD_STATUSES
        except (aiohttp.ClientError, asyncio.TimeoutError, UnicodeError):
            # Timeouts and connection errors are ambiguous — leave alive.
            b.dead = False
            b.http_status = None
        except Exception:
            b.dead = False
            b.http_status = None


async def dead_link_check(bookmarks: list[Bookmark]) -> None:
    sem = asyncio.Semaphore(DEAD_CHECK_CONCURRENCY)
    connector = aiohttp.TCPConnector(limit=DEAD_CHECK_CONCURRENCY * 2, ssl=False)
    headers = {"User-Agent": USER_AGENT}
    async with aiohttp.ClientSession(connector=connector, headers=headers) as sess:
        tasks = [_check_one(sess, sem, b) for b in bookmarks]
        for f in atqdm.as_completed(tasks, total=len(tasks), desc="Dead-link check"):
            await f


# ───────────────────────── LLM ─────────────────────────


def get_client() -> AsyncOpenAI:
    load_dotenv(PROJECT_DIR / ".env")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        sys.exit("ERROR: OPENAI_API_KEY missing — copy .env.example to .env and set your key.")
    return AsyncOpenAI(api_key=key)


# ── Pydantic schemas for Structured Outputs ──


class TaxonomyFolder(BaseModel):
    name: str = Field(description="Folder name, Title Case, no punctuation")
    description: str = Field(description="One-sentence description of what belongs here")
    examples: list[str] = Field(description="3-5 example bookmark titles from the sample")


class TaxonomyProposal(BaseModel):
    folders: list[TaxonomyFolder]


class ClassificationItem(BaseModel):
    idx: int
    folder: str
    subfolder: Optional[str] = Field(
        default=None,
        description="Pick from existing subfolders for this folder if listed; null otherwise.",
    )
    confidence: float = Field(ge=0, le=1)
    reason: str


class ClassificationBatch(BaseModel):
    items: list[ClassificationItem]


class DecisionRules(BaseModel):
    rules: list[str] = Field(
        description="5-10 short disambiguation rules of the form 'X-shaped items go in Folder, not OtherFolder'."
    )


class SubfolderAssignment(BaseModel):
    idx: int
    subfolder: str


class SubfolderSplit(BaseModel):
    subfolders: list[str] = Field(description="2-6 subfolder names")
    assignments: list[SubfolderAssignment] = Field(
        description="One entry per input item, assigning it to one of the subfolders above."
    )


# ── taxonomy proposal ──


async def propose_taxonomy(
    client: AsyncOpenAI, bookmarks: list[Bookmark]
) -> dict[str, Any]:
    # Stratified sample across original top-level folder
    by_top: dict[str, list[Bookmark]] = defaultdict(list)
    for b in bookmarks:
        top = b.original_path[0] if b.original_path else "(none)"
        by_top[top].append(b)
    sample: list[Bookmark] = []
    per_bucket = max(1, TAXONOMY_SAMPLE_SIZE // max(1, len(by_top)))
    for items in by_top.values():
        random.shuffle(items)
        sample.extend(items[:per_bucket])
    random.shuffle(sample)
    sample = sample[:TAXONOMY_SAMPLE_SIZE]

    listing = "\n".join(
        f"{i+1}. [{'/'.join(b.original_path) or '(none)'}] {b.title} — {b.norm_url}"
        for i, b in enumerate(sample)
    )

    sys_msg = (
        "You design folder taxonomies for personal bookmark libraries. "
        "Given a sample of one user's bookmarks, propose 8–15 FLAT top-level folders "
        "that together cover everything in the sample. Folders must be:\n"
        " - Title Case, short (1–3 words), no punctuation\n"
        " - Mutually exclusive — each bookmark fits exactly one folder\n"
        " - Distinct in scope; avoid near-synonyms\n"
        " - Practical (how a user actually browses), not abstract\n"
        "Always include a folder named 'Personal' for non-work/non-tech items "
        "(finance, health, food, travel, etc.) if such items exist in the sample. "
        "Do NOT include a 'Review' or 'Misc' folder — those are added automatically."
    )
    user_msg = (
        f"Sample of {len(sample)} bookmarks (format: [original_folder_path] title — url):\n\n"
        f"{listing}\n\nPropose the taxonomy."
    )

    resp = await client.beta.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        response_format=TaxonomyProposal,
        temperature=0,
    )
    proposal = resp.choices[0].message.parsed
    return proposal.model_dump()


# ── pass-1 classification ──


def _build_classify_system_prompt(taxonomy: dict[str, Any]) -> str:
    lines = ["Available folders (pick exactly one per bookmark):\n"]
    for f in taxonomy["folders"]:
        lines.append(f"- {f['name']}: {f['description']}")
    lines.append(
        "\nClassify each bookmark into one folder. Set confidence in [0,1]:\n"
        " - 0.9+ if clearly belongs (title or URL strongly indicates topic)\n"
        " - 0.6–0.9 if reasonably confident\n"
        " - <0.6 if ambiguous/unclear from title+URL alone\n"
        "Be decisive. Only use low confidence when you genuinely cannot tell."
    )
    return "\n".join(lines)


async def classify_batch(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    sys_prompt: str,
    items: list[tuple[int, Bookmark]],
    extra_context: dict[int, str] | None = None,
) -> list[ClassificationItem]:
    extra_context = extra_context or {}
    listing_parts = []
    for idx, b in items:
        ctx = extra_context.get(idx, "")
        ctx_str = f"\n   page snippet: {ctx[:500]}" if ctx else ""
        listing_parts.append(f"{idx}. {b.title}\n   url: {b.norm_url}{ctx_str}")
    user_msg = "Classify each bookmark:\n\n" + "\n\n".join(listing_parts)

    async with sem:
        for attempt in range(3):
            try:
                resp = await client.beta.chat.completions.parse(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    response_format=ClassificationBatch,
                    temperature=0,
                )
                return resp.choices[0].message.parsed.items
            except Exception as e:
                if attempt == 2:
                    print(f"  ! batch failed after retries: {e}", file=sys.stderr)
                    return []
                await asyncio.sleep(2 ** attempt)
    return []


async def classify_pass1(
    client: AsyncOpenAI,
    bookmarks: list[Bookmark],
    taxonomy: dict[str, Any],
    *,
    system_prompt: str | None = None,
    progress_desc: str = "Classify pass-1",
) -> None:
    sys_prompt = system_prompt or _build_classify_system_prompt(taxonomy)
    valid_folders = {f["name"] for f in taxonomy["folders"]}
    sem = asyncio.Semaphore(LLM_CONCURRENCY)
    indexed = list(enumerate(bookmarks))
    batches = [indexed[i : i + LLM_BATCH_SIZE] for i in range(0, len(indexed), LLM_BATCH_SIZE)]
    tasks = [classify_batch(client, sem, sys_prompt, batch) for batch in batches]
    results: list[list[ClassificationItem]] = []
    for f in atqdm.as_completed(tasks, total=len(tasks), desc=progress_desc):
        results.append(await f)
    for batch_result in results:
        for item in batch_result:
            if 0 <= item.idx < len(bookmarks):
                b = bookmarks[item.idx]
                b.folder = item.folder if item.folder in valid_folders else None
                b.subfolder = item.subfolder
                b.confidence = item.confidence
                b.reason = item.reason


# ── pass-2: fetch ambiguous pages, reclassify ──


_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_META_DESC_RE = re.compile(
    r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)', re.IGNORECASE
)
_OG_DESC_RE = re.compile(
    r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)', re.IGNORECASE
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_JINA_TITLE_RE = re.compile(r"^Title:\s*(.+)$", re.MULTILINE)
_JINA_BODY_RE = re.compile(r"Markdown Content:\s*(.+)", re.DOTALL)


async def _fetch_via_jina(
    sess: aiohttp.ClientSession, sem: asyncio.Semaphore, url: str, timeout: int = JINA_TIMEOUT
) -> tuple[int, str]:
    """Fetch via Jina Reader — handles JS-rendered, bot-protected, and login-walled pages.
    Returns (status, snippet) where snippet ≈ 'Title | first 1500 chars of clean markdown'."""
    headers = {"Accept": "text/plain"}
    if jina_key := os.getenv("JINA_API_KEY"):
        headers["Authorization"] = f"Bearer {jina_key}"
    async with sem:
        try:
            async with sess.get(
                JINA_READER_PREFIX + url,
                allow_redirects=True,
                timeout=aiohttp.ClientTimeout(total=timeout),
                headers=headers,
            ) as r:
                if r.status >= 400:
                    return -1, ""
                text = await r.text()
                title = ""
                if m := _JINA_TITLE_RE.search(text):
                    title = m.group(1).strip()
                body = text
                if m := _JINA_BODY_RE.search(text):
                    body = m.group(1).strip()
                body = re.sub(r"\s+", " ", body)[:1500]
                snippet = (title + " | " if title else "") + body
                return 0, snippet
        except Exception:
            return -1, ""


async def _fetch_one(
    sess: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    b: Bookmark,
    timeout: int = PAGE_FETCH_TIMEOUT,
    jina_sem: asyncio.Semaphore | None = None,
    use_jina: bool = True,
) -> tuple[int, str]:
    """Fetch a page snippet for classification context.

    Strategy:
      1. Direct GET — fast for normal pages, fails on bot-blocked/JS-only sites.
      2. If direct returns error or a snippet shorter than JINA_MIN_SNIPPET, fall back
         to Jina Reader (headless render → clean markdown). Disabled with use_jina=False.
    """
    direct_status, direct_snippet = -1, ""
    async with sem:
        try:
            async with sess.get(
                b.url,
                allow_redirects=True,
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as r:
                if r.status < 400:
                    raw = await r.content.read(PAGE_FETCH_MAX_BYTES)
                    try:
                        text = raw.decode("utf-8", errors="ignore")
                        parts: list[str] = []
                        if m := _TITLE_RE.search(text):
                            parts.append(html.unescape(m.group(1)).strip())
                        if m := _META_DESC_RE.search(text):
                            parts.append(html.unescape(m.group(1)).strip())
                        elif m := _OG_DESC_RE.search(text):
                            parts.append(html.unescape(m.group(1)).strip())
                        body = _TAG_STRIP_RE.sub(" ", text[:5000])
                        body = re.sub(r"\s+", " ", body).strip()[:500]
                        parts.append(body)
                        direct_status, direct_snippet = 0, " | ".join(p for p in parts if p)
                    except Exception:
                        pass
        except Exception:
            pass

    if direct_status == 0 and len(direct_snippet) >= JINA_MIN_SNIPPET:
        return direct_status, direct_snippet
    if not use_jina:
        return direct_status, direct_snippet
    # Fall back to Jina Reader for bot-blocked / JS-only / login-walled pages
    return await _fetch_via_jina(sess, jina_sem or sem, b.url)


async def classify_pass2(
    client: AsyncOpenAI,
    bookmarks: list[Bookmark],
    taxonomy: dict[str, Any],
    *,
    system_prompt: str | None = None,
    only_indices: list[int] | None = None,
    fetch_timeout: int = PAGE_FETCH_TIMEOUT,
) -> None:
    valid_folders = {f["name"] for f in taxonomy["folders"]}
    if only_indices is not None:
        ambiguous_idx = [
            i for i in only_indices
            if not bookmarks[i].dead and (
                bookmarks[i].confidence is None
                or bookmarks[i].confidence < LOW_CONFIDENCE
                or bookmarks[i].folder not in valid_folders
            )
        ]
    else:
        ambiguous_idx = [
            i
            for i, b in enumerate(bookmarks)
            if not b.dead and (b.confidence is None or b.confidence < LOW_CONFIDENCE or b.folder not in valid_folders)
        ]
    if not ambiguous_idx:
        return
    print(f"  pass-2: re-classifying {len(ambiguous_idx)} ambiguous items (fetching pages)")
    # Fetch pages
    sem_http = asyncio.Semaphore(PAGE_FETCH_CONCURRENCY)
    connector = aiohttp.TCPConnector(limit=PAGE_FETCH_CONCURRENCY * 2, ssl=False)
    headers = {"User-Agent": USER_AGENT}
    extra_context: dict[int, str] = {}
    jina_sem = asyncio.Semaphore(JINA_CONCURRENCY)
    async with aiohttp.ClientSession(connector=connector, headers=headers) as sess:
        tasks = [
            _fetch_one(sess, sem_http, bookmarks[i], timeout=fetch_timeout, jina_sem=jina_sem)
            for i in ambiguous_idx
        ]
        results = []
        for f in atqdm.as_completed(tasks, total=len(tasks), desc="Fetch pages"):
            results.append(await f)
        for i, (status, snippet) in zip(ambiguous_idx, results):
            if status == 0 and snippet:
                extra_context[i] = snippet

    # Reclassify with snippets
    sys_prompt = system_prompt or _build_classify_system_prompt(taxonomy)
    sem_llm = asyncio.Semaphore(LLM_CONCURRENCY)
    indexed = [(i, bookmarks[i]) for i in ambiguous_idx]
    batches = [indexed[i : i + LLM_BATCH_SIZE] for i in range(0, len(indexed), LLM_BATCH_SIZE)]
    tasks2 = [classify_batch(client, sem_llm, sys_prompt, b, extra_context) for b in batches]
    results2: list[list[ClassificationItem]] = []
    for f in atqdm.as_completed(tasks2, total=len(tasks2), desc="Classify pass-2"):
        results2.append(await f)
    for br in results2:
        for item in br:
            if 0 <= item.idx < len(bookmarks):
                b = bookmarks[item.idx]
                b.folder = item.folder if item.folder in valid_folders else None
                b.subfolder = item.subfolder
                b.confidence = item.confidence
                b.reason = item.reason
                b.pass2_used = True


# ── subfolder split ──


async def split_subfolders(
    client: AsyncOpenAI, bookmarks: list[Bookmark], taxonomy: dict[str, Any]
) -> None:
    by_folder: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(bookmarks):
        if b.folder and not b.dead and (b.confidence or 0) >= UNCLEAR_FLOOR:
            by_folder[b.folder].append(i)

    sem = asyncio.Semaphore(LLM_CONCURRENCY)

    async def split_one(folder: str, idxs: list[int]) -> None:
        listing = "\n".join(f"{i}. {bookmarks[i].title} — {bookmarks[i].norm_url}" for i in idxs)
        sys_prompt = (
            f"You are splitting a folder of {len(idxs)} bookmarks (folder: '{folder}') "
            f"into 2–6 short subfolders. Subfolder names must be Title Case, 1–3 words, "
            f"distinct in scope. Assign every bookmark to exactly one subfolder."
        )
        async with sem:
            try:
                resp = await client.beta.chat.completions.parse(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"Bookmarks:\n{listing}"},
                    ],
                    response_format=SubfolderSplit,
                    temperature=0,
                )
                parsed = resp.choices[0].message.parsed
                valid = set(parsed.subfolders)
                for a in parsed.assignments:
                    if a.subfolder in valid and 0 <= a.idx < len(bookmarks):
                        bookmarks[a.idx].subfolder = a.subfolder
            except Exception as e:
                print(f"  ! subfolder split failed for {folder}: {e}", file=sys.stderr)

    # Skip folders that have ALREADY been split (any item in folder has a subfolder).
    # Re-splitting overwrites correct assignments and can produce nonsensical subfolder names
    # when the folder's content has shifted. To explicitly re-split, clear subfolders first.
    already_split = {f for f, idxs in by_folder.items() if any(bookmarks[i].subfolder for i in idxs)}
    big = [
        (f, idxs) for f, idxs in by_folder.items()
        if len(idxs) > SUBFOLDER_THRESHOLD and f not in already_split
    ]
    if not big:
        return
    print(f"  splitting {len(big)} large folder(s) into subfolders (skipped {len(already_split)} already split)")
    tasks = [split_one(f, idxs) for f, idxs in big]
    for f in atqdm.as_completed(tasks, total=len(tasks), desc="Subfolder split"):
        await f


# ───────────────────────── output ─────────────────────────


def emit_html(bookmarks: list[Bookmark], taxonomy: dict[str, Any]) -> str:
    folder_order = [f["name"] for f in taxonomy["folders"]]

    grouped: dict[str, dict[str | None, list[Bookmark]]] = defaultdict(lambda: defaultdict(list))
    review_unclear: list[Bookmark] = []
    review_dead: list[Bookmark] = []

    for b in bookmarks:
        if b.dead:
            review_dead.append(b)
        elif not b.folder or b.folder not in folder_order or (b.confidence or 0) < UNCLEAR_FLOOR:
            review_unclear.append(b)
        else:
            grouped[b.folder][b.subfolder].append(b)

    def esc(s: str) -> str:
        return html.escape(s, quote=True)

    out = [
        "<!DOCTYPE NETSCAPE-Bookmark-file-1>",
        "<!-- This is an automatically generated file. -->",
        '<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">',
        "<TITLE>Bookmarks</TITLE>",
        "<H1>Bookmarks</H1>",
        "<DL><p>",
    ]

    def write_bookmark(b: Bookmark, indent: str) -> None:
        attrs = f' HREF="{esc(b.url)}"'
        if b.add_date:
            attrs += f' ADD_DATE="{b.add_date}"'
        out.append(f"{indent}<DT><A{attrs}>{esc(b.title)}</A>")

    def write_folder(name: str, items_by_sub: dict[str | None, list[Bookmark]], indent: str) -> None:
        out.append(f"{indent}<DT><H3>{esc(name)}</H3>")
        out.append(f"{indent}<DL><p>")
        flat = items_by_sub.get(None, [])
        subs = {k: v for k, v in items_by_sub.items() if k is not None}
        # Subfolders first, then flat bookmarks — matches how browsers display imports.
        for sub_name in sorted(subs.keys()):
            sub_items = sorted(subs[sub_name], key=lambda x: x.title.lower())
            out.append(f"{indent}    <DT><H3>{esc(sub_name)}</H3>")
            out.append(f"{indent}    <DL><p>")
            for b in sub_items:
                write_bookmark(b, indent + "        ")
            out.append(f"{indent}    </DL><p>")
        for b in sorted(flat, key=lambda x: x.title.lower()):
            write_bookmark(b, indent + "    ")
        out.append(f"{indent}</DL><p>")

    for fname in folder_order:
        if fname in grouped:
            write_folder(fname, grouped[fname], "    ")

    if review_unclear or review_dead:
        out.append('    <DT><H3>Review</H3>')
        out.append('    <DL><p>')
        if review_unclear:
            out.append('        <DT><H3>Unclear</H3>')
            out.append('        <DL><p>')
            for b in sorted(review_unclear, key=lambda x: x.title.lower()):
                write_bookmark(b, "            ")
            out.append('        </DL><p>')
        if review_dead:
            out.append('        <DT><H3>Dead</H3>')
            out.append('        <DL><p>')
            for b in sorted(review_dead, key=lambda x: x.title.lower()):
                write_bookmark(b, "            ")
            out.append('        </DL><p>')
        out.append('    </DL><p>')

    out.append("</DL><p>")
    return "\n".join(out) + "\n"


def emit_report(
    bookmarks: list[Bookmark],
    taxonomy: dict[str, Any],
    original_count: int,
    duped_count: int,
) -> str:
    folder_counts: dict[str, int] = defaultdict(int)
    dead_count = sum(1 for b in bookmarks if b.dead)
    pass2_count = sum(1 for b in bookmarks if b.pass2_used)
    unclear_count = 0
    for b in bookmarks:
        if b.dead:
            continue
        if not b.folder or (b.confidence or 0) < UNCLEAR_FLOOR:
            unclear_count += 1
            folder_counts["Review/Unclear"] += 1
        else:
            key = b.folder + (f"/{b.subfolder}" if b.subfolder else "")
            folder_counts[key] += 1
    folder_counts["Review/Dead"] = dead_count

    md = [
        "# Bookmark Organizer Report",
        "",
        "## Summary",
        f"- Original bookmarks: **{original_count}**",
        f"- After dedupe: **{len(bookmarks)}** (removed {duped_count} duplicates)",
        f"- Dead links: **{dead_count}**",
        f"- Required pass-2 (page fetch): **{pass2_count}**",
        f"- Unclear (low confidence): **{unclear_count}**",
        "",
        "## Folder counts",
        "| Folder | Count |",
        "| --- | ---: |",
    ]
    for k in sorted(folder_counts.keys(), key=lambda x: (-folder_counts[x], x)):
        md.append(f"| {k} | {folder_counts[k]} |")

    md += ["", "## Taxonomy", "| Folder | Description |", "| --- | --- |"]
    for f in taxonomy["folders"]:
        md.append(f"| **{f['name']}** | {f['description']} |")

    md += [
        "",
        "## All bookmarks",
        "| Title | URL | Old path | New folder | Conf | Dead | Pass2 |",
        "| --- | --- | --- | --- | ---: | :---: | :---: |",
    ]
    for b in sorted(bookmarks, key=lambda x: (x.folder or "ZZZ", x.subfolder or "", x.title.lower())):
        title = (b.title[:80] + "…") if len(b.title) > 80 else b.title
        title = title.replace("|", "\\|")
        url_disp = (b.url[:80] + "…") if len(b.url) > 80 else b.url
        url_disp = url_disp.replace("|", "\\|")
        old = "/".join(b.original_path).replace("|", "\\|") or "—"
        new = b.folder or "Review/Unclear"
        if b.subfolder:
            new += f"/{b.subfolder}"
        if b.dead:
            new = "Review/Dead"
        conf = f"{b.confidence:.2f}" if b.confidence is not None else "—"
        md.append(
            f"| {title} | <{url_disp}> | {old} | {new} | {conf} | {'✓' if b.dead else ''} | {'✓' if b.pass2_used else ''} |"
        )

    duped = [b for b in bookmarks if b.merged_count > 1]
    if duped:
        md += ["", f"## Dedup log ({len(duped)} groups merged)", "| Kept title | URL | Merged from |", "| --- | --- | --- |"]
        for b in duped:
            paths = "; ".join("/".join(p) or "(root)" for p in b.merged_paths)
            md.append(f"| {b.title.replace('|', '\\|')} | <{b.url}> | {paths.replace('|', '\\|')} (×{b.merged_count}) |")

    dead_list = [b for b in bookmarks if b.dead]
    if dead_list:
        md += ["", f"## Dead links ({len(dead_list)})", "| Title | URL | Status |", "| --- | --- | ---: |"]
        for b in sorted(dead_list, key=lambda x: x.title.lower()):
            md.append(f"| {b.title.replace('|', '\\|')} | <{b.url}> | {b.http_status if b.http_status is not None else 'TIMEOUT'} |")

    return "\n".join(md) + "\n"


# ───────────────────────── state cache ─────────────────────────


def hash_input(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_state(input_hash: str) -> dict | None:
    if not STATE_PATH.exists():
        return None
    try:
        st = json.loads(STATE_PATH.read_text())
    except Exception:
        return None
    if st.get("input_hash") != input_hash:
        return None
    return st


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, default=str, indent=2))


def bookmarks_to_state(bookmarks: list[Bookmark]) -> list[dict]:
    return [asdict(b) for b in bookmarks]


def bookmarks_from_state(rows: list[dict]) -> list[Bookmark]:
    out = []
    fields = {f.name for f in dataclasses.fields(Bookmark)}
    for r in rows:
        out.append(Bookmark(**{k: v for k, v in r.items() if k in fields}))
    return out


# ───────────────────────── library + locked taxonomy ─────────────────────────


def save_library(bookmarks: list[Bookmark]) -> None:
    payload = {
        "version": 1,
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "bookmark_count": len(bookmarks),
        "bookmarks": [asdict(b) for b in bookmarks],
    }
    LIBRARY_PATH.write_text(json.dumps(payload, indent=2, default=str))


def load_library() -> list[Bookmark] | None:
    if not LIBRARY_PATH.exists():
        return None
    try:
        payload = json.loads(LIBRARY_PATH.read_text())
    except Exception as e:
        sys.exit(f"ERROR: could not parse {LIBRARY_PATH}: {e}")
    return bookmarks_from_state(payload.get("bookmarks", []))


def save_taxonomy_locked(taxonomy: dict[str, Any], decision_rules: list[str]) -> None:
    payload = {
        "folders": taxonomy["folders"],
        "decision_rules": decision_rules,
        "locked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    TAXONOMY_LOCKED_PATH.write_text(json.dumps(payload, indent=2))


def load_taxonomy_locked() -> dict | None:
    if not TAXONOMY_LOCKED_PATH.exists():
        return None
    try:
        return json.loads(TAXONOMY_LOCKED_PATH.read_text())
    except Exception as e:
        sys.exit(f"ERROR: could not parse {TAXONOMY_LOCKED_PATH}: {e}")


# ───────────────────────── decision rules + glance ─────────────────────────


async def generate_decision_rules(
    client: AsyncOpenAI, taxonomy: dict[str, Any], bookmarks: list[Bookmark]
) -> list[str]:
    edge = sorted(
        [b for b in bookmarks if b.folder and b.confidence is not None and not b.dead],
        key=lambda b: b.confidence or 0,
    )[:30]
    if not edge:
        return []
    listing = "\n".join(f"- [{b.folder}] {b.title} — {b.norm_url}" for b in edge)
    folder_lines = "\n".join(f"- {f['name']}: {f['description']}" for f in taxonomy["folders"])
    sys_msg = (
        "You write disambiguation rules for a personal bookmark taxonomy. "
        "Given the folders and 30 borderline bookmarks (each with the folder it was assigned to), "
        "extract 5–10 SHORT decision rules that capture cross-folder ambiguities — "
        "e.g. 'AI-related X/Twitter threads → AI, not Social'. "
        "Each rule is one sentence. Use → to denote routing. "
        "Focus on patterns where wording could mislead a classifier."
    )
    user_msg = (
        f"Folders:\n{folder_lines}\n\nBorderline bookmarks:\n{listing}\n\nWrite the rules."
    )
    try:
        resp = await client.beta.chat.completions.parse(
            model=MODEL,
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            response_format=DecisionRules,
            temperature=0.2,
        )
        return resp.choices[0].message.parsed.rules
    except Exception as e:
        print(f"  ! decision-rules generation failed: {e}", file=sys.stderr)
        return []


def emit_glance(bookmarks: list[Bookmark], taxonomy: dict[str, Any]) -> str:
    folder_order = [f["name"] for f in taxonomy["folders"]]
    by_folder: dict[str, list[Bookmark]] = defaultdict(list)
    for b in bookmarks:
        if not b.dead and b.folder in folder_order and (b.confidence or 0) >= UNCLEAR_FLOOR:
            by_folder[b.folder].append(b)

    total_classified = sum(len(v) for v in by_folder.values())
    md = [
        "# Bookmark Library — Folder Glance",
        "",
        f"Generated: {dt.date.today().isoformat()}  •  {total_classified} bookmarks  •  {len(by_folder)} active folders",
        "",
        "## How to use",
        "Read each folder's description and examples. Place a new bookmark in the single best-matching folder.",
        "If the folder lists subfolders, also pick one of those listed (do not invent new ones).",
        "If nothing fits with reasonable confidence, route to **Review/Unclear**. Apply decision rules below to break ties.",
        "",
    ]

    rules = taxonomy.get("decision_rules") or []
    if rules:
        md.append("## Decision rules")
        for r in rules:
            md.append(f"- {r}")
        md.append("")

    md.append("## Folders")
    md.append("")

    for folder_def in taxonomy["folders"]:
        name = folder_def["name"]
        items = by_folder.get(name, [])
        if not items:
            continue
        md.append(f"### {name}  ({len(items)} items)")
        md.append(folder_def["description"])
        sub_counts: dict[str, int] = defaultdict(int)
        for b in items:
            if b.subfolder:
                sub_counts[b.subfolder] += 1
        if sub_counts:
            sub_str = ", ".join(
                f"{s} ({c})" for s, c in sorted(sub_counts.items(), key=lambda x: -x[1])
            )
            md.append(f"**Subfolders:** {sub_str}")
        # Sample 3-5 high-confidence, descriptive examples
        sorted_items = sorted(items, key=lambda b: -(b.confidence or 0))
        examples: list[Bookmark] = []
        seen: set[str] = set()
        for b in sorted_items:
            if len(b.title) < 15:
                continue
            key = b.title[:30].lower()
            if key in seen:
                continue
            seen.add(key)
            examples.append(b)
            if len(examples) >= 5:
                break
        if examples:
            md.append("**Examples:**")
            for b in examples:
                md.append(f"- {b.title}")
        md.append("")

    return "\n".join(md) + "\n"


def _build_classify_system_prompt_v2(glance_text: str) -> str:
    return (
        "You classify bookmarks into the folder taxonomy described below. "
        "Pick exactly one folder per bookmark. If the chosen folder lists subfolders, "
        "ALSO pick one of those listed subfolders (do not invent new ones). "
        "If no listed subfolder fits, leave subfolder null. "
        "Set confidence in [0,1]: 0.9+ for clearly-fits, 0.6–0.9 for likely, "
        "<0.6 for ambiguous. Be decisive.\n\n"
        + glance_text
    )


# ───────────────────────── single-URL helpers ─────────────────────────


async def fetch_title_and_snippet(url: str, use_jina: bool = True) -> tuple[str | None, str]:
    """Return (title_or_none, snippet) for a single URL.
    Tries direct GET first; falls back to Jina Reader if the page bot-blocks or returns nothing useful."""
    headers = {"User-Agent": USER_AGENT}
    connector = aiohttp.TCPConnector(ssl=False)
    title: str | None = None
    snippet = ""
    async with aiohttp.ClientSession(connector=connector, headers=headers) as sess:
        try:
            async with sess.get(
                url,
                allow_redirects=True,
                timeout=aiohttp.ClientTimeout(total=PAGE_FETCH_TIMEOUT),
            ) as r:
                if r.status < 400:
                    raw = await r.content.read(PAGE_FETCH_MAX_BYTES)
                    text = raw.decode("utf-8", errors="ignore")
                    if m := _TITLE_RE.search(text):
                        title = html.unescape(m.group(1)).strip()
                    parts: list[str] = []
                    if title:
                        parts.append(title)
                    if m := _META_DESC_RE.search(text):
                        parts.append(html.unescape(m.group(1)).strip())
                    elif m := _OG_DESC_RE.search(text):
                        parts.append(html.unescape(m.group(1)).strip())
                    body = _TAG_STRIP_RE.sub(" ", text[:5000])
                    body = re.sub(r"\s+", " ", body).strip()[:500]
                    parts.append(body)
                    snippet = " | ".join(p for p in parts if p)
        except Exception:
            pass

        if (snippet and len(snippet) >= JINA_MIN_SNIPPET) or not use_jina:
            return title, snippet

        # Fall back to Jina Reader
        sem = asyncio.Semaphore(1)
        status, jina_snippet = await _fetch_via_jina(sess, sem, url)
        if status == 0 and jina_snippet:
            if not title:
                if m := _JINA_TITLE_RE.search(jina_snippet):
                    title = m.group(1).strip()
                elif " | " in jina_snippet:
                    title = jina_snippet.split(" | ", 1)[0]
            return title, jina_snippet
        return title, snippet


async def classify_one(
    client: AsyncOpenAI,
    bookmark: Bookmark,
    taxonomy: dict[str, Any],
    glance_text: str,
    snippet: str = "",
) -> None:
    sys_prompt = _build_classify_system_prompt_v2(glance_text)
    extra_context = {0: snippet} if snippet else {}
    sem = asyncio.Semaphore(1)
    items = await classify_batch(client, sem, sys_prompt, [(0, bookmark)], extra_context)
    if not items:
        return
    item = items[0]
    valid = {f["name"] for f in taxonomy["folders"]}
    bookmark.folder = item.folder if item.folder in valid else None
    bookmark.subfolder = item.subfolder
    bookmark.confidence = item.confidence
    bookmark.reason = item.reason
    bookmark.pass2_used = bool(snippet)


# ───────────────────────── emit-all helper ─────────────────────────


def emit_all(bookmarks: list[Bookmark], taxonomy: dict[str, Any], original_count: int = 0, duped_count: int = 0) -> None:
    HTML_OUT.write_text(emit_html(bookmarks, taxonomy), encoding="utf-8")
    REPORT_OUT.write_text(
        emit_report(bookmarks, taxonomy, original_count or len(bookmarks), duped_count),
        encoding="utf-8",
    )
    GLANCE_OUT.write_text(emit_glance(bookmarks, taxonomy), encoding="utf-8")
    print(f"  wrote {HTML_OUT.name} ({HTML_OUT.stat().st_size // 1024} KB)")
    print(f"  wrote {REPORT_OUT.name} ({REPORT_OUT.stat().st_size // 1024} KB)")
    print(f"  wrote {GLANCE_OUT.name} ({GLANCE_OUT.stat().st_size // 1024} KB)")


# ───────────────────────── subcommands ─────────────────────────


async def cmd_bootstrap(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        sys.exit(f"ERROR: input file not found: {input_path}")

    if args.reset and STATE_PATH.exists():
        STATE_PATH.unlink()
        if TAXONOMY_PATH.exists():
            TAXONOMY_PATH.unlink()
        print("State reset.")

    input_hash = hash_input(input_path)
    state = load_state(input_hash) or {"input_hash": input_hash, "stage": "init"}

    # Stage 1+2: parse + dedupe
    if state["stage"] == "init":
        print(f"[1/8] Parsing {input_path.name}...")
        t0 = time.time()
        html_text = input_path.read_text(encoding="utf-8", errors="ignore")
        bookmarks = parse_bookmarks(html_text)
        print(f"  parsed {len(bookmarks)} bookmarks in {time.time()-t0:.2f}s")
        state["original_count"] = len(bookmarks)

        print("[2/8] Deduping (normalized URL)...")
        deduped = dedupe(bookmarks)
        print(f"  {len(bookmarks)} → {len(deduped)} (removed {len(bookmarks) - len(deduped)})")
        state["duped_count"] = len(bookmarks) - len(deduped)
        state["bookmarks"] = bookmarks_to_state(deduped)
        state["stage"] = "deduped"
        save_state(state)
    bookmarks = bookmarks_from_state(state["bookmarks"])

    # Stage 3: dead-link check
    if state["stage"] == "deduped":
        if args.no_dead_check:
            print("[3/8] Dead-link check SKIPPED (--no-dead-check)")
        else:
            print(f"[3/8] Dead-link check ({len(bookmarks)} URLs)...")
            await dead_link_check(bookmarks)
            dead = sum(1 for b in bookmarks if b.dead)
            print(f"  {dead} dead / {len(bookmarks) - dead} live")
        state["bookmarks"] = bookmarks_to_state(bookmarks)
        state["stage"] = "dead_checked"
        save_state(state)

    # Stage 4: taxonomy proposal
    if state["stage"] == "dead_checked" and not args.approve:
        print("[4/8] Proposing taxonomy via LLM...")
        client = get_client()
        taxonomy = await propose_taxonomy(client, bookmarks)
        TAXONOMY_PATH.write_text(json.dumps(taxonomy, indent=2))
        state["taxonomy"] = taxonomy
        state["stage"] = "taxonomy_proposed"
        save_state(state)
        print(f"\n  → wrote {TAXONOMY_PATH.name}")
        print("  → review/edit it, then re-run with: --approve\n")
        print("Proposed folders:")
        for f in taxonomy["folders"]:
            print(f"  • {f['name']}: {f['description']}")
        return 0

    # Re-load taxonomy from file (user may have edited)
    if TAXONOMY_PATH.exists():
        try:
            taxonomy = json.loads(TAXONOMY_PATH.read_text())
        except Exception as e:
            sys.exit(f"ERROR: could not parse {TAXONOMY_PATH}: {e}")
    else:
        taxonomy = state.get("taxonomy")
    if not taxonomy:
        sys.exit("ERROR: no taxonomy available. Re-run without --approve to generate.")

    if not args.approve:
        print(f"\nTaxonomy exists at {TAXONOMY_PATH.name}. Re-run with --approve to classify and emit.\n")
        return 0

    state["taxonomy"] = taxonomy

    # Stage 5: pass-1
    if state["stage"] in ("dead_checked", "taxonomy_proposed"):
        print(f"[5/8] Pass-1 classification ({len(bookmarks)} items)...")
        client = get_client()
        live = [b for b in bookmarks if not b.dead]
        await classify_pass1(client, live, taxonomy)
        state["bookmarks"] = bookmarks_to_state(bookmarks)
        state["stage"] = "pass1_done"
        save_state(state)

    # Stage 6: pass-2
    if state["stage"] == "pass1_done":
        print("[6/8] Pass-2 reclassification (low-confidence items)...")
        client = get_client()
        await classify_pass2(client, bookmarks, taxonomy)
        state["bookmarks"] = bookmarks_to_state(bookmarks)
        state["stage"] = "pass2_done"
        save_state(state)

    # Stage 7: subfolder split
    if state["stage"] == "pass2_done":
        print("[7/8] Subfolder split (folders > 30 items)...")
        client = get_client()
        await split_subfolders(client, bookmarks, taxonomy)
        state["bookmarks"] = bookmarks_to_state(bookmarks)
        state["stage"] = "split_done"
        save_state(state)

    # Stage 7.5: decision rules + lock taxonomy
    if state["stage"] == "split_done":
        print("[7.5/8] Generating decision rules + locking taxonomy...")
        client = get_client()
        rules = await generate_decision_rules(client, taxonomy, bookmarks)
        save_taxonomy_locked(taxonomy, rules)
        state["stage"] = "rules_done"
        state["decision_rules"] = rules
        save_state(state)
        print(f"  wrote {TAXONOMY_LOCKED_PATH.name} ({len(rules)} decision rules)")

    # Stage 8: emit + promote to library
    print("[8/8] Emitting outputs + writing canonical library...")
    if args.dry_run:
        unclear = sum(1 for b in bookmarks if not b.dead and (not b.folder or (b.confidence or 0) < UNCLEAR_FLOOR))
        dead = sum(1 for b in bookmarks if b.dead)
        print(f"  (dry-run) would emit {len(bookmarks)} bookmarks: {dead} dead, {unclear} unclear")
        return 0

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    for b in bookmarks:
        if b.added_at is None:
            b.added_at = now

    locked_taxonomy = load_taxonomy_locked() or taxonomy
    emit_all(bookmarks, locked_taxonomy, state.get("original_count", len(bookmarks)), state.get("duped_count", 0))
    save_library(bookmarks)
    print(f"  wrote {LIBRARY_PATH.name} ({len(bookmarks)} bookmarks)")

    state["stage"] = "done"
    save_state(state)
    print("\nDone. Import bookmarks_organized.html into your browser.")
    print(f"From now on: `merge <new_export.html>` or `add <url>` to grow the library.")
    return 0


async def cmd_merge(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        sys.exit(f"ERROR: input file not found: {input_path}")
    library = load_library()
    if library is None:
        sys.exit(f"ERROR: no library at {LIBRARY_PATH}. Run `bootstrap <html> --approve` first.")
    taxonomy = load_taxonomy_locked()
    if taxonomy is None:
        sys.exit(f"ERROR: no locked taxonomy at {TAXONOMY_LOCKED_PATH}. Run `bootstrap <html> --approve` first.")

    print(f"[1/5] Parsing {input_path.name}...")
    html_text = input_path.read_text(encoding="utf-8", errors="ignore")
    incoming = parse_bookmarks(html_text)
    print(f"  parsed {len(incoming)} incoming bookmarks")

    # Diff: drop URLs already in library
    library_norms = {b.norm_url for b in library}
    new_items = [b for b in incoming if b.norm_url not in library_norms]
    skipped = len(incoming) - len(new_items)
    print(f"  {len(new_items)} new, {skipped} already in library")
    if not new_items:
        print("Nothing new to merge.")
        return 0

    # Internal-dedupe new items
    new_items = dedupe(new_items)
    print(f"  internal dedupe → {len(new_items)} unique")

    # Mark source
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    for b in new_items:
        b.source = "merge"
        b.added_at = now

    # Stage 2: dead-check on new items
    if not args.no_dead_check:
        print(f"[2/5] Dead-link check ({len(new_items)} URLs)...")
        await dead_link_check(new_items)
        d = sum(1 for b in new_items if b.dead)
        print(f"  {d} dead / {len(new_items) - d} live")
    else:
        print("[2/5] Dead-link check SKIPPED")

    # Stage 3: classify pass-1 (using glance prompt)
    glance_text = emit_glance(library, taxonomy)
    sys_prompt = _build_classify_system_prompt_v2(glance_text)
    print(f"[3/5] Classify pass-1 (glance prompt)...")
    client = get_client()
    live = [b for b in new_items if not b.dead]
    await classify_pass1(client, live, taxonomy, system_prompt=sys_prompt, progress_desc="Classify (merge)")

    # Stage 4: pass-2 for low-confidence
    print("[4/5] Pass-2 for low-confidence items (fetch + reclassify)...")
    await classify_pass2(client, new_items, taxonomy, system_prompt=sys_prompt)

    # Subfolder rebalancing for receiving folders that crossed threshold
    combined = library + new_items
    by_folder: dict[str, list[Bookmark]] = defaultdict(list)
    for b in combined:
        if b.folder and not b.dead:
            by_folder[b.folder].append(b)
    folders_with_subs = {
        f for f, items in by_folder.items()
        if any(it.subfolder for it in items)
    }
    folders_needing_split = [
        (f, items) for f, items in by_folder.items()
        if f not in folders_with_subs and len(items) > SUBFOLDER_THRESHOLD
    ]
    if folders_needing_split:
        print(f"  {len(folders_needing_split)} folder(s) crossed subfolder threshold; splitting...")
        await split_subfolders(client, combined, taxonomy)

    # Stage 5: emit
    print("[5/5] Saving library + emitting outputs...")
    save_library(combined)
    emit_all(combined, taxonomy)

    new_unclear = sum(1 for b in new_items if not b.dead and (not b.folder or (b.confidence or 0) < UNCLEAR_FLOOR))
    new_dead = sum(1 for b in new_items if b.dead)
    print(f"\nMerged: +{len(new_items)} new ({new_dead} dead, {new_unclear} unclear). Library now: {len(combined)} bookmarks.")
    return 0


async def cmd_add(args: argparse.Namespace) -> int:
    library = load_library()
    if library is None:
        sys.exit(f"ERROR: no library at {LIBRARY_PATH}. Run `bootstrap <html> --approve` first.")
    taxonomy = load_taxonomy_locked()
    if taxonomy is None:
        sys.exit(f"ERROR: no locked taxonomy at {TAXONOMY_LOCKED_PATH}. Run `bootstrap <html> --approve` first.")

    norm = normalize_url(args.url)
    for b in library:
        if b.norm_url == norm:
            print(f"Already in library: {b.folder}{('/' + b.subfolder) if b.subfolder else ''}")
            print(f"  title: {b.title}")
            return 0

    title = args.title
    snippet = ""
    if not args.no_fetch:
        print("Fetching page...")
        fetched_title, snippet = await fetch_title_and_snippet(args.url)
        if not title:
            title = fetched_title

    if not title:
        title = args.url

    bookmark = Bookmark(
        url=args.url,
        title=title,
        original_path=[],
        norm_url=norm,
        source="add",
        added_at=dt.datetime.now(dt.timezone.utc).isoformat(),
    )

    print("Classifying...")
    glance_text = emit_glance(library, taxonomy)
    client = get_client()
    await classify_one(client, bookmark, taxonomy, glance_text, snippet)

    if not bookmark.folder or (bookmark.confidence or 0) < UNCLEAR_FLOOR:
        print(f"→ Review/Unclear  (confidence {bookmark.confidence or 0:.2f})")
        print(f"  reason: {bookmark.reason}")
    else:
        sub = f"/{bookmark.subfolder}" if bookmark.subfolder else ""
        print(f"→ {bookmark.folder}{sub}  (confidence {bookmark.confidence:.2f})")
        print(f"  reason: {bookmark.reason}")

    library.append(bookmark)
    save_library(library)
    emit_all(library, taxonomy)
    print(f"\nLibrary now: {len(library)} bookmarks.")
    return 0


async def cmd_rebuild(args: argparse.Namespace) -> int:
    library = load_library()
    if library is None:
        sys.exit(f"ERROR: no library at {LIBRARY_PATH}.")
    taxonomy = load_taxonomy_locked()
    if taxonomy is None:
        sys.exit(f"ERROR: no locked taxonomy at {TAXONOMY_LOCKED_PATH}.")
    print(f"Rebuilding outputs from {LIBRARY_PATH.name} ({len(library)} bookmarks)...")
    emit_all(library, taxonomy)
    return 0


async def cmd_classify_unclear(args: argparse.Namespace) -> int:
    """Re-classify any library items with folder=None or confidence < UNCLEAR_FLOOR.
    Pass-1 uses title+URL only; pass-2 fetches the page with a longer timeout (20s by default)."""
    library = load_library()
    if library is None:
        sys.exit(f"ERROR: no library at {LIBRARY_PATH}.")
    taxonomy = load_taxonomy_locked()
    if taxonomy is None:
        sys.exit(f"ERROR: no locked taxonomy at {TAXONOMY_LOCKED_PATH}.")

    valid_folders = {f["name"] for f in taxonomy["folders"]}
    unclear = [
        b for b in library
        if not b.dead and (
            not b.folder
            or b.folder not in valid_folders
            or (b.confidence or 0) < UNCLEAR_FLOOR
        )
    ]
    if not unclear:
        print("No unclear items in library.")
        return 0
    print(f"[1/3] {len(unclear)} unclear items to classify")

    # Glance prompt built from the already-classified portion of the library
    classified = [b for b in library if b not in unclear and not b.dead]
    glance_text = emit_glance(classified, taxonomy)
    sys_prompt = _build_classify_system_prompt_v2(glance_text)

    client = get_client()
    print("[2/3] Pass-1 classify (title + URL only)...")
    await classify_pass1(client, unclear, taxonomy, system_prompt=sys_prompt, progress_desc="Classify unclear")

    print(f"[3/3] Pass-2 page fetch for low-confidence (timeout {args.fetch_timeout}s)...")
    await classify_pass2(client, unclear, taxonomy, system_prompt=sys_prompt, fetch_timeout=args.fetch_timeout)

    # Stats
    resolved = sum(1 for b in unclear if b.folder in valid_folders and (b.confidence or 0) >= UNCLEAR_FLOOR)
    still_unclear = len(unclear) - resolved
    print(f"\nResolved: {resolved} of {len(unclear)} ({100*resolved/len(unclear):.0f}%). Still unclear: {still_unclear}.")

    # If any of these landed in a folder that already had subfolders, the LLM would have
    # used existing subfolders (per the glance-based prompt). For folders with no subfolders
    # that now cross threshold thanks to these additions, run a split.
    by_folder: dict[str, list[Bookmark]] = defaultdict(list)
    for b in library:
        if b.folder in valid_folders and not b.dead:
            by_folder[b.folder].append(b)
    folders_with_subs = {f for f, items in by_folder.items() if any(it.subfolder for it in items)}
    folders_needing_split = [
        (f, items) for f, items in by_folder.items()
        if f not in folders_with_subs and len(items) > SUBFOLDER_THRESHOLD
    ]
    if folders_needing_split:
        print(f"\n{len(folders_needing_split)} folder(s) crossed subfolder threshold; splitting...")
        await split_subfolders(client, library, taxonomy)

    print("\nSaving library + emitting outputs...")
    save_library(library)
    emit_all(library, taxonomy)
    return 0


async def cmd_recheck(args: argparse.Namespace) -> int:
    """Re-run dead-link checks against the entire library and rewrite outputs."""
    library = load_library()
    if library is None:
        sys.exit(f"ERROR: no library at {LIBRARY_PATH}.")
    taxonomy = load_taxonomy_locked()
    if taxonomy is None:
        sys.exit(f"ERROR: no locked taxonomy at {TAXONOMY_LOCKED_PATH}.")

    before_dead = sum(1 for b in library if b.dead)
    print(f"[1/2] Re-checking {len(library)} URLs (before: {before_dead} dead)...")

    # Reset all dead/status fields so the fresh check is authoritative
    for b in library:
        b.dead = False
        b.http_status = None
        b.final_url = None

    await dead_link_check(library)
    after_dead = sum(1 for b in library if b.dead)
    print(f"  after: {after_dead} dead ({before_dead - after_dead:+d})")

    print("[2/2] Saving library + emitting outputs...")
    save_library(library)
    emit_all(library, taxonomy)
    return 0


# ───────────────────────── main dispatcher ─────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description="Organize a bookmarks export.")
    sub = ap.add_subparsers(dest="cmd")

    bp = sub.add_parser("bootstrap", help="initial classification of a fresh export")
    bp.add_argument("input", help="path to bookmarks .html export")
    bp.add_argument("--approve", action="store_true", help="taxonomy is locked; classify + emit + write library")
    bp.add_argument("--no-dead-check", action="store_true", help="skip dead-link check")
    bp.add_argument("--dry-run", action="store_true", help="don't write outputs")
    bp.add_argument("--reset", action="store_true", help="wipe state cache and start over")

    mp = sub.add_parser("merge", help="merge a new export into the existing library")
    mp.add_argument("input", help="path to new bookmarks .html export")
    mp.add_argument("--no-dead-check", action="store_true", help="skip dead-link check on new items")

    ap_ = sub.add_parser("add", help="classify + add a single URL")
    ap_.add_argument("url", help="URL to add")
    ap_.add_argument("--title", help="optional title (otherwise fetched)")
    ap_.add_argument("--no-fetch", action="store_true", help="skip page fetch (uses title only)")

    sub.add_parser("rebuild", help="re-emit HTML/report/glance from library (no LLM, no network)")
    sub.add_parser("recheck", help="re-run dead-link checks across the entire library + re-emit")

    cup = sub.add_parser("classify-unclear", help="re-classify any library items in Review/Unclear")
    cup.add_argument("--fetch-timeout", type=int, default=20, help="page-fetch timeout for low-confidence items (default 20s)")

    # Backward-compat: bare `organize.py <path-to-html> [--approve ...]` → bootstrap
    raw = sys.argv[1:]
    known = {"bootstrap", "merge", "add", "rebuild", "recheck", "classify-unclear", "-h", "--help"}
    if raw and raw[0] not in known and not raw[0].startswith("-"):
        raw = ["bootstrap", *raw]
    args = ap.parse_args(raw)

    if args.cmd == "bootstrap":
        return asyncio.run(cmd_bootstrap(args))
    if args.cmd == "merge":
        return asyncio.run(cmd_merge(args))
    if args.cmd == "add":
        return asyncio.run(cmd_add(args))
    if args.cmd == "rebuild":
        return asyncio.run(cmd_rebuild(args))
    if args.cmd == "recheck":
        return asyncio.run(cmd_recheck(args))
    if args.cmd == "classify-unclear":
        return asyncio.run(cmd_classify_unclear(args))

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
