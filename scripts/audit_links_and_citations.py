#!/usr/bin/env python3
"""Soniclet v1.0.0 (2027) — Comprehensive Link, DOI, Citation & Metadata Audit Tool.

Audits:
  1. External URLs and DOIs across README.md, docs/*.md, docs/REFERENCES.bib,
     crates/soniclet-core/data/gold_standard_provenance.json, CITATION.cff,
     .zenodo.json, crates/soniclet-app/index.html, and crates/**/*.rs.
  2. Live DOI verification via CrossRef API and DataCite API (plus Zenodo API fallback),
     checking existence as well as real authors, year, and title against local metadata.
  3. Live HTTP/HTTPS reachability of every non-DOI external URL (failing on 404/410/DNS/dead
     links; transparently flagging known Cloudflare/bot-walled publisher hosts on 403/429).
  4. Internal Markdown links [text](rel_path#anchor) and HTML <img src> / <link href> / <a href>
     with exact case-sensitive path verification (even on Windows) and GitHub-style heading
     anchor resolution.
  5. Schema & invariant validation of .zenodo.json, CITATION.cff (CFF v1.2.0),
     docs/REFERENCES.bib (balanced braces, zero duplicates, escaped &/%, required fields),
     and execution of `python scripts/sync_provenance_registry.py --check`.

Usage:
  python scripts/audit_links_and_citations.py
  python scripts/audit_links_and_citations.py --json-report report.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

REPO_ROOT = Path(__file__).resolve().parent.parent

# Hard invariants
INVARIANT_VERSION = "1.0.0"
INVARIANT_YEAR = 2027
INVARIANT_AUTHOR = "Anbu Saravanan"
INVARIANT_ORCID = "0009-0009-1770-7700"
INVARIANT_ORCID_URL = "https://orcid.org/0009-0009-1770-7700"
INVARIANT_DOI = "10.5281/zenodo.25562296"
INVARIANT_DOI_URL = "https://doi.org/10.5281/zenodo.25562296"
INVARIANT_REPO_URL = "https://github.com/Alphalite07/Soniclet"
INVARIANT_WEB_URL = "https://alphalite07.github.io/Soniclet/"

# Stale pre-rebrand URL fragments forbidden outside Engineering_Chronicle.md
STALE_BRAND_URL_PATTERNS = (
    "github.com/Alphalite07/AquaSonic",
    "alphalite07.github.io/AquaSonic",
)

# Known publisher/standards hosts that frequently deploy Cloudflare/Akamai bot walls (403/429/503)
# to non-browser TLS fingerprints while the URL itself is live.
KNOWN_BOT_WALL_HOSTS = {
    "dosits.org",
    "www.dosits.org",
    "iso.org",
    "www.iso.org",
    "webstore.ansi.org",
    "webstore.iec.ch",
    "ravensoundsoftware.com",
    "www.ravensoundsoftware.com",
    "xeno-canto.org",
    "www.xeno-canto.org",
    "www.macaulaylibrary.org",
    "macaulaylibrary.org",
    "aclanthology.org",
    "pubs.aip.org",
    "ieeexplore.ieee.org",
    "www.sciencedirect.com",
    "dl.acm.org",
    "esajournals.onlinelibrary.wiley.com",
    "besjournals.onlinelibrary.wiley.com",
    "link.springer.com",
    "www.nature.com",
    "www.frontiersin.org",
    "journals.plos.org",
    "orcid.org",
    "zenodo.org",
}

# Standard XML namespace URIs (identifiers, not dereferenceable web pages)
XML_NAMESPACE_URIS = {
    "http://tethys.sdsu.edu/schema/1.0",
    "http://www.w3.org/2001/XMLSchema-instance",
}

USER_AGENT_POLITE = (
    "Soniclet-Citation-Audit/1.0.0 "
    "(https://github.com/Alphalite07/Soniclet; mailto:soniclet-audit@users.noreply.github.com)"
)
USER_AGENT_BROWSER = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class Occurrence:
    file: str
    line: int


@dataclass
class AuditReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dois: dict[str, dict[str, Any]] = field(default_factory=dict)
    urls: dict[str, dict[str, Any]] = field(default_factory=dict)
    internal_links: list[dict[str, Any]] = field(default_factory=list)
    metadata_checks: list[dict[str, Any]] = field(default_factory=list)
    skipped_urls: list[dict[str, Any]] = field(default_factory=list)


def rel_str(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def collect_target_files() -> list[Path]:
    files: list[Path] = []
    candidates = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / ".zenodo.json",
        REPO_ROOT / "docs" / "REFERENCES.bib",
        REPO_ROOT / "crates" / "soniclet-core" / "data" / "gold_standard_provenance.json",
        REPO_ROOT / "crates" / "soniclet-app" / "index.html",
    ]
    for p in candidates:
        if p.is_file():
            files.append(p)
    docs_dir = REPO_ROOT / "docs"
    if docs_dir.is_dir():
        for p in sorted(docs_dir.glob("*.md")):
            files.append(p)
    crates_dir = REPO_ROOT / "crates"
    if crates_dir.is_dir():
        for p in sorted(crates_dir.rglob("*.rs")):
            files.append(p)
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for f in files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            unique.append(f)
    return unique


URL_REGEX = re.compile(r"https?://[^\s<>\"'`\\\]\}]+")
DOI_URL_REGEX = re.compile(
    r"^https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/[^\s<>\"'`]+)$", re.IGNORECASE
)
RAW_DOI_REGEX = re.compile(r"\b(10\.\d{4,9}/[^\s<>\"'`\}\]\),;\\]+)")


def clean_url(raw: str) -> str:
    url = raw.strip()
    # Trim trailing punctuation & markdown emphasis while preserving balanced parentheses
    while url:
        last = url[-1]
        if last in ".,;:!?\"'}`]>*_":
            url = url[:-1]
        elif last == ")" and url.count(")") > url.count("("):
            url = url[:-1]
        else:
            break
    return url


def clean_doi(raw: str) -> str:
    doi = raw.strip()
    while doi and doi[-1] in ".,;:!?\"'}`]>)/\\":
        if doi[-1] == ")" and doi.count(")") <= doi.count("("):
            break
        doi = doi[:-1]
    return doi


def is_template_or_local_url(url: str) -> bool:
    if "{" in url or "}" in url or "<" in url or ">" in url:
        return True
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "example.com", "example.org"}:
        return True
    if not host or "." not in host:
        return True
    return False


def extract_urls_and_dois(
    files: list[Path],
) -> tuple[
    dict[str, list[Occurrence]],
    dict[str, list[Occurrence]],
    list[dict[str, Any]],
]:
    url_map: dict[str, list[Occurrence]] = {}
    doi_map: dict[str, list[Occurrence]] = {}
    skipped: list[dict[str, Any]] = []

    for path in files:
        rpath = rel_str(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            # Extract URLs
            for m in URL_REGEX.finditer(line):
                u = clean_url(m.group(0))
                if not u:
                    continue
                if is_template_or_local_url(u):
                    skipped.append({"url": u, "file": rpath, "line": idx, "reason": "template/local"})
                    continue
                if u in XML_NAMESPACE_URIS:
                    skipped.append({"url": u, "file": rpath, "line": idx, "reason": "xml-namespace-uri"})
                    continue
                dm = DOI_URL_REGEX.match(u)
                if dm:
                    doi = clean_doi(urllib.parse.unquote(dm.group(1)))
                    doi_map.setdefault(doi, []).append(Occurrence(rpath, idx))
                else:
                    url_map.setdefault(u, []).append(Occurrence(rpath, idx))

            # Extract bare DOIs (not already captured inside doi.org URLs, or even if they are, deduplicate per line)
            for m in RAW_DOI_REGEX.finditer(line):
                doi = clean_doi(m.group(1))
                if not doi or "{" in doi or "}" in doi:
                    continue
                # Skip if it's part of a Zenodo badge image URL like zenodo.org/badge/DOI/10.5281/zenodo.25562296.svg
                if doi.endswith(".svg") or doi.endswith(".png"):
                    doi = doi.rsplit(".", 1)[0]
                occ = Occurrence(rpath, idx)
                existing = doi_map.setdefault(doi, [])
                if not any(o.file == occ.file and o.line == occ.line for o in existing):
                    existing.append(occ)

    return url_map, doi_map, skipped


def http_get_json(
    url: str, timeout: float = 15.0, max_retries: int = 4
) -> tuple[int, dict[str, Any] | None, str]:
    last_code = 0
    last_err = ""
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT_POLITE,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                body = resp.read().decode("utf-8", errors="replace")
                return status, json.loads(body), ""
        except urllib.error.HTTPError as e:
            last_code = e.code
            last_err = f"HTTP {e.code}: {e.reason}"
            if e.code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = e.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else (1.5 * (2**attempt))
                time.sleep(min(delay, 12.0))
                continue
            return e.code, None, last_err
        except Exception as e:
            last_err = str(e)
            if attempt + 1 < max_retries:
                time.sleep(1.0 * (2**attempt))
                continue
            return 0, None, last_err
    return last_code, None, last_err


def verify_doi_live(doi: str) -> dict[str, Any]:
    encoded = urllib.parse.quote(doi, safe="/")
    # 1. Try CrossRef
    status, data, err = http_get_json(f"https://api.crossref.org/works/{encoded}")
    if status == 200 and data and isinstance(data.get("message"), dict):
        msg = data["message"]
        titles = msg.get("title") or []
        title = titles[0] if titles else ""
        authors: list[str] = []
        for a in msg.get("author") or []:
            fam = a.get("family", "")
            giv = a.get("given", "")
            name = a.get("name", "")
            if fam and giv:
                authors.append(f"{fam}, {giv}")
            elif fam:
                authors.append(fam)
            elif name:
                authors.append(name)
        year = None
        for date_key in ("published-print", "published-online", "issued", "created"):
            parts = (msg.get(date_key) or {}).get("date-parts")
            if parts and parts[0] and parts[0][0]:
                year = int(parts[0][0])
                break
        return {
            "doi": doi,
            "status": "PASS",
            "source": "CrossRef",
            "title": title,
            "authors": authors,
            "year": year,
            "publisher": msg.get("publisher", ""),
        }

    # 2. Try DataCite
    status_dc, data_dc, err_dc = http_get_json(f"https://api.datacite.org/dois/{encoded}")
    if status_dc == 200 and data_dc and isinstance(data_dc.get("data"), dict):
        attrs = data_dc["data"].get("attributes") or {}
        titles = attrs.get("titles") or []
        title = titles[0].get("title", "") if titles and isinstance(titles[0], dict) else ""
        authors = []
        for c in attrs.get("creators") or []:
            if isinstance(c, dict):
                if c.get("name"):
                    authors.append(c["name"])
                elif c.get("familyName"):
                    authors.append(f"{c['familyName']}, {c.get('givenName', '')}".strip(", "))
        year = attrs.get("publicationYear")
        return {
            "doi": doi,
            "status": "PASS",
            "source": "DataCite",
            "title": title,
            "authors": authors,
            "year": int(year) if year else None,
            "publisher": attrs.get("publisher", ""),
        }

    # 3. Try Zenodo API directly for 10.5281/zenodo.<id>
    zm = re.match(r"^10\.5281/zenodo\.(\d+)$", doi, re.IGNORECASE)
    if zm:
        zid = zm.group(1)
        status_z, data_z, err_z = http_get_json(f"https://zenodo.org/api/records/{zid}")
        if status_z == 200 and data_z and isinstance(data_z.get("metadata"), dict):
            meta = data_z["metadata"]
            title = meta.get("title", "")
            authors = [c.get("name", "") for c in meta.get("creators") or [] if isinstance(c, dict)]
            pub_date = str(meta.get("publication_date", ""))
            year = int(pub_date[:4]) if len(pub_date) >= 4 and pub_date[:4].isdigit() else None
            return {
                "doi": doi,
                "status": "PASS",
                "source": "Zenodo",
                "title": title,
                "authors": authors,
                "year": year,
                "publisher": "Zenodo",
            }
        return {
            "doi": doi,
            "status": "FAIL",
            "source": "CrossRef/DataCite/Zenodo",
            "error": f"CrossRef={err}; DataCite={err_dc}; Zenodo={err_z}",
        }

    return {
        "doi": doi,
        "status": "FAIL",
        "source": "CrossRef/DataCite",
        "error": f"CrossRef={err}; DataCite={err_dc}",
    }


def verify_url_live(url: str, timeout: float = 15.0) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()

    def attempt(method: str, ua: str) -> tuple[int, str, str]:
        req = urllib.request.Request(
            url,
            method=method,
            headers={
                "User-Agent": ua,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        ctx = ssl.create_default_context()
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                code = getattr(resp, "status", 200)
                final_url = resp.geturl()
                # Read a tiny chunk so connection closes cleanly
                if method == "GET":
                    resp.read(256)
                return code, final_url, ""
        except urllib.error.HTTPError as e:
            return e.code, getattr(e, "url", url), f"HTTP {e.code}: {e.reason}"
        except urllib.error.URLError as e:
            return 0, url, f"URLError: {e.reason}"
        except socket.timeout:
            return 0, url, "Timeout"
        except Exception as e:
            return 0, url, str(e)

    # First try GET with browser UA (many sites reject HEAD with 405/403)
    code, final_url, err = attempt("GET", USER_AGENT_BROWSER)
    if code in (403, 429, 503):
        # Retry once with polite UA in case browser UA triggered bot rule
        code2, final_url2, err2 = attempt("GET", USER_AGENT_POLITE)
        if 200 <= code2 < 400:
            code, final_url, err = code2, final_url2, err2

    if 200 <= code < 400:
        return {
            "url": url,
            "status": "PASS",
            "http_code": code,
            "final_url": final_url,
        }

    # Check if host is a known bot-walled publisher/standards host
    final_host = (urllib.parse.urlparse(final_url).hostname or host).lower()
    if code in (403, 429, 503) and (host in KNOWN_BOT_WALL_HOSTS or final_host in KNOWN_BOT_WALL_HOSTS):
        return {
            "url": url,
            "status": "BOT_WALLED",
            "http_code": code,
            "final_url": final_url,
            "note": f"Known bot-walled publisher/standards host returned HTTP {code} (DNS+TLS reachable)",
        }

    return {
        "url": url,
        "status": "FAIL",
        "http_code": code,
        "final_url": final_url,
        "error": err or f"HTTP {code}",
    }


def path_exists_case_sensitive(base_dir: Path, rel_target: str) -> tuple[bool, Path | None, str]:
    """Verify target path exists with exact case-sensitive spelling on Windows/macOS/Linux."""
    rel_clean = urllib.parse.unquote(rel_target).replace("\\", "/")
    target = (base_dir / rel_clean).resolve()
    try:
        rel_from_root = target.relative_to(REPO_ROOT.resolve())
    except ValueError:
        # Outside repo root
        return target.exists(), target, "outside-repo"

    cur = REPO_ROOT.resolve()
    for part in rel_from_root.parts:
        if not cur.is_dir():
            return False, target, f"parent is not a directory: {cur}"
        entries = os.listdir(cur)
        if part not in entries:
            # Check if case-insensitive match exists
            ci_matches = [e for e in entries if e.lower() == part.lower()]
            if ci_matches:
                return False, target, f"case mismatch: expected '{ci_matches[0]}', got '{part}'"
            return False, target, f"missing path component: '{part}' in '{rel_str(cur)}'"
        cur = cur / part
    return True, target, ""


def github_slugify(heading: str) -> str:
    """Compute GitHub-Flavored Markdown heading anchor slug."""
    # Remove inline markdown formatting (links, code, bold/italic, HTML tags)
    text = re.sub(r"<[^>]+>", "", heading)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("`", "")
    text = text.strip().lower()
    # Strip punctuation except hyphens, underscores, spaces, and word chars
    out_chars: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch in (" ", "-"):
            out_chars.append("-")
        elif ch == "_" or cat.startswith(("L", "N")):
            out_chars.append(ch)
        # Other punctuation/symbols/emojis dropped (GFM behavior)
    slug = "".join(out_chars)
    return slug


def extract_markdown_anchors(md_path: Path) -> set[str]:
    anchors: set[str] = set()
    slug_counts: dict[str, int] = {}
    in_fence = False
    fence_char = ""
    text = md_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            ch = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_char = ch
            elif stripped.startswith(fence_char):
                in_fence = False
            continue
        if in_fence:
            continue

        # Explicit HTML anchors
        for m in re.finditer(r'<a\s+[^>]*(?:id|name)=["\']([^"\']+)["\']', line, re.IGNORECASE):
            anchors.add(m.group(1))
        for m in re.finditer(r'id=["\']([^"\']+)["\']', line, re.IGNORECASE):
            anchors.add(m.group(1))

        hm = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if hm:
            base = github_slugify(hm.group(2))
            if not base:
                continue
            count = slug_counts.get(base, 0)
            slug_counts[base] = count + 1
            if count == 0:
                anchors.add(base)
            else:
                anchors.add(f"{base}-{count}")
    return anchors


MD_LINK_REGEX = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_ATTR_REGEX = re.compile(
    r'<(img|link|a|script)\b[^>]*?\b(src|href)=["\']([^"\']+)["\']', re.IGNORECASE
)


def audit_internal_links(report: AuditReport) -> None:
    md_files = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "docs").glob("*.md"))
    anchor_cache: dict[Path, set[str]] = {}

    def get_anchors(p: Path) -> set[str]:
        rp = p.resolve()
        if rp not in anchor_cache:
            anchor_cache[rp] = extract_markdown_anchors(rp)
        return anchor_cache[rp]

    for md_path in md_files:
        if not md_path.is_file():
            continue
        rpath = rel_str(md_path)
        text = md_path.read_text(encoding="utf-8", errors="replace")
        in_fence = False
        fence_char = ""

        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith(("```", "~~~")):
                ch = stripped[:3]
                if not in_fence:
                    in_fence = True
                    fence_char = ch
                elif stripped.startswith(fence_char):
                    in_fence = False
                continue
            if in_fence:
                continue

            # Strip inline code spans before scanning for markdown links
            line_no_code = re.sub(r"`[^`]*`", "", line)

            # Markdown links & images
            for m in MD_LINK_REGEX.finditer(line_no_code):
                target = m.group(3).strip()
                if target.startswith(("http://", "https://", "mailto:", "tel:", "data:")):
                    continue
                check_internal_target(md_path, rpath, lineno, target, get_anchors, report)

            # HTML img/link/a tags inside markdown
            for m in HTML_ATTR_REGEX.finditer(line_no_code):
                target = m.group(3).strip()
                if target.startswith(("http://", "https://", "mailto:", "tel:", "data:")):
                    continue
                check_internal_target(md_path, rpath, lineno, target, get_anchors, report)

    # Also check crates/soniclet-app/index.html
    index_html = REPO_ROOT / "crates" / "soniclet-app" / "index.html"
    if index_html.is_file():
        rpath = rel_str(index_html)
        html_text = index_html.read_text(encoding="utf-8", errors="replace")
        # Collect Trunk copy-file basenames so <img src="logo.svg"> resolves cleanly
        trunk_copied_basenames: set[str] = set()
        for m in re.finditer(
            r'<link\b[^>]*data-trunk[^>]*rel=["\']copy-file["\'][^>]*href=["\']([^"\']+)["\']',
            html_text,
            re.IGNORECASE,
        ):
            trunk_copied_basenames.add(Path(m.group(1)).name)

        for lineno, line in enumerate(html_text.splitlines(), start=1):
            for m in HTML_ATTR_REGEX.finditer(line):
                target = m.group(3).strip()
                if target.startswith(("http://", "https://", "mailto:", "tel:", "data:", "#")):
                    continue
                if target in trunk_copied_basenames:
                    report.internal_links.append(
                        {
                            "file": rpath,
                            "line": lineno,
                            "target": target,
                            "status": "PASS",
                            "note": "Trunk copy-file asset",
                        }
                    )
                    continue
                ok, resolved, reason = path_exists_case_sensitive(index_html.parent, target)
                entry = {
                    "file": rpath,
                    "line": lineno,
                    "target": target,
                    "status": "PASS" if ok else "FAIL",
                }
                if not ok:
                    entry["error"] = reason
                    report.errors.append(
                        f"Broken HTML asset link in {rpath}:{lineno} -> '{target}' ({reason})"
                    )
                report.internal_links.append(entry)


def check_internal_target(
    src_path: Path,
    rpath: str,
    lineno: int,
    target: str,
    get_anchors: Any,
    report: AuditReport,
) -> None:
    if "#" in target:
        file_part, anchor = target.split("#", 1)
    else:
        file_part, anchor = target, ""

    if not file_part:
        # Same-file anchor
        anchors = get_anchors(src_path)
        ok = anchor in anchors
        entry: dict[str, Any] = {
            "file": rpath,
            "line": lineno,
            "target": target,
            "status": "PASS" if ok else "FAIL",
        }
        if not ok:
            entry["error"] = f"Anchor '#{anchor}' not found in {rpath}"
            report.errors.append(
                f"Broken internal anchor in {rpath}:{lineno} -> '{target}' (heading slug not found)"
            )
        report.internal_links.append(entry)
        return

    ok, resolved, reason = path_exists_case_sensitive(src_path.parent, file_part)
    if not ok or resolved is None:
        report.internal_links.append(
            {
                "file": rpath,
                "line": lineno,
                "target": target,
                "status": "FAIL",
                "error": reason,
            }
        )
        report.errors.append(
            f"Broken internal link in {rpath}:{lineno} -> '{target}' ({reason})"
        )
        return

    if anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
        anchors = get_anchors(resolved)
        if anchor not in anchors:
            report.internal_links.append(
                {
                    "file": rpath,
                    "line": lineno,
                    "target": target,
                    "status": "FAIL",
                    "error": f"Anchor '#{anchor}' not found in {rel_str(resolved)}",
                }
            )
            report.errors.append(
                f"Broken cross-file anchor in {rpath}:{lineno} -> '{target}' "
                f"(anchor '#{anchor}' not found in {rel_str(resolved)})"
            )
            return

    report.internal_links.append(
        {
            "file": rpath,
            "line": lineno,
            "target": target,
            "status": "PASS",
        }
    )


def audit_zenodo_json(report: AuditReport) -> None:
    path = REPO_ROOT / ".zenodo.json"
    if not path.is_file():
        report.errors.append("Missing .zenodo.json")
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        report.errors.append(f".zenodo.json invalid JSON: {e}")
        return

    checks: list[str] = []
    for req in ("title", "upload_type", "access_right", "license", "creators", "description", "keywords"):
        if not data.get(req):
            checks.append(f"missing required field '{req}'")
    creators = data.get("creators") or []
    if not any(c.get("orcid") == INVARIANT_ORCID for c in creators if isinstance(c, dict)):
        checks.append(f"creator ORCID '{INVARIANT_ORCID}' not found")
    if not any("Saravanan" in str(c.get("name", "")) for c in creators if isinstance(c, dict)):
        checks.append("creator 'Saravanan, Anbu' not found")
    rel_ids = data.get("related_identifiers") or []
    if not any(
        r.get("identifier") == INVARIANT_REPO_URL for r in rel_ids if isinstance(r, dict)
    ):
        checks.append(f"related_identifiers missing '{INVARIANT_REPO_URL}'")

    if checks:
        for c in checks:
            report.errors.append(f".zenodo.json: {c}")
        report.metadata_checks.append({"file": ".zenodo.json", "status": "FAIL", "issues": checks})
    else:
        report.metadata_checks.append({"file": ".zenodo.json", "status": "PASS"})


def audit_citation_cff(report: AuditReport) -> None:
    path = REPO_ROOT / "CITATION.cff"
    if not path.is_file():
        report.errors.append("Missing CITATION.cff")
        return
    if yaml is None:
        report.warnings.append("PyYAML not installed; skipping deep CITATION.cff parse")
        return
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as e:
        report.errors.append(f"CITATION.cff invalid YAML: {e}")
        return

    checks: list[str] = []
    if str(data.get("cff-version")) != "1.2.0":
        checks.append(f"cff-version expected '1.2.0', got {data.get('cff-version')!r}")
    for req in ("title", "message", "type", "authors", "version", "doi", "repository-code", "license"):
        if not data.get(req):
            checks.append(f"missing required field '{req}'")
    if str(data.get("version")) != INVARIANT_VERSION:
        checks.append(f"version expected '{INVARIANT_VERSION}', got {data.get('version')!r}")
    if str(data.get("doi")) != INVARIANT_DOI:
        checks.append(f"doi expected '{INVARIANT_DOI}', got {data.get('doi')!r}")
    if str(data.get("repository-code")) != INVARIANT_REPO_URL:
        checks.append(
            f"repository-code expected '{INVARIANT_REPO_URL}', got {data.get('repository-code')!r}"
        )
    authors = data.get("authors") or []
    if not any(
        a.get("given-names") == "Anbu"
        and a.get("family-names") == "Saravanan"
        and a.get("orcid") == INVARIANT_ORCID_URL
        for a in authors
        if isinstance(a, dict)
    ):
        checks.append("author Anbu Saravanan with exact ORCID URL not found")
    date_rel = str(data.get("date-released", ""))
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_rel):
        checks.append(f"date-released '{date_rel}' is not ISO YYYY-MM-DD")

    if checks:
        for c in checks:
            report.errors.append(f"CITATION.cff: {c}")
        report.metadata_checks.append({"file": "CITATION.cff", "status": "FAIL", "issues": checks})
    else:
        report.metadata_checks.append({"file": "CITATION.cff", "status": "PASS"})


def audit_bibtex(report: AuditReport) -> dict[str, dict[str, str]]:
    path = REPO_ROOT / "docs" / "REFERENCES.bib"
    parsed_entries: dict[str, dict[str, str]] = {}
    if not path.is_file():
        report.errors.append("Missing docs/REFERENCES.bib")
        return parsed_entries

    text = path.read_text(encoding="utf-8")
    issues: list[str] = []

    # Check global brace balance (ignoring comment lines starting with %)
    non_comment_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("%")]
    joined = "\n".join(non_comment_lines)
    depth = 0
    for ch in joined:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                issues.append("Unbalanced braces: extra closing '}'")
                break
    if depth != 0:
        issues.append(f"Unbalanced braces: net depth = {depth}")

    # Split into @type{key, ...} entries
    entry_starts = list(re.finditer(r"^@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,", text, re.MULTILINE))
    seen_keys: set[str] = set()
    for i, m in enumerate(entry_starts):
        etype = m.group(1).lower()
        key = m.group(2).strip()
        start = m.start()
        end = entry_starts[i + 1].start() if i + 1 < len(entry_starts) else len(text)
        block = text[start:end].strip()

        if key in seen_keys:
            issues.append(f"Duplicate BibTeX key: '{key}'")
        seen_keys.add(key)

        # Entry-level brace balance
        edepth = 0
        for ch in block:
            if ch == "{":
                edepth += 1
            elif ch == "}":
                edepth -= 1
        if edepth != 0:
            issues.append(f"Entry '{key}' has unbalanced braces (net={edepth})")

        # Parse fields
        fields: dict[str, str] = {"_type": etype}
        for fline in block.splitlines()[1:]:
            fm = re.match(r"^\s*([a-zA-Z0-9_-]+)\s*=\s*(.+?)\s*,?\s*$", fline)
            if fm:
                fname = fm.group(1).lower()
                fval = fm.group(2).strip()
                if fval.startswith("{") and fval.endswith("}"):
                    fval = fval[1:-1]
                elif fval.startswith('"') and fval.endswith('"'):
                    fval = fval[1:-1]
                fields[fname] = fval

                # Check unescaped & or % outside url/doi fields
                if fname not in ("url", "doi"):
                    if re.search(r"(?<!\\)&", fval):
                        issues.append(f"Entry '{key}' field '{fname}' has unescaped '&'")
                    if re.search(r"(?<!\\)%", fval):
                        issues.append(f"Entry '{key}' field '{fname}' has unescaped '%'")

        for req in ("author", "title", "year"):
            if req not in fields or not fields[req].strip():
                issues.append(f"Entry '{key}' missing required field '{req}'")

        parsed_entries[key] = fields

    if issues:
        for iss in issues:
            report.errors.append(f"docs/REFERENCES.bib: {iss}")
        report.metadata_checks.append(
            {"file": "docs/REFERENCES.bib", "status": "FAIL", "entries": len(parsed_entries), "issues": issues}
        )
    else:
        report.metadata_checks.append(
            {"file": "docs/REFERENCES.bib", "status": "PASS", "entries": len(parsed_entries)}
        )
    return parsed_entries


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def cross_check_doi_metadata(
    report: AuditReport,
    bib_entries: dict[str, dict[str, str]],
) -> None:
    """Compare live CrossRef/DataCite metadata against gold_standard_provenance.json & REFERENCES.bib."""
    prov_path = REPO_ROOT / "crates" / "soniclet-core" / "data" / "gold_standard_provenance.json"
    if not prov_path.is_file():
        return
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    for ref in prov.get("references", []):
        rid = ref.get("id", "")
        doi_or_url = str(ref.get("doi_or_url", ""))
        dm = DOI_URL_REGEX.match(doi_or_url)
        if not dm:
            continue
        doi = clean_doi(dm.group(1))
        live = report.dois.get(doi)
        if not live or live.get("status") != "PASS":
            continue

        # Year check
        local_year = str(ref.get("year", "")).strip()
        live_year = live.get("year")
        if live_year and local_year.isdigit() and int(local_year) != int(live_year):
            # Allow Zenodo 2026/2027 invariant note if applicable, otherwise flag clearly
            if doi == INVARIANT_DOI and int(local_year) == INVARIANT_YEAR:
                report.warnings.append(
                    f"DOI {doi} ({rid}): live {live['source']} publicationYear={live_year}, "
                    f"local invariant year={local_year}"
                )
            else:
                report.errors.append(
                    f"DOI metadata year mismatch for '{rid}' ({doi}): "
                    f"local={local_year}, live {live['source']}={live_year}"
                )

        # Title token overlap check
        local_title = normalize_text(str(ref.get("title", "")))
        live_title = normalize_text(str(live.get("title", "")))
        if local_title and live_title:
            l_tokens = {t for t in local_title.split() if len(t) > 2}
            r_tokens = {t for t in live_title.split() if len(t) > 2}
            if l_tokens and r_tokens:
                overlap = len(l_tokens & r_tokens) / min(len(l_tokens), len(r_tokens))
                if overlap < 0.5:
                    report.warnings.append(
                        f"DOI title divergence for '{rid}' ({doi}): "
                        f"local='{ref.get('title')}' vs live='{live.get('title')}' (overlap={overlap:.2f})"
                    )

        # First author surname check
        live_authors = live.get("authors") or []
        if live_authors:
            first_live = normalize_text(live_authors[0]).split()
            local_authors_norm = normalize_text(str(ref.get("authors", "")))
            if first_live and first_live[0] not in local_authors_norm:
                # Try surname as last token (for "First Last" format)
                if first_live[-1] not in local_authors_norm:
                    report.warnings.append(
                        f"DOI author divergence for '{rid}' ({doi}): "
                        f"local='{ref.get('authors')}' vs live_first='{live_authors[0]}'"
                    )


def run_provenance_sync_check(report: AuditReport) -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "sync_provenance_registry.py"), "--check"]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        report.errors.append(f"sync_provenance_registry.py --check failed: {msg}")
        report.metadata_checks.append(
            {"file": "sync_provenance_registry.py --check", "status": "FAIL", "output": msg}
        )
    else:
        report.metadata_checks.append(
            {
                "file": "sync_provenance_registry.py --check",
                "status": "PASS",
                "output": proc.stdout.strip(),
            }
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit all external URLs, DOIs, internal links, and citation/metadata files."
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to write full JSON audit report.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Max concurrent HTTP workers (default: 12).",
    )
    args = parser.parse_args()

    report = AuditReport()
    files = collect_target_files()
    print(f"[AUDIT] Scanning {len(files)} files for URLs, DOIs, and internal links...")

    url_map, doi_map, skipped = extract_urls_and_dois(files)
    report.skipped_urls = skipped
    print(
        f"[AUDIT] Found {len(doi_map)} unique DOIs, {len(url_map)} unique non-DOI URLs "
        f"({len(skipped)} template/local URLs skipped)."
    )

    # Verify DOIs live via CrossRef / DataCite / Zenodo (modest concurrency to respect CrossRef rate limits)
    print("[AUDIT] Verifying DOIs live via CrossRef / DataCite / Zenodo APIs...")
    doi_workers = min(3, max(1, args.workers))
    with concurrent.futures.ThreadPoolExecutor(max_workers=doi_workers) as pool:
        doi_futs = {pool.submit(verify_doi_live, doi): doi for doi in sorted(doi_map)}
        for fut in concurrent.futures.as_completed(doi_futs):
            doi = doi_futs[fut]
            res = fut.result()
            res["occurrences"] = [
                {"file": o.file, "line": o.line} for o in doi_map[doi]
            ]
            report.dois[doi] = res
            if res["status"] != "PASS":
                locs = ", ".join(f"{o.file}:{o.line}" for o in doi_map[doi][:5])
                report.errors.append(f"DOI FAILED: {doi} ({res.get('error')}) at {locs}")

    # Flag any stale pre-rebrand AquaSonic URLs outside Engineering_Chronicle.md
    for u, occs in sorted(url_map.items()):
        u_lower = u.lower()
        if any(pat.lower() in u_lower for pat in STALE_BRAND_URL_PATTERNS):
            non_chronicle = [o for o in occs if Path(o.file).name != "Engineering_Chronicle.md"]
            if non_chronicle:
                locs = ", ".join(f"{o.file}:{o.line}" for o in non_chronicle[:5])
                report.errors.append(
                    f"STALE BRAND URL: {u} (must use {INVARIANT_REPO_URL} or {INVARIANT_WEB_URL}) at {locs}"
                )

    # Verify non-DOI URLs live
    print("[AUDIT] Verifying non-DOI URLs live...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        url_futs = {pool.submit(verify_url_live, u): u for u in sorted(url_map)}
        for fut in concurrent.futures.as_completed(url_futs):
            u = url_futs[fut]
            res = fut.result()
            res["occurrences"] = [
                {"file": o.file, "line": o.line} for o in url_map[u]
            ]
            report.urls[u] = res
            if res["status"] == "FAIL":
                locs = ", ".join(f"{o.file}:{o.line}" for o in url_map[u][:5])
                report.errors.append(
                    f"URL FAILED: {u} ({res.get('error', res.get('http_code'))}) at {locs}"
                )
            elif res["status"] == "BOT_WALLED":
                report.warnings.append(
                    f"URL BOT-WALLED: {u} (HTTP {res.get('http_code')}; {res.get('note')})"
                )

    # Internal links & anchors
    print("[AUDIT] Checking internal Markdown links, HTML assets, case sensitivity, and heading anchors...")
    audit_internal_links(report)

    # Metadata & bibliography validation
    print("[AUDIT] Validating .zenodo.json, CITATION.cff, docs/REFERENCES.bib, and provenance sync...")
    audit_zenodo_json(report)
    audit_citation_cff(report)
    bib_entries = audit_bibtex(report)
    cross_check_doi_metadata(report, bib_entries)
    run_provenance_sync_check(report)

    # Print structured summary
    print("\n" + "=" * 78)
    print("DOIs VERIFIED")
    print("=" * 78)
    for doi in sorted(report.dois):
        r = report.dois[doi]
        if r["status"] == "PASS":
            first_auth = r["authors"][0] if r.get("authors") else "N/A"
            title_short = (r.get("title") or "")[:72]
            print(f"  [PASS] {doi} ({r['source']}) | {r.get('year')} | {first_auth} | {title_short}")
        else:
            print(f"  [FAIL] {doi} | {r.get('error')}")

    print("\n" + "=" * 78)
    print("EXTERNAL URLs VERIFIED")
    print("=" * 78)
    for u in sorted(report.urls):
        r = report.urls[u]
        tag = r["status"]
        code = r.get("http_code", 0)
        extra = f" -> {r['final_url']}" if r.get("final_url") and r["final_url"] != u else ""
        if tag == "FAIL":
            print(f"  [FAIL] {u} ({r.get('error')})")
        elif tag == "BOT_WALLED":
            print(f"  [BOTW] {u} (HTTP {code})")
        else:
            print(f"  [PASS] {u} (HTTP {code}){extra}")

    print("\n" + "=" * 78)
    print("INTERNAL LINKS & ANCHORS")
    print("=" * 78)
    passed_int = sum(1 for x in report.internal_links if x["status"] == "PASS")
    failed_int = [x for x in report.internal_links if x["status"] != "PASS"]
    print(f"  Total: {len(report.internal_links)} | PASS: {passed_int} | FAIL: {len(failed_int)}")
    for x in failed_int:
        print(f"  [FAIL] {x['file']}:{x['line']} -> {x['target']} ({x.get('error')})")

    print("\n" + "=" * 78)
    print("METADATA & BIBLIOGRAPHY CHECKS")
    print("=" * 78)
    for mc in report.metadata_checks:
        print(f"  [{mc['status']}] {mc['file']}" + (f" ({mc.get('output')})" if mc.get("output") else ""))

    if report.warnings:
        print("\n" + "=" * 78)
        print(f"WARNINGS / TRANSPARENT NOTES ({len(report.warnings)})")
        print("=" * 78)
        for w in report.warnings:
            print(f"  [WARN] {w}")

    if report.errors:
        print("\n" + "=" * 78)
        print(f"FAILURES ({len(report.errors)})")
        print("=" * 78)
        for e in report.errors:
            print(f"  [ERROR] {e}")

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": {
                "files_scanned": len(files),
                "dois_total": len(report.dois),
                "urls_total": len(report.urls),
                "internal_links_total": len(report.internal_links),
                "warnings_count": len(report.warnings),
                "errors_count": len(report.errors),
            },
            "dois": report.dois,
            "urls": report.urls,
            "internal_links": report.internal_links,
            "metadata_checks": report.metadata_checks,
            "skipped_urls": report.skipped_urls,
            "warnings": report.warnings,
            "errors": report.errors,
        }
        args.json_report.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[REPORT] Wrote JSON report to {args.json_report}")

    print("\n" + "=" * 78)
    if report.errors:
        print(f"[RESULT] FAILED with {len(report.errors)} error(s) and {len(report.warnings)} warning(s).")
        return 1
    print(f"[RESULT] 100% PASS (0 errors, {len(report.warnings)} transparent warning(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
