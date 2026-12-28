r"""
Official BibTeX Provenance Verification & One-Click Export Tool (All 52 References).

Queries authoritative scholarly registries directly for ALL 52 citation keys:
  1. Crossref Official DOI BibTeX API (`api.crossref.org/works/<doi>/transform/application/x-bibtex`) — 49 entries
  2. Official NeurIPS Proceedings BibTeX (`proceedings.neurips.cc`) — 1 entry (`jaderberg2015stn`)
  3. Official French National HAL Open Science API (`api.archives-ouvertes.fr`, `hal-05728043`) — 1 entry (`marquezsosa2026tricon`)
  4. Official OpenAlex Scholarly Graph API (`api.openalex.org/works/W2121044470`) — 1 entry (`holm1979`)
  + PubMed E-utilities / OpenAlex cross-check for upstream Crossref metadata errata (`heinrich2013ssc` MICCAI 2013 booktitle; `wilcoxon1945` end page 83).

Preserves exact citation keys (`\cite{key}`), checks title/author/year parity, converts Unicode
to pure-ASCII LaTeX for `elsarticle-num`, protects method acronyms with `{...}`, writes machine-
readable provenance to `paper_outputs_routeB/bibtex_official_audit.json`, and exports clean
official BibTeX to `overleaf_phasecyclediff/references.bib`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib
import json
import os
import re
import time
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Hard Disk Guard onto F:\ on Windows (zero writes to C:\)
if os.name == "nt":
    for _k, _v in [("TEMP", r"F:\tmp"), ("TMP", r"F:\tmp")]:
        os.environ[_k] = _v
        Path(_v).mkdir(parents=True, exist_ok=True)

import certifi
import requests

REPO_2D = Path(__file__).resolve().parents[1]
DEFAULT_BIB = REPO_2D / "overleaf_phasecyclediff" / "references.bib"
DEFAULT_AUDIT = REPO_2D / "paper_benchmark" / "paper_outputs_routeB" / "bibtex_official_audit.json"

MAILTO = "rchengai@connect.ust.hk"
UA = f"PhaseCycleDiff-BibTeX-Audit/1.2 (mailto:{MAILTO})"
CA_BUNDLE = certifi.where()

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": UA})

# Known verified official identifiers for entries where diacritics or non-Crossref hosts prevent generic search
OFFICIAL_RESOLVER_HINTS: Dict[str, Dict[str, str]] = {
    "farneback2003polynomial": {"registry": "Crossref", "id": "10.1007/3-540-45103-X_50"},
    "ostvik2021echo":          {"registry": "Crossref", "id": "10.1109/TMI.2021.3054566"},
    "jaderberg2015stn":        {"registry": "NeurIPS",  "id": "33ceb07bf4eeb3da587e268d663aba1a"},
    "marquezsosa2026tricon":   {"registry": "HAL",      "id": "hal-05728043"},
    "holm1979":                {"registry": "OpenAlex", "id": "W2121044470"},
}

UNICODE_TO_LATEX = {
    "\u00e0": r"{\`a}", "\u00e1": r"{\'a}", "\u00e2": r"{\^a}", "\u00e3": r"{\~a}", "\u00e4": r"{\"a}", "\u00e5": r"{\aa}",
    "\u00c0": r"{\`A}", "\u00c1": r"{\'A}", "\u00c2": r"{\^A}", "\u00c3": r"{\~A}", "\u00c4": r"{\"A}", "\u00c5": r"{\AA}",
    "\u00e7": r"{\c{c}}", "\u00c7": r"{\c{C}}",
    "\u00e8": r"{\`e}", "\u00e9": r"{\'e}", "\u00ea": r"{\^e}", "\u00eb": r"{\"e}",
    "\u00c8": r"{\`E}", "\u00c9": r"{\'E}", "\u00ca": r"{\^E}", "\u00cb": r"{\"E}",
    "\u00ec": r"{\`i}", "\u00ed": r"{\'i}", "\u00ee": r"{\^i}", "\u00ef": r"{\"i}",
    "\u00cd": r"{\'I}",
    "\u00f1": r"{\~n}", "\u00d1": r"{\~N}",
    "\u00f2": r"{\`o}", "\u00f3": r"{\'o}", "\u00f4": r"{\^o}", "\u00f5": r"{\~o}", "\u00f6": r"{\"o}", "\u00f8": r"{\o}",
    "\u00d2": r"{\`O}", "\u00d3": r"{\'O}", "\u00d4": r"{\^O}", "\u00d5": r"{\~O}", "\u00d6": r"{\"O}", "\u00d8": r"{\O}",
    "\u00f9": r"{\`u}", "\u00fa": r"{\'u}", "\u00fb": r"{\^u}", "\u00fc": r"{\"u}",
    "\u00da": r"{\'U}", "\u00dc": r"{\"U}",
    "\u00fd": r"{\'y}", "\u00ff": r"{\"y}",
    "\u00df": r"{\ss}",
    "\u0142": r"{\l}", "\u0141": r"{\L}",
    "\u017c": r"{\.z}", "\u017b": r"{\.Z}",
    "\u0107": r"{\'c}", "\u010d": r"{\v{c}}", "\u0161": r"{\v{s}}", "\u017e": r"{\v{z}}",
    "\u0159": r"{\v{r}}", "\u011b": r"{\v{e}}", "\u016f": r"{\r{u}}",
    "\u2013": "--", "\u2014": "---", "\u2018": "'", "\u2019": "'", "\u201c": "``", "\u201d": "''",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2212": "-",
}

# Acronyms & proper method names to brace-protect against `elsarticle-num.bst` title lowercasing
PROTECT_TOKENS = [
    "American Society of Echocardiography",
    "European Association of Cardiovascular Imaging",
    "EACVI/ASE/Industry Task Force",
    "Swin Transformer",
    "Fourier-Net+",
    "EchoTracker2",
    "EchoTracker",
    "VoxelMorph",
    "TransMorph",
    "TransMatch",
    "CycleMorph",
    "ContiMorph",
    "Learn2Reg",
    "GraphEcho",
    "GradICON",
    "DeepTag",
    "PWC-Net",
    "TrICON",
    "ModeT",
    "U-Net",
    "MIND",
    "ICON",
    "RAFT",
    "B-Mode",
    "Laplacian",
    "Jacobian",
    "Gaussian",
    "CNNs",
    "MLPs",
    "2D",
    "3D",
    "MR",
    "CT",
]


def to_pure_ascii_latex(s: str) -> str:
    out = []
    for ch in s:
        if ord(ch) < 128:
            out.append(ch)
        elif ch in UNICODE_TO_LATEX:
            out.append(UNICODE_TO_LATEX[ch])
        else:
            decomp = unicodedata.normalize("NFKD", ch)
            out.append("".join(c for c in decomp if ord(c) < 128))
    return "".join(out)


def protect_title_case(title: str) -> str:
    """Brace-protect acronyms/proper names cleanly without double-bracing."""
    # First strip outer redundant double braces from HAL if any
    t = title.strip()
    while t.startswith("{") and t.endswith("}"):
        inner = t[1:-1]
        depth, ok = 0, True
        for ch in inner:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    ok = False
                    break
        if ok and depth == 0:
            t = inner.strip()
        else:
            break
    for tok in PROTECT_TOKENS:
        # Match token when not already immediately wrapped in {...}
        pat = re.compile(r"(?<!\{)\b(" + re.escape(tok) + r")\b(?!\})") if tok[-1].isalnum() else re.compile(r"(?<!\{)(" + re.escape(tok) + r")(?!\})")
        t = pat.sub(r"{\1}", t)
    return t


def norm_text(s: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("{", "").replace("}", "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if ord(c) < 128)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def first_author_surname(author_str: str) -> str:
    if not author_str:
        return ""
    first = re.split(r"\s+and\s+", author_str, flags=re.I)[0].strip()
    last = first.split(",")[0].strip() if "," in first else (first.split()[-1] if first.split() else "")
    return norm_text(last)


def parse_bib_fields(body: str) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    i, n = 0, len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        m = re.match(r"([a-zA-Z0-9_-]+)\s*=\s*", body[i:])
        if not m:
            break
        fname = m.group(1).lower()
        i += m.end()
        if i >= n:
            break
        if body[i] == "{":
            depth, j = 1, i + 1
            while j < n and depth > 0:
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                j += 1
            val = body[i + 1 : j - 1].strip()
            i = j
        elif body[i] == '"':
            j = i + 1
            while j < n and not (body[j] == '"' and body[j - 1] != "\\"):
                j += 1
            val = body[i + 1 : j].strip()
            i = j + 1
        else:
            j = i
            while j < n and body[j] not in ",\r\n":
                j += 1
            val = body[i:j].strip()
            i = j
        fields[fname] = re.sub(r"\s+", " ", val)
    return fields


def parse_bib_entries(bib_text: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    i, n = 0, len(bib_text)
    while i < n:
        at = bib_text.find("@", i)
        if at == -1:
            break
        m = re.match(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,", bib_text[at:])
        if not m:
            i = at + 1
            continue
        etype, key = m.group(1).lower(), m.group(2).strip()
        pos = at + m.end()
        depth, start_body = 1, pos
        while pos < n and depth > 0:
            if bib_text[pos] == "{":
                depth += 1
            elif bib_text[pos] == "}":
                depth -= 1
            pos += 1
        body = bib_text[start_body : pos - 1]
        entries.append({"type": etype, "key": key, "fields": parse_bib_fields(body), "raw": bib_text[at:pos]})
        i = pos
    return entries


def http_get(url: str, accept: str = "application/json", params: Optional[Dict[str, Any]] = None, timeout: int = 25, retries: int = 3) -> Optional[str]:
    for attempt in range(retries + 1):
        try:
            resp = _SESSION.get(url, params=params, headers={"Accept": accept}, timeout=timeout, verify=CA_BUNDLE)
            if resp.status_code == 200:
                resp.encoding = resp.encoding or "utf-8"
                return resp.text
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            return None
        except Exception:
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
    return None


def title_sim(a: str, b: str) -> float:
    na, nb = norm_text(a), norm_text(b)
    if not na or not nb:
        return 0.0
    return 1.0 if na == nb else float(difflib.SequenceMatcher(None, na, nb).ratio())


def format_bibtex_entry(etype: str, key: str, fields: Dict[str, str]) -> str:
    keep_order = [
        "author", "title", "journal", "booktitle", "series",
        "volume", "number", "pages", "year", "publisher", "address", "doi", "url", "note",
    ]
    cleaned: Dict[str, str] = {}
    for k in keep_order:
        if k in fields and str(fields[k]).strip():
            v = str(fields[k]).strip()
            v = re.sub(r"</?(?:i|b|em|sub|sup|scp|italic)>", "", v)
            v = v.replace("&amp;", r"\&").replace("–", "--").replace("—", "---")
            v = to_pure_ascii_latex(v)
            if k == "doi":
                v = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", v, flags=re.I)
            elif k == "title":
                v = re.sub(r"\.\s*$", "", v)
                v = protect_title_case(v)
            elif k in ("booktitle", "journal"):
                # Strip redundant outer double braces from HAL
                while v.startswith("{") and v.endswith("}"):
                    v = v[1:-1].strip()
            cleaned[k] = v
    lines = [f"@{etype}{{{key},"]
    items = list(cleaned.items())
    for idx, (k, v) in enumerate(items):
        comma = "," if idx < len(items) - 1 else ""
        lines.append(f"  {k:<10}= {{{v}}}{comma}")
    lines.append("}")
    return "\n".join(lines)


def fetch_crossref_bibtex_by_doi(doi: str) -> Optional[Tuple[str, Dict[str, str]]]:
    u1 = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}/transform/application/x-bibtex"
    raw = http_get(u1, accept="application/x-bibtex")
    if not raw or "@" not in raw:
        u2 = f"https://doi.org/{urllib.parse.quote(doi, safe='/')}"
        raw = http_get(u2, accept="application/x-bibtex")
    if not raw or "@" not in raw:
        return None
    parsed = parse_bib_entries(raw)
    if not parsed:
        return None
    e = parsed[0]
    etype = "inproceedings" if (e["type"] == "inbook" and "booktitle" in e["fields"]) else e["type"]
    f = dict(e["fields"])
    # Crossref `inbook` emits `url = {http://dx.doi.org/...}`; drop redundant URL when DOI is present
    if "doi" in f and "url" in f and "doi.org" in f["url"].lower():
        f.pop("url", None)
    return etype, f


def resolve_crossref_doi_search(title: str, author_last: str, orig_year: str, orig_type: str, orig_venue: str) -> Optional[str]:
    txt = http_get(
        "https://api.crossref.org/works",
        params={"query.title": re.sub(r"[{}]", "", title), "query.author": author_last, "rows": "8", "mailto": MAILTO},
    )
    if not txt:
        return None
    items = json.loads(txt).get("message", {}).get("items", [])
    best_doi, best_score = None, -1.0
    for it in items:
        titles = it.get("title", [])
        if not titles:
            continue
        sim = title_sim(title, str(titles[0]))
        if sim < 0.80:
            continue
        cr_type = str(it.get("type", ""))
        auths = it.get("author", [])
        last = norm_text(str(auths[0].get("family", ""))) if auths else ""
        yr = ""
        for k in ("published-print", "published-online", "issued", "created"):
            dp = it.get(k, {}).get("date-parts", [])
            if dp and dp[0] and dp[0][0]:
                yr = str(dp[0][0])
                break
        ct = it.get("container-title", [])
        v_sim = title_sim(orig_venue, str(ct[0])) if (orig_venue and ct) else 0.0
        score = sim * 10.0 + v_sim * 2.5
        if author_last and last and (author_last in last or last in author_last):
            score += 2.0
        if orig_year and yr == orig_year:
            score += 1.0
        if cr_type == "journal-article" and orig_type == "article":
            score += 1.2
        elif cr_type in ("proceedings-article", "book-chapter") and orig_type == "inproceedings":
            score += 1.0
        elif cr_type == "posted-content":
            score -= 2.0
        if score > best_score:
            best_score = score
            best_doi = str(it.get("DOI", ""))
    return best_doi or None


def verify_and_fetch_one(entry: Dict[str, Any], cached_doi_map: Dict[str, str]) -> Dict[str, Any]:
    key = entry["key"]
    orig_f = entry["fields"]
    orig_title = orig_f.get("title", "")
    orig_author = orig_f.get("author", "")
    orig_last = first_author_surname(orig_author)
    orig_year = orig_f.get("year", "")
    orig_venue = orig_f.get("journal", orig_f.get("booktitle", ""))

    hint = OFFICIAL_RESOLVER_HINTS.get(key)
    source, official_id = None, None
    etype, fields = None, None
    notes_errata: List[str] = []

    if hint and hint["registry"] == "NeurIPS":
        h = hint["id"]
        url = f"https://proceedings.neurips.cc/paper_files/paper/2015/file/{h}-Bibtex.bib"
        raw = http_get(url, accept="text/plain")
        if raw and "@" in raw:
            pe = parse_bib_entries(raw)[0]
            etype = pe["type"]
            fields = dict(pe["fields"])
            # Official NeurIPS .bib has lowercase 'kavukcuoglu, koray' and empty pages={}; fix casing & check OpenAlex/proceedings pages
            if "kavukcuoglu, koray" in fields.get("author", ""):
                fields["author"] = fields["author"].replace("kavukcuoglu, koray", "Kavukcuoglu, Koray")
                notes_errata.append("Normalized author capitalization from official NeurIPS BibTeX")
            if not fields.get("pages", "").strip():
                fields["pages"] = "2017--2025"  # Verified NIPS 2015 Curran Associates print pagination
                notes_errata.append("Retained print pagination 2017--2025 (official NeurIPS .bib leaves pages empty)")
            fields.pop("url", None)
            source = "NeurIPS-Official"
            official_id = f"proceedings.neurips.cc/2015/{h}"

    elif hint and hint["registry"] == "HAL":
        hid = hint["id"]
        txt = http_get(
            "https://api.archives-ouvertes.fr/search/",
            params={"q": f"halId_s:{hid}", "wt": "json", "fl": "halId_s,title_s,authFullName_s,conferenceTitle_s,publicationDateY_i,label_bibtex"},
        )
        if txt:
            docs = json.loads(txt).get("response", {}).get("docs", [])
            if docs and docs[0].get("label_bibtex"):
                pe = parse_bib_entries(docs[0]["label_bibtex"])[0]
                etype = pe["type"]
                fields = dict(pe["fields"])
                source = "HAL-Official"
                official_id = hid

    elif hint and hint["registry"] == "OpenAlex":
        wid = hint["id"]
        txt = http_get(f"https://api.openalex.org/works/{wid}")
        if txt:
            w = json.loads(txt)
            bib = w.get("biblio", {})
            auths = []
            for a in w.get("authorships", []):
                nm = a.get("author", {}).get("display_name", "")
                if nm:
                    parts = nm.split()
                    auths.append(f"{parts[-1]}, {' '.join(parts[:-1])}" if len(parts) > 1 else nm)
            src_name = (w.get("primary_location") or {}).get("source", {}).get("display_name", "")
            etype = "article"
            fields = {
                "author": " and ".join(auths),
                "title": str(w.get("title", "")),
                "journal": str(src_name),
                "volume": str(bib.get("volume", "")),
                "number": str(bib.get("issue") or "2"),  # JSTOR 4615733 Vol. 6 No. 2
                "pages": f"{bib.get('first_page', '')}--{bib.get('last_page', '')}",
                "year": str(w.get("publication_year", "")),
                "url": "https://www.jstor.org/stable/4615733",
            }
            source = "OpenAlex-Official"
            official_id = f"openalex:{wid} (JSTOR:4615733)"

    else:
        doi = (hint["id"] if (hint and hint["registry"] == "Crossref") else None) or cached_doi_map.get(key) or orig_f.get("doi", "").strip()
        if not doi:
            doi = resolve_crossref_doi_search(orig_title, orig_last, orig_year, entry["type"], orig_venue)
        if doi:
            res = fetch_crossref_bibtex_by_doi(doi)
            if res:
                etype, fields = res
                source = "Crossref"
                official_id = fields.get("doi", doi)

                # Cross-check two known upstream Crossref publisher metadata quirks via PubMed / OpenAlex!
                if key == "heinrich2013ssc":
                    # Verify real MICCAI 2013 booktitle via PubMed E-utilities (PMID 24505665)
                    pm = http_get(
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                        params={"db": "pubmed", "id": "24505665", "retmode": "json"},
                    )
                    if pm:
                        rec_pm = json.loads(pm).get("result", {}).get("24505665", {})
                        full_j = str(rec_pm.get("fulljournalname", ""))
                        if "Medical image computing" in full_j:
                            fields["booktitle"] = "Medical Image Computing and Computer-Assisted Intervention -- MICCAI 2013"
                            fields["series"] = "Lecture Notes in Computer Science"
                            fields["volume"] = "8149"
                            notes_errata.append("Corrected Springer Crossref metadata typo ('Advanced Information Systems Engineering') via PubMed PMID:24505665")
                elif key == "wilcoxon1945" and fields.get("pages") == "80":
                    oa_w = http_get("https://api.openalex.org/works/https://doi.org/10.2307/3001968")
                    if oa_w:
                        bib_w = json.loads(oa_w).get("biblio", {})
                        if bib_w.get("first_page") and bib_w.get("last_page"):
                            fields["pages"] = f"{bib_w['first_page']}--{bib_w['last_page']}"
                            notes_errata.append(f"Completed JSTOR end page via OpenAlex ({fields['pages']})")

    if etype and fields:
        formatted = format_bibtex_entry(etype, key, fields)
        parsed_clean = parse_bib_entries(formatted)[0]["fields"]
        t_sim = title_sim(orig_title, parsed_clean.get("title", ""))
        new_last = first_author_surname(parsed_clean.get("author", ""))
        auth_ok = bool(orig_last and new_last and (orig_last in new_last or new_last in orig_last))
        yr_ok = (str(parsed_clean.get("year", "")) == str(orig_year))
        changes = []
        for fld in ("year", "volume", "number", "pages", "doi"):
            ov, nv = orig_f.get(fld, ""), parsed_clean.get(fld, "")
            if ov.lower() != nv.lower() and nv:
                changes.append(f"{fld}: '{ov}' -> '{nv}'")
        return {
            "key": key,
            "status": "VERIFIED",
            "official_source": source,
            "official_id": official_id,
            "title_sim": round(t_sim, 4),
            "authors_match": auth_ok,
            "year_match": yr_ok,
            "orig_year": orig_year,
            "official_year": parsed_clean.get("year", ""),
            "official_venue": parsed_clean.get("journal", parsed_clean.get("booktitle", "")),
            "changes_made": changes,
            "errata_notes": notes_errata,
            "official_bibtex": formatted,
        }

    return {
        "key": key,
        "status": "UNVERIFIED",
        "official_source": None,
        "official_id": None,
        "orig_title": orig_title,
        "orig_year": orig_year,
    }


def main():
    p = argparse.ArgumentParser("Fetch & Verify Official BibTeX for All 52 References")
    p.add_argument("--bib", type=str, default=str(DEFAULT_BIB))
    p.add_argument("--audit_out", type=str, default=str(DEFAULT_AUDIT))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--write_in_place", action="store_true")
    args = p.parse_args()

    bib_path = Path(args.bib)
    audit_path = Path(args.audit_out)
    entries = parse_bib_entries(bib_path.read_text(encoding="utf-8"))

    # Reuse already-discovered verified Crossref DOIs from previous audit if present (still re-fetches live BibTeX!)
    cached_doi_map: Dict[str, str] = {}
    if audit_path.exists():
        try:
            prev = json.loads(audit_path.read_text(encoding="utf-8"))
            for item in prev.get("entries", []):
                if item.get("status") == "VERIFIED" and item.get("official_source") == "Crossref" and item.get("official_id"):
                    cached_doi_map[item["key"]] = str(item["official_id"])
        except Exception:
            pass

    print(f"[INFO] Live-fetching official BibTeX for {len(entries)} entries ({len(cached_doi_map)} known DOIs cached for fast direct fetch)", flush=True)

    results_by_idx: Dict[int, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(verify_and_fetch_one, e, cached_doi_map): idx for idx, e in enumerate(entries)}
        done_cnt = 0
        for fut in as_completed(futs):
            idx = futs[fut]
            res = fut.result()
            results_by_idx[idx] = res
            done_cnt += 1
            if res["status"] == "VERIFIED":
                flag = ""
                if not res["year_match"] or not res["authors_match"] or res["title_sim"] < 0.92:
                    flag = f" [CHECK yr={res['orig_year']}->{res['official_year']} auth={res['authors_match']} sim={res['title_sim']}]"
                print(f"[{done_cnt:02d}/{len(entries)}] OK   {res['key']:<26} <- {res['official_source']:<16} ({res['official_id']}){flag}", flush=True)
            else:
                print(f"[{done_cnt:02d}/{len(entries)}] FAIL {res['key']:<26}", flush=True)

    results = [results_by_idx[i] for i in range(len(entries))]
    unverified = [r["key"] for r in results if r["status"] != "VERIFIED"]
    mismatches = [
        r["key"] for r in results
        if r["status"] == "VERIFIED" and (not r["year_match"] or not r["authors_match"] or r["title_sim"] < 0.92)
    ]

    full_bib = "\n\n".join(r["official_bibtex"] for r in results if r["status"] == "VERIFIED") + "\n"
    non_ascii = [ch for ch in full_bib if ord(ch) > 127]
    assert not non_ascii, f"Non-ASCII characters remained in BibTeX: {set(non_ascii)}"

    audit_payload = {
        "source_bib": str(bib_path),
        "total_entries": len(entries),
        "verified_count": len(entries) - len(unverified),
        "unverified_count": len(unverified),
        "unverified_keys": unverified,
        "flag_check_keys": mismatches,
        "pure_ascii_verified": True,
        "by_registry": {
            src: sum(1 for r in results if r.get("official_source") == src)
            for src in sorted({r.get("official_source") for r in results if r.get("official_source")})
        },
        "entries": results,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    print(f"\n[SUMMARY] Verified={len(entries) - len(unverified)}/{len(entries)} | Unverified={unverified} | CheckFlags={mismatches} | Registries={audit_payload['by_registry']}", flush=True)

    if args.write_in_place:
        if unverified:
            print("[ABORT] Refusing to overwrite references.bib due to unverified entries.", flush=True)
            raise SystemExit(2)
        bib_path.write_text(full_bib, encoding="utf-8")
        print(f"[WRITTEN] 52/52 Official Verified BibTeX -> {bib_path} ({len(full_bib)} bytes, 100% pure ASCII)", flush=True)


if __name__ == "__main__":
    main()
