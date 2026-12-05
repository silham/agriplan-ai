"""HARTI daily wholesale vegetable price ingestion.

Ported from the original Colab notebook (notebooks/00_original_veg_price_prediction.ipynb):
index scrape -> parallel PDF download -> coordinate-band PDF parsing -> canonical tidy frame.

Source: Hector Kobbekaduwa Agrarian Research and Training Institute (HARTI),
https://www.harti.gov.lk/daily-price.php  (wholesale prices, Rs/kg, min-max range per market).
"""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF
    import fitz

UA = "Mozilla/5.0 (university research project)"
BASE = "https://www.harti.gov.lk/"
INDEX_URL = BASE + "daily-price.php"

MARKET_STEMS = {
    "Peliyagoda": ["peliyagoda", "pettah", "petha"],
    "Kandy": ["kandy"],
    "Dambulla": ["dambulla"],
    "Meegoda": ["meegoda"],
    "Norochchole": ["norochchole", "norochcholai"],
    "Thambuththegama": ["thambuththegama", "thambuttegama"],
    "Keppetipola": ["keppetipola", "kappetipola"],
    "Nuwaraeliya": ["nuwaraeliya"],
    "Bandarawela": ["bandarawela"],
    "Veyangoda": ["veyangoda"],
    "Embilipitiya": ["embilipitiya"],
}

CORE_BASKET = [
    "Beans", "Carrot", "Leeks", "Beet root", "Cabbage", "Tomato", "Knolkhol", "Raddish",
    "Ladies Fingers", "Brinjals", "Capsicum", "Pumpkin", "Cucumber", "Bitter Gourd",
    "Snake Gourd", "Drumstick", "Luffa", "Long Beans", "Ash Plantains", "Green Chillies",
    "Lime", "Sweet Potatoe", "Manioc", "Potato", "Big Onion",
]

RE_DMY = re.compile(r"(\d{2})-(\d{2})-(\d{4})")
RE_YMD = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})")
RE_DATE_A = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})")
RE_DATE_B = re.compile(r"(\d{2})/(\d{2})/(\d{4})")
RE_NUM = re.compile(r"^\d{1,5}(?:\.\d{1,2})?$")
NOISE = re.compile(r"%|↑|↓")


# --------------------------------------------------------------------------- index + download
def date_from_name(name: str):
    m = RE_DMY.search(name)
    if m:
        d, mo, y = m.groups()
        try:
            return pd.Timestamp(int(y), int(mo), int(d))
        except ValueError:
            return None
    m = RE_YMD.search(name)
    if m:
        y, mo, d = m.groups()
        try:
            return pd.Timestamp(int(y), int(mo), int(d))
        except ValueError:
            return None
    return None


def scrape_index(start_date: str = "2022-01-01", end_date: str | None = None) -> pd.DataFrame:
    """Return one row per daily report PDF: file_date, href, name."""
    resp = requests.get(INDEX_URL, timeout=90, headers={"User-Agent": UA})
    resp.raise_for_status()
    hrefs = re.findall(r'href="([^"]*\.pdf)"', resp.text, flags=re.I)
    rows = []
    for h in hrefs:
        name = h.split("/")[-1]
        d = date_from_name(name)
        if d is not None:
            rows.append({"file_date": d, "href": h.lstrip("/"), "name": name})
    idx = pd.DataFrame(rows).drop_duplicates("file_date").sort_values("file_date")
    idx = idx[idx.file_date >= pd.Timestamp(start_date)]
    if end_date:
        idx = idx[idx.file_date <= pd.Timestamp(end_date)]
    idx = idx.reset_index(drop=True)
    assert len(idx) > 100, "Index scrape failed - site layout may have changed"
    return idx


def _download_one(sess, href, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        return "cached"
    url = BASE + quote(href)
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=45)
            if r.status_code == 200 and len(r.content) > 5000:
                with open(dest, "wb") as f:
                    f.write(r.content)
                return "ok"
            if r.status_code == 404:
                return "404"
        except Exception:
            time.sleep(5 * (attempt + 1))
    return "fail"


def download_pdfs(idx: pd.DataFrame, pdf_dir: str, max_workers: int = 4) -> pd.DataFrame:
    os.makedirs(pdf_dir, exist_ok=True)
    idx = idx.copy()
    idx["path"] = idx.name.apply(lambda n: os.path.join(pdf_dir, re.sub(r"[^A-Za-z0-9._()-]", "_", n)))
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA})
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_download_one, sess, r.href, r.path): r.name for r in idx.itertuples()}
        for i, fu in enumerate(as_completed(futs), 1):
            results.append(fu.result())
            if i % 200 == 0:
                print(f"  downloaded {i}/{len(futs)}", flush=True)
    print(pd.Series(results).value_counts().to_dict(), flush=True)
    ok = idx.path.apply(lambda p: os.path.exists(p) and os.path.getsize(p) > 5000)
    return idx[ok].reset_index(drop=True)


# --------------------------------------------------------------------------- PDF parsing
def _match_market(raw):
    # Header cells can be clipped ('Thambuththegam'); match on a shared prefix.
    if "(" in raw or ")" in raw:
        return None
    n = re.sub(r"[^a-z]", "", raw.lower())
    if len(n) < 5:
        return None
    for canon, stems in MARKET_STEMS.items():
        for s in stems:
            if n[:6] == s[:6] and (n.startswith(s) or s.startswith(n)):
                return canon
    return None


def _rows_from_words(words, ytol=3.0):
    items = sorted(((w[1] + w[3]) / 2.0, (w[0] + w[2]) / 2.0, w[0], w[2], w[4]) for w in words)
    rows, cur, cury = [], [], None
    for yc, xc, x0, x1, txt in items:
        if cury is None:
            cur, cury = [(xc, x0, x1, txt)], yc
        elif abs(yc - cury) <= ytol:
            cur.append((xc, x0, x1, txt))
        else:
            rows.append((cury, sorted(cur)))
            cur, cury = [(xc, x0, x1, txt)], yc
    if cur:
        rows.append((cury, sorted(cur)))
    return rows


def _find_header(rows):
    best, best_n = None, 0
    for y, ws in rows:
        hits, seen = [], set()
        for xc, x0, x1, t in ws:
            m = _match_market(t)
            if m and m not in seen:
                seen.add(m)
                hits.append((xc, m))
        if len(hits) > best_n:
            best, best_n = (y, sorted(hits)), len(hits)
    return best if best_n >= 3 else None


def _market_label_row(rows, hy):
    for y, ws in rows:
        if hy < y <= hy + 28:
            xs = [xc for xc, x0, x1, t in ws if re.sub(r"[^a-z]", "", t.lower()) == "market"]
            if len(xs) >= 3:
                return sorted(xs)
    return None


def _align(name_hits, col_centres, tol=32.0):
    out = []
    for c in col_centres:
        best, bd = None, tol
        for xc, m in name_hits:
            if abs(xc - c) < bd:
                best, bd = m, abs(xc - c)
        out.append(best)
    return out


def _bands(centres):
    edges = []
    for i, c in enumerate(centres):
        gap_l = (c - centres[i - 1]) if i > 0 else (centres[1] - c if len(centres) > 1 else 80)
        gap_r = (centres[i + 1] - c) if i < len(centres) - 1 else (c - centres[i - 1] if len(centres) > 1 else 80)
        edges.append((c - gap_l / 2, c + gap_r / 2))
    return edges


def _doc_date(doc_text, fallback):
    # Filename dates are NOT trustworthy; prefer the modal date printed inside the document.
    cands = []
    for m in RE_DATE_A.finditer(doc_text):
        y, mo, d = m.groups()
        try:
            cands.append(pd.Timestamp(int(y), int(mo), int(d)))
        except ValueError:
            pass
    for m in RE_DATE_B.finditer(doc_text):
        d, mo, y = m.groups()
        try:
            cands.append(pd.Timestamp(int(y), int(mo), int(d)))
        except ValueError:
            pass
    cands = [c for c in cands if pd.Timestamp("2010-01-01") <= c <= pd.Timestamp("2035-01-01")]
    if not cands:
        return fallback, False
    return pd.Series(cands).mode().iloc[0], True


def resolve_date(file_date, content_date):
    """Choose the observation date for a daily report.

    Audit of the archive showed ~20% of files carry a STALE date in their own header (e.g. every file from
    Nov-2022..Feb-2023 says 04/11/2022) and a few filenames have a wrong year. Rule:
      * content date 0..3 days before the filename date  -> trust content (reports are often dated the previous day)
      * content date ~1 year after filename (year typo)    -> trust content
      * otherwise (stale/absent header)                    -> use filename date
    A residual error of <=1 day is immaterial for 14-180 day forecasts."""
    if content_date is None or pd.isna(content_date):
        return file_date, "file"
    diff = (content_date - file_date).days
    if -3 <= diff <= 0:
        return content_date, "content"
    if 300 <= diff <= 400:
        return content_date, "content_year_fix"
    return file_date, "file_stale_header"


def parse_pdf(args):
    """Parse one daily report. Returns (records, meta)."""
    path, file_date = args
    out = []
    meta = {"path": path, "file_date": file_date, "status": "no_table", "fmt": None,
            "content_date": None, "date_src": "file", "n_cols": 0, "n_unknown_cols": 0, "n_rows": 0}
    try:
        doc = fitz.open(path)
    except Exception as e:
        meta["status"] = "open_error:" + type(e).__name__
        return out, meta
    try:
        npages = min(5, len(doc))
        doc_text = "\n".join(doc[i].get_text() for i in range(npages))
        content_date, found = _doc_date(doc_text, file_date)
        meta["content_date"] = content_date if found else None
        rep_date, meta["date_src"] = resolve_date(file_date, content_date if found else None)
        for pno in range(npages):
            page = doc[pno]
            low = page.get_text().lower()
            if ("variety" not in low) and ("main markets" not in low) and ("wholesale price" not in low):
                continue
            fmt = "A" if "variety" in low else "B"
            rows = _rows_from_words(page.get_text("words"))
            hdr = _find_header(rows)
            if hdr is None:
                continue
            hy, name_hits = hdr
            centres = _market_label_row(rows, hy) or [xc for xc, _ in name_hits]
            mkts = _align(name_hits, centres)
            if sum(m is not None for m in mkts) < 3:
                continue
            edges = _bands(centres)
            item_bound = edges[0][0]
            section = None
            for y, ws in rows:
                if y <= hy + 30:
                    continue
                name_parts, cells = [], {i: [] for i in range(len(mkts))}
                for xc, x0, x1, t in ws:
                    if x0 < item_bound:
                        name_parts.append(t)
                        continue
                    if not RE_NUM.match(t):
                        continue
                    for i, (lo, hi) in enumerate(edges):
                        if lo <= xc < hi:
                            cells[i].append(float(t))
                            break
                name = " ".join(name_parts).strip()
                name = re.sub(r"^\d+\s*[.)]?\s*", "", name)
                name = re.sub(r"\s+", " ", name).strip(" .-")
                if not name or NOISE.search(name):
                    continue
                if not any(cells.values()):
                    section = name
                    continue
                for i, vals in cells.items():
                    if not vals or mkts[i] is None:
                        continue
                    vals = sorted(vals)[:2]
                    out.append({"date": rep_date, "file": os.path.basename(path), "item_raw": name, "market": mkts[i],
                                "price_min": vals[0], "price_max": vals[-1],
                                "section": section, "src_fmt": fmt})
            if out:
                meta.update(status="ok", fmt=fmt, n_rows=len(out), n_cols=len(mkts),
                            n_unknown_cols=sum(m is None for m in mkts))
                break
    except Exception as e:
        meta["status"] = "parse_error:" + type(e).__name__
    finally:
        doc.close()
    return out, meta


def parse_all(idx: pd.DataFrame, workers: int = 8):
    tasks = list(zip(idx.path.tolist(), idx.file_date.tolist()))
    records, metas = [], []
    try:
        with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 2)) as ex:
            for recs, m in ex.map(parse_pdf, tasks, chunksize=16):
                records.extend(recs)
                metas.append(m)
    except Exception as e:
        print("process pool unavailable, falling back to serial:", e)
        records, metas = [], []
        for t in tasks:
            recs, m = parse_pdf(t)
            records.extend(recs)
            metas.append(m)
    return pd.DataFrame(records), pd.DataFrame(metas)


def split_date_collisions(raw: pd.DataFrame, file_dates: dict) -> tuple[pd.DataFrame, int]:
    """Two different reports must not share one observation date.

    A next-day report often still carries the previous day's date in its header, so `resolve_date` pulls it back onto a
    day that already has its own report. The file with the earliest filename date keeps the shared date; any later file
    falls back to its own filename date. `file_dates` maps file name -> filename date."""
    used = raw.groupby("file").date.first().to_dict()
    moved = set()
    while True:
        taken, changed = {}, False
        for f in sorted(used, key=lambda f: (file_dates[f], f)):
            d = used[f]
            if d in taken and file_dates[f] != d:
                used[f] = file_dates[f]
                moved.add(f)
                changed = True
            else:
                taken[d] = f
        if not changed:
            break
    out = raw.copy()
    out["date"] = pd.to_datetime(out.file.map(used))
    return out, len(moved)


def build_prices(parsed: pd.DataFrame, parse_log: pd.DataFrame, min_obs: int = 200) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Turn parsed report rows into the tidy price table. Same steps for a full rebuild and an incremental update.

    parsed: rows from `parse_all` (column `file` = PDF file name). parse_log: one row per report with `path` (file name)
    and `file_date`. Returns (tidy prices, cleaned raw rows, counts)."""
    file_dates = dict(zip(parse_log.path.astype(str).str.split("/").str[-1], pd.to_datetime(parse_log.file_date)))
    raw, n_moved = split_date_collisions(parsed, file_dates)
    raw, n_dup = drop_stale_copies(raw)
    return tidy(raw, min_obs=min_obs), raw, {"moved_to_file_date": n_moved, "stale_copies_dropped": n_dup}


def drop_stale_copies(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop whole files whose price table is identical to that of the previous file (same-values stale re-uploads)."""
    sig = (raw.sort_values(["file", "item_raw", "market"])
              .groupby("file").apply(lambda g: hash(tuple(zip(g.item_raw, g.market, g.price_min, g.price_max))),
                                     include_groups=False))
    order = raw.groupby("file").date.min().sort_values()
    prev, drop = None, set()
    for f in order.index:
        if prev is not None and sig[f] == sig[prev]:
            drop.add(f)
        else:
            prev = f
    return raw[~raw.file.isin(drop)].reset_index(drop=True), len(drop)


# --------------------------------------------------------------------------- canonicalisation
_RULES = [
    (r"^beet\s*root.*n.?\s*eliya", "Beet root (N'Eliya)"),
    (r"^beet\s*root", "Beet root"),
    (r"^cabbage.*n.?\s*eliya", "Cabbage (N'Eliya)"),
    (r"^cabbage.*kandy", "Cabbage (Kandy)"),
    (r"^cabbage", "Cabbage"),
    (r"^brinjal.*village", "Brinjals (Village)"),
    (r"^brinjal.*other", "Brinjals"),
    (r"^brinjal|^eggplant", "Brinjals"),
    (r"^potato.*import", "Potato (Imported)"),
    (r"^potato.*welimada", "Potato (Welimada)"),
    (r"^potato.*nuwara", "Potato (Nuwaraeliya)"),
    (r"^potato", "Potato"),
    (r"^b.?onion.*import|^big.?onion.*import", "Big Onion (Imported)"),
    (r"^big.?onion.*local|^b.?onion.*local", "Big Onion (Local)"),
    (r"^big.?onion|^b.?onion", "Big Onion"),
    (r"^ladies?\s*finger", "Ladies Fingers"),
    (r"^sweet\s*potato", "Sweet Potatoe"),
    (r"^green\s*chilli", "Green Chillies"),
    (r"^snake\s*gourd", "Snake Gourd"),
    (r"^bitter\s*gourd", "Bitter Gourd"),
    (r"^long\s*beans", "Long Beans"),
    (r"^ash\s*plantain", "Ash Plantains"),
    (r"^knol", "Knolkhol"),
    (r"^rad+ish", "Raddish"),
    (r"^beans$", "Beans"),
]


def canon_item(s):
    s = re.sub(r"\s+", " ", str(s)).strip().replace("’", "'").replace("`", "'")
    low = s.lower()
    for pat, rep in _RULES:
        if re.match(pat, low):
            return rep
    return s.title()


def tidy(raw: pd.DataFrame, min_obs: int = 200) -> pd.DataFrame:
    """Canonicalise names, apply market date shift and sanity filters, restrict to the core basket."""
    df = raw.copy()
    df["item"] = df.item_raw.apply(canon_item)
    df["date"] = pd.to_datetime(df.date).dt.normalize()
    # Meegoda / Veyangoda are surveyed the previous night (PDF footnote)
    shift = df.market.isin(["Meegoda", "Veyangoda"])
    df.loc[shift, "date"] = df.loc[shift, "date"] - pd.Timedelta(days=1)
    df = df[(df.price_min > 5) & (df.price_max < 5000) & (df.price_min <= df.price_max)]
    df["price_avg"] = (df.price_min + df.price_max) / 2.0
    df = df.groupby(["date", "item", "market"], as_index=False)[["price_min", "price_max", "price_avg"]].mean()
    base_item = df.item.str.replace(r"\s*\(.*\)$", "", regex=True).str.strip()
    df = df[base_item.isin(CORE_BASKET) | df.item.isin(CORE_BASKET)]
    df["key"] = df.item + "|" + df.market
    counts = df.key.value_counts()
    df = df[df.key.isin(counts[counts >= min_obs].index)].reset_index(drop=True)
    return df
