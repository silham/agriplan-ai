"""Department of Agriculture (Sri Lanka) 'Cost of Cultivation of Agricultural Crops' parser.

Source: DOA Socio-Economics & Planning Centre (SEPC), https://doa.gov.lk/sepc-downloads_en/
Each non-paddy table gives, per acre, for one crop/system/district:
total cost incl. and excl. imputed (family) labour, average yield (kg/ac) and the farm-gate
"price of produce" (Rs/kg). Costs are survey means for ONE district per table, not national averages.
"""
from __future__ import annotations

import html as htmllib
import re
from pathlib import Path

import pandas as pd
import requests

SEPC_URL = "https://doa.gov.lk/sepc-downloads_en/"
DRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"

_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"   # 594,143 and 1181 are both whole numbers


def _n(s: str) -> float:
    return float(s.replace(",", ""))


def list_coc_files(sepc_html: str) -> list[dict]:
    """Return [{'label', 'season', 'drive_id'}] for every 'Cost of Cultivation' edition on the SEPC page."""
    out = []
    for m in re.finditer(r"(Cost of Cultivation[^<]{0,60}?)\s*(?:&nbsp;|\s)*</", sepc_html):
        label = htmllib.unescape(m.group(1)).replace("\xa0", " ").strip()
        if not re.search(r"(Yala|Maha)", label):
            continue
        tail = sepc_html[m.end(): m.end() + 1500]
        link = re.search(r"drive\.google\.com/file/d/([\w-]+)", tail)
        if link:
            out.append({"label": label, "drive_id": link.group(1)})
    return out


def download(drive_id: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    r = requests.get(DRIVE_URL.format(id=drive_id), timeout=180)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise RuntimeError(f"Drive file {drive_id} is not a PDF")
    dest.write_bytes(r.content)
    return dest


_TITLE = re.compile(
    r"Table\s*:?\s*[\d.]+\s*:?\s*Cost of cultivation per acre of\s+(?P<crop>.+?)\s*"
    r"\((?P<system>[^)]*)\)\s*[-–]?\s*(?P<district>.+?)\s*(?:district)?\s*Operation", re.I)


def _season(label: str) -> str:
    s = re.sub(r"\s+", " ", label.replace("Cost of Cultivation", "").replace("–", " ")).strip(" -")
    s = re.sub(r"^Yala\s+(?=\d{4}/\d{2}\s+Maha)", "", s)      # 'Yala 2023/24 Maha' -> '2023/24 Maha'
    return s


def _district(d: str) -> str:
    d = re.sub(r"\s*(Reported|Percent).*$", "", d, flags=re.I)
    d = re.sub(r"\s*district\s*$", "", d, flags=re.I)
    return re.sub(r"\s+", " ", d).strip(" -–").title().replace("Nuwaraeliya", "Nuwara Eliya").replace("Nuwara-Eliya", "Nuwara Eliya")


def parse_pdf(path: str | Path, source_label: str, source_url: str | None = None) -> pd.DataFrame:
    import pymupdf
    rows = []
    doc = pymupdf.open(str(path))
    for pno in range(len(doc)):
        t = " ".join(doc[pno].get_text().split())
        m = _TITLE.search(t)
        if not m or "paddy" in m.group("crop").lower():
            continue
        inc = re.search(rf"Total including imputed cost\s*((?:(?:{_NUM})\s*)+)Total excluding", t)
        exc = re.search(rf"Total excluding imputed cost\s*((?:(?:{_NUM})\s*)+)", t)
        yld = re.search(rf"Average yield \(kg\)\s*({_NUM})", t)
        prc = re.search(rf"Price of produce \(Rs/kg\)\s*({_NUM})", t)
        if not (inc and exc and yld and prc):
            continue
        inc_nums = [_n(x) for x in re.findall(_NUM, inc.group(1))]
        exc_nums = [_n(x) for x in re.findall(_NUM, exc.group(1))][:4]
        rows.append({
            "crop_raw": m.group("crop").strip(" -–"),
            "system": re.sub(r"[\s-]+", "-", m.group("system").strip().lower()),
            "district": _district(m.group("district")),
            "season": _season(source_label),
            "cost_incl_imputed_lkr_per_acre": inc_nums[-1],
            "cost_excl_imputed_lkr_per_acre": exc_nums[-1],
            "yield_kg_per_acre": _n(yld.group(1)),
            "farmgate_price_lkr_per_kg": _n(prc.group(1)),
            "harvest_by_buyer": bool(re.search(r"Harvesting[^|]{0,40}by buyer", t, re.I)),
            "source_doc": f"DOA SEPC Cost of Cultivation {_season(source_label)}",
            "source_page": pno + 1,
            "source_url": source_url or SEPC_URL,
        })
    return pd.DataFrame(rows)


# Map DOA crop names -> HARTI canonical item names used in prices.parquet
CROP_TO_HARTI = {
    "cabbage": "Cabbage", "carrot": "Carrot", "pole bean": "Beans", "pole ben": "Beans",
    "tomato": "Tomato", "beet - root": "Beet root", "beet-root": "Beet root", "beet root": "Beet root",
    "brinjal": "Brinjals", "potato": "Potato", "big onion": "Big Onion", "green chilli": "Green Chillies",
    "sweet potato": "Sweet Potatoe", "manioc": "Manioc", "pumpkin": "Pumpkin", "capsicum": "Capsicum",
}


def harti_item(crop_raw: str) -> str | None:
    k = re.sub(r"\s+", " ", crop_raw.lower()).strip()
    return CROP_TO_HARTI.get(k)
