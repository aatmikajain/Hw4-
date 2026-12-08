import html
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

HEADERS = {"User-Agent": "Aatmika Jain aatmikajain448@gmail.com"}
ANNUAL_FORMS = ["10-K", "20-F", "40-F", "10-K/A", "20-F/A"]
PROSPECTUS_FORMS = ["S-1", "S-1/A", "F-1", "F-1/A", "S-11", "S-11/A", "F-10", "F-10/A", "10-12B", "10-12B/A", "S-4", "F-4"]
ANNUAL_BEFORE = "2025-07-01"
N_WORDS = 300
BOILERPLATE = re.compile(r"forward-looking|form 10-k|annual report|incorporated (herein )?by reference|refers? to|as used (herein|in this)|®|™|risk factors|prospectus|unless the context|may have changed|offers? to (sell|buy)|underwriters|jurisdiction|tax considerations|advisors|subsidiaries|we define|\(\d\)", re.I)
MODELS = {
    "gte": ("thenlper/gte-base", "7cb59c7765dcf58720e0e63bdbbf8c10cbba8668", ""),
    "e5": ("intfloat/e5-large-v2", "b322e09026e4ea05f42beadf4d661fb4e101d311", "passage: "),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753", ""),
}


def fetch(url, cache):
    path = os.path.join(cache, re.sub(r"[^A-Za-z0-9.]+", "_", url)[-150:])
    if os.path.exists(path):
        return open(path, encoding="utf-8", errors="ignore").read()
    time.sleep(0.15)
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    open(path, "w", encoding="utf-8").write(r.text)
    return r.text


def submissions(cik, cache):
    sub = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", cache))
    rows = [pd.DataFrame(sub["filings"]["recent"])]
    for extra in sub["filings"].get("files", []):
        rows.append(pd.DataFrame(json.loads(fetch(f"https://data.sec.gov/submissions/{extra['name']}", cache))))
    return sub, pd.concat(rows, ignore_index=True)


def documents(cik, f, cache):
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{f.accessionNumber.replace('-', '')}"
    items = json.loads(fetch(f"{base}/index.json", cache))["directory"]["item"]
    pages = sorted((i for i in items if i["name"].endswith(".htm") and i["name"] != f.primaryDocument), key=lambda i: -int(i.get("size") or 0))
    return [f"{base}/{f.primaryDocument}"] + [f"{base}/{i['name']}" for i in pages[:1]]


def candidates(df, status, listing_date):
    if status == "established":
        df = df[df.form.isin(ANNUAL_FORMS) & (df.filingDate < ANNUAL_BEFORE)]
    else:
        df = df[df.form.isin(PROSPECTUS_FORMS) & (df.filingDate < listing_date)]
    return df.sort_values("filingDate", ascending=False).head(5)


def prose(window):
    words = window.split()[:400]
    good = sum(bool(re.fullmatch(r"[A-Za-z][a-z\-]*[,.;:]?", w)) for w in words)
    junk = len(re.findall(r"\.\.\.|\bpage\b|\bitem\s+\d|\btable of contents\b", window[:3000], flags=re.I))
    return good - 15 * junk


def plain_text(page):
    page = re.sub(r"(?is)<(ix:header|style|script)\b.*?</\1>", " ", page)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))


def business_section(page, status):
    text = plain_text(page)
    if status == "established":
        marks = [r"(?i)item\s*1\s*[.:\-]?\s*business\b|item\s*4\s*[.:\-]?\s*information on the company", r"(?i)\boverview\b"]
    else:
        marks = [r"\bOverview\b", r"\bOur (Company|Mission|Business)\b"]
    best = ""
    for m in (m for mark in marks for m in re.finditer(mark, text)):
        window = text[m.end():m.end() + 8000]
        kept = " ".join(s for s in re.split(r"(?<=[.!?])\s+", window) if not BOILERPLATE.search(s))
        kept = " ".join(kept.split()[:N_WORDS])
        if prose(window) > 250 and len(kept.split()) >= 150:
            return kept
        best = max(best, kept, key=lambda t: len(t.split()))
    return best


def mask(text, name, ticker):
    stop = {"inc", "corp", "corporation", "co", "ltd", "plc", "the", "group", "holdings", "company", "limited", "n.v.", "s.a."}
    tokens = [t for t in re.split(r"[\s,]+", str(name)) if t and t.lower().strip(".") not in stop]
    for n in {" ".join(tokens), tokens[0] if tokens else "", str(ticker)}:
        if len(n) > 2 and n != "nan":
            text = re.sub(rf"\b{re.escape(n)}\b", "the Company", text, flags=re.I)
    return text


def collect(data_dir, cache):
    comp = pd.read_csv(f"{data_dir}/companies.csv", dtype=str)
    out = []
    for r in comp.itertuples():
        rec = dict(stock_id=r.stock_id, sic="", sic_desc="", form="", filing_date="", url="", text="")
        try:
            sub, df = submissions(int(r.sec_cik), cache)
            rec.update(sic=str(sub.get("sic", "")), sic_desc=sub.get("sicDescription", "") or "")
            for f in candidates(df, r.status, r.listing_date if isinstance(r.listing_date, str) else "").itertuples():
                for url in documents(int(r.sec_cik), f, cache):
                    text = business_section(fetch(url, cache), r.status)
                    if len(text.split()) >= 150:
                        rec.update(form=f.form, filing_date=f.filingDate, url=url, text=mask(text, r.company_name, r.ticker))
                        break
                if rec["text"]:
                    break
        except Exception as e:
            print(r.stock_id, "failed:", e, file=sys.stderr)
        print(r.stock_id, rec["sic"], rec["form"], rec["filing_date"], len(rec["text"].split()), flush=True)
        out.append(rec)
    return pd.DataFrame(out)


def embed(ext):
    from sentence_transformers import SentenceTransformer
    docs = (ext.sic_desc.fillna("") + ". " + ext.text.fillna("")).str.strip(". ").tolist()
    for key, (repo, rev, prefix) in MODELS.items():
        model = SentenceTransformer(repo, revision=rev, device="cpu")
        vecs = model.encode([prefix + d for d in docs], normalize_embeddings=True, batch_size=8)
        ext[f"emb_{key}"] = list(vecs.astype(np.float32))
    return ext


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    cache = sys.argv[2] if len(sys.argv) > 2 else "edgar_cache"
    os.makedirs(cache, exist_ok=True)
    embed(collect(data_dir, cache)).to_parquet("external.parquet", index=False)
