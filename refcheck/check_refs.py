"""Check every DOI in refs.bib against Crossref metadata (title, year, first-author surname, volume, pages).
Output: ref_check.csv"""
import re, json, time, urllib.request, urllib.parse, difflib, csv, sys
b = open("../paper/refs.bib").read()
entries = re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", b, re.S)
def field(body, f):
    m = re.search(rf"\b{f}\s*=\s*\{{(.*?)\}}\s*,?\s*$", body, re.M | re.S)
    return re.sub(r"[{}\\]", "", m.group(1)).strip() if m else ""
rows = []
for typ, key, body in entries:
    doi = field(body, "doi")
    r = dict(key=key, type=typ, doi=doi, bib_title=field(body, "title"), bib_year=field(body, "year"),
             bib_volume=field(body, "volume"), bib_pages=field(body, "pages"), bib_author1=field(body, "author").split(" and ")[0])
    if not doi:
        r["status"] = "no DOI (checked manually)"; rows.append(r); continue
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "refcheck/1.0"}), timeout=30) as f:
                m = json.load(f)["message"]; break
        except Exception as e:
            m = None; err = str(e); time.sleep(5 * (attempt + 1))
    if m is None:
        r["status"] = f"Crossref not reachable: {err}"; rows.append(r); print(key, r["status"], flush=True); continue
    ct = (m.get("title") or [""])[0]; cy = str((m.get("issued", {}).get("date-parts") or [[None]])[0][0])
    ca = (m.get("author") or [{}])[0].get("family", "")
    sim = difflib.SequenceMatcher(None, re.sub(r"\W", "", r["bib_title"].lower()), re.sub(r"\W", "", re.sub(r"<[^>]+>", "", ct).lower())).ratio()
    r.update(cr_title=ct, cr_year=cy, cr_author1=ca, cr_volume=m.get("volume", ""), cr_pages=m.get("page", ""), title_sim=round(sim, 3))
    ok_author = ca.lower().replace(" ", "") in r["bib_author1"].lower().replace(" ", "") if ca else True
    probs = []
    if sim < 0.9: probs.append("title")
    if cy != r["bib_year"]: probs.append("year")
    if not ok_author: probs.append("author")
    if r["bib_volume"] and m.get("volume") and r["bib_volume"] != m.get("volume"): probs.append("volume")
    if r["bib_pages"] and m.get("page") and r["bib_pages"].replace("--", "-") != m.get("page"): probs.append("pages")
    r["status"] = "OK" if not probs else "CHECK: " + ",".join(probs)
    rows.append(r); print(key, r["status"], flush=True); time.sleep(1.2)
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open("ref_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["key", "type", "doi", "status", "title_sim", "bib_title", "cr_title", "bib_year", "cr_year", "bib_author1", "cr_author1", "bib_volume", "cr_volume", "bib_pages", "cr_pages"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
