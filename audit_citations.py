"""Citation audit for main.tex: keys, order, orphans, master-library membership, DOI/metadata check via Crossref."""
import re, json, sys, time, urllib.parse, difflib, pathlib
import pandas as pd, requests
P = pathlib.Path(__file__).resolve().parent; S = P.parent
tex = (P/"main.tex").read_text()
body = tex.split("\\begin{document}")[1]
cited = []
for m in re.finditer(r"\\cite\{([^}]*)\}", body):
    for k in m.group(1).split(","):
        k = k.strip()
        if k not in cited: cited.append(k)
bib = (P/"references.bib").read_text()
ents = {}
for e in re.split(r"\n(?=@)", bib):
    m = re.match(r"@(\w+)\{(\S+?),", e)
    if m: ents[m.group(2)] = e
lib = pd.read_csv(S/"step2/reference_library.csv").set_index("key")
bbl = (P/"main.bbl").read_text(); bbl_order = re.findall(r"\\bibitem\{([^}]*)\}", bbl)
rows, issues = [], []
# 1. every in-text key has bib entry; 2. in master library; 3. orphans; 8. order
for k in cited:
    if k not in ents: issues.append(f"MISSING in references.bib: {k}")
    if k not in lib.index: issues.append(f"NOT in master library: {k}")
orph = [k for k in ents if k not in cited]
if orph: issues.append(f"Orphan bib entries (uncited): {orph}")
if bbl_order != cited: issues.append(f"Numbering != first appearance: {bbl_order} vs {cited}")
flag = [k for k in cited if k in lib.index and ("VERIFY" in str(lib.loc[k,"status"]) or "NOT cited" in str(lib.loc[k,"status"]))]
if flag: issues.append(f"Cited but flagged in library: {flag}")
# 3./4./5./6. DOI + metadata check
def surname(a): return re.split(r"[,]", a)[0].strip().lower()
for i, k in enumerate(cited, 1):
    row = dict(n=i, key=k, status=str(lib.loc[k,"status"])[:70], doi=lib.loc[k,"doi"] if pd.notna(lib.loc[k,"doi"]) else "", check="")
    if row["doi"]:
        try:
            r = None
            for _try in range(5):
                r = requests.get("https://api.crossref.org/works/"+urllib.parse.quote(row["doi"], safe="/()<>:;"), timeout=30)
                if r.status_code != 429: break
                time.sleep(5*(_try+1))
            if r.status_code != 200: row["check"] = f"Crossref HTTP {r.status_code}"; issues.append(f"{k}: DOI did not resolve ({r.status_code})")
            else:
                w = r.json()["message"]; t = (w.get("title") or [""])[0].lower(); mine = str(lib.loc[k,"title"]).lower()
                sim = difflib.SequenceMatcher(None, re.sub(r"\W+"," ",t), re.sub(r"\W+"," ",mine)).ratio()
                yr = (w.get("issued",{}).get("date-parts",[[None]])[0] or [None])[0]
                fa = surname((w.get("author") or [{"family":""}])[0].get("family",""))
                bib_fa = surname(str(lib.loc[k,"authors"]).split(";")[0])
                ok = sim > 0.85 and yr == int(lib.loc[k,"year"]) and fa.split()[-1] in bib_fa.replace(","," ").lower()
                row["check"] = f"title sim {sim:.2f}; year {yr}; first author '{fa}'" + ("" if ok else "  <-- REVIEW")
                if not ok: issues.append(f"{k}: metadata mismatch ({row['check']})")
            time.sleep(1.0)
        except Exception as ex: row["check"] = f"error {ex}"; issues.append(f"{k}: {ex}")
    else: row["check"] = "no DOI (page/arXiv verified in Step 2)"
    rows.append(row)
df = pd.DataFrame(rows)
rep = ["# Citation audit (paper/main.tex)\n", f"- In-text keys: {len(cited)}; bib entries: {len(ents)}; bibitems in bbl: {len(bbl_order)}",
       f"- Missing bib: {sum('MISSING' in x for x in issues)}; not in master library: {sum('NOT in master' in x for x in issues)}; orphans: {len(orph)}; order mismatch: {int(bbl_order!=cited)}",
       f"- DOIs resolved via Crossref and matched on title/year/first author: {int((df.check.str.startswith('title')&~df.check.str.contains('REVIEW')).sum())} of {int((df.doi!='').sum())}",
       f"- No DOI (verified on publisher/proceedings/arXiv/UCI pages in Step 2/this session): {int((df.doi=='').sum())}\n", "## Issues\n"] + ([f"- {x}" for x in issues] or ["- none"])
rep += ["\n## Per-reference record\n", "| # | key | status | DOI check |", "|---|---|---|---|"] + [f"| {r.n} | {r.key} | {r.status} | {r.check} |" for r in df.itertuples()]
(P/"citation_audit_report.md").write_text("\n".join(rep)); print("\n".join(rep[:12]))
