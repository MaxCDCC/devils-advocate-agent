"""Download UK legislation from legislation.gov.uk (CLML XML) -> data/corpus_uk_*.json

    python -m devils_advocate.fetch_uk                  # every source below
    python -m devils_advocate.fetch_uk ukpga/1980/66    # one source
    python -m devils_advocate.fetch_uk --refresh        # ignore the raw XML cache

What is kept: every numbered provision (P1) in force, in the body AND in the Schedules,
for Acts (section-) and Statutory Instruments (regulation-, article-, rule-).
A Schedule with no numbered paragraphs (e.g. a table of offences) is kept as ONE entry.
A coverage check compares what the XML contains with what was kept/skipped, and prints
MISMATCH if some provisions were silently lost.
"""
import argparse
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

from . import config

# path on legislation.gov.uk -> the script prints each real title: CHECK THEM.
SOURCES = [
    # --- public order, highways, policing
    "ukpga/1980/66",          # Highways Act 1980
    "ukpga/1986/64",          # Public Order Act 1986
    "ukpga/1994/33",          # Criminal Justice and Public Order Act 1994
    "ukpga/2014/12",          # Anti-social Behaviour, Crime and Policing Act 2014
    "ukpga/Geo4/5/83",        # Vagrancy Act 1824 (check which parts are still in force)
    "ukpga/Vict/10-11/89",    # Town Police Clauses Act 1847
    # --- general criminal law and interpretation
    "ukpga/Vict/24-25/100",   # Offences against the Person Act 1861
    "ukpga/1968/60",          # Theft Act 1968
    "ukpga/1971/48",          # Criminal Damage Act 1971
    "ukpga/1978/30",          # Interpretation Act 1978
    "ukpga/1998/42",          # Human Rights Act 1998 (Convention rights are in Schedule 1)
    # --- roads and parking
    "ukpga/1988/52",          # Road Traffic Act 1988
    "ukpga/1988/53",          # Road Traffic Offenders Act 1988
    "ukpga/1984/27",          # Road Traffic Regulation Act 1984
    "ukpga/2004/18",          # Traffic Management Act 2004
    "ukpga/2012/9",           # Protection of Freedoms Act 2012 (private parking: Schedule 4)
    # --- other typical theses (animals, work, environment, land)
    "ukpga/2006/45",          # Animal Welfare Act 2006
    "ukpga/1981/69",          # Wildlife and Countryside Act 1981
    "ukpga/1996/18",          # Employment Rights Act 1996
    "ukpga/1990/43",          # Environmental Protection Act 1990
    "ukpga/2000/37",          # Countryside and Rights of Way Act 2000
    # --- Statutory Instruments (second wave: ids to double-check)
    "uksi/1982/1163",         # Motorway Traffic (England and Wales) Regulations 1982
    "uksi/1986/1078",         # Road Vehicles (Construction and Use) Regulations 1986
]

# Schedules that only amend or repeal OTHER laws ("Omit section 17...") are noise for retrieval.
AMENDING = re.compile(r"amendments?|repeals?|revocations?|consequential", re.I)
DC_TITLE = "{http://purl.org/dc/elements/1.1/}title"
SKIP_STATUS = {"Repealed", "Discarded", "Prospective"}
SKIP_TEXT_TAGS = {"FootnoteRef", "CommentaryRef"}   # "F1", "C2" markers glued into the text
BLOCK_TAGS = {"P", "P1", "P2", "P3", "P4", "P5", "P6", "P1para", "P2para", "P3para", "P4para",
              "P5para", "Para", "Text", "Title", "Pblock", "Tr", "Td", "Th", "Item", "ListItem",
              "BlockText", "Part", "Chapter", "Number"}


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def is_skipped(el) -> bool:
    return el.get("Match") == "false" or el.get("Status") in SKIP_STATUS


def plain(el) -> str:
    """All text of an element, without footnote/commentary markers and out-of-force text."""
    parts = [el.text or ""]
    for c in el:
        if local(c.tag) not in SKIP_TEXT_TAGS and not is_skipped(c):
            parts.append(plain(c))
        parts.append(c.tail or "")
    return "".join(parts)


def text_of(el) -> str:
    """Readable text of a provision: no footnote markers, no repealed parts, '(1)' numbering."""
    parts: list[str] = []

    def rec(e, parent_tag):
        tag = local(e.tag)
        if tag in SKIP_TEXT_TAGS or is_skipped(e):
            return
        if tag == "Pnumber":
            if parent_tag != "P1":  # the section number itself is stored separately
                parts.append(f" ({clean(plain(e))}) ")
            return
        block = tag in BLOCK_TAGS
        parts.append(" " if block else "")
        parts.append(e.text or "")
        for c in e:
            rec(c, tag)
            parts.append(c.tail or "")
        parts.append(" " if block else "")

    rec(el, "")
    s = clean("".join(parts))
    s = re.sub(r"\s+([,.;:)])", r"\1", s)
    return re.sub(r"\(\s+", "(", s)


def schedule_title(el) -> str:
    num = title = ""
    for c in el:
        n = local(c.tag)
        if n == "Number":
            num = clean(plain(c))
        elif n == "TitleBlock":
            t = next((x for x in c if local(x.tag) == "Title"), None)
            if t is not None:
                title = clean(plain(t))
        elif n == "Title":
            title = clean(plain(c))
    return clean(f"{num} {title}")


def parse_act(xml_bytes: bytes):
    """Return (title, sections, stats). Each section: dict(sid, heading, text, extent)."""
    root = ET.fromstring(xml_bytes)
    title = next((e.text.strip() for e in root.iter(DC_TITLE) if e.text), "?")
    # quoted text of OTHER laws ("insert the following section...") is not a provision of this one
    blocked = {id(d) for ba in root.iter() if local(ba.tag) == "BlockAmendment" for d in ba.iter()}

    def p1s(el):
        return [d for d in el.iter() if local(d.tag) == "P1" and id(d) not in blocked]

    sections: list[dict] = []
    stats = {"expected": len(p1s(root)), "kept": 0, "not_in_force": 0, "empty": 0, "no_id": 0,
             "schedules_whole": 0, "rescued": 0, "amending": 0, "samples": []}
    n_sched = [0]
    seen: set[int] = set()   # P1 elements that were accounted for (kept or skipped)
    n_noid = [0]

    def handle_p1(p1, heading, extent, sched_title):
        seen.add(id(p1))
        if is_skipped(p1):
            stats["not_in_force"] += 1
            return
        text = text_of(p1)
        sid = p1.get("id", "")
        if not sid:  # keep it anyway: losing a provision silently is worse than an odd label
            n_noid[0] += 1
            sid = f"unnumbered-{n_noid[0]}"
            stats["no_id"] += 1
            stats["samples"].append(f"no id: {text[:80]}")
        if len(re.sub(r"[\s.\d]", "", text)) < 15:  # ". . . ." shells of repealed text
            stats["empty"] += 1
            return
        head = " - ".join(x for x in (sched_title, heading) if x)
        sections.append({"sid": sid, "heading": head, "text": text,
                         "extent": p1.get("RestrictExtent", extent) or ""})
        stats["kept"] += 1

    def walk(el, extent, sched_title):
        name = local(el.tag)
        if name == "BlockAmendment" or id(el) in blocked:
            return
        if is_skipped(el):
            inside = p1s(el)
            seen.update(id(d) for d in inside)
            stats["not_in_force"] += len(inside)
            return
        extent = el.get("RestrictExtent", extent)
        if name == "Schedule":
            n_sched[0] += 1
            st = schedule_title(el)
            if AMENDING.search(st):  # skipped on purpose, but counted so the coverage check stays exact
                inside = p1s(el)
                seen.update(id(d) for d in inside)
                stats["amending"] += len(inside)
                return
            if not p1s(el):  # tables, lists of definitions...: keep the schedule as one entry
                text = text_of(el)
                if len(text) > 40:
                    sections.append({"sid": el.get("id") or f"schedule-{n_sched[0]}", "heading": st,
                                     "text": text, "extent": el.get("RestrictExtent", extent) or ""})
                    stats["schedules_whole"] += 1
                return
            for c in el:
                walk(c, extent, st)
            return
        if name == "P1group":
            heading = next((clean(plain(c)) for c in el if local(c.tag) == "Title"), "")
            for c in el:
                if local(c.tag) == "P1":
                    handle_p1(c, heading, extent, sched_title)
            return
        if name == "P1":
            handle_p1(el, "", extent, sched_title)
            return
        for c in el:
            walk(c, extent, sched_title)

    walk(root, "", "")
    # Safety net: any P1 the walk never reached (odd nesting) is rescued instead of lost.
    for p1 in p1s(root):
        if id(p1) not in seen:
            stats["rescued"] += 1
            stats["samples"].append(f"rescued {p1.get('id') or '(no id)'}: {text_of(p1)[:80]}")
            handle_p1(p1, "", p1.get("RestrictExtent", ""), "")
    stats["accounted"] = stats["kept"] + stats["not_in_force"] + stats["empty"] + stats["amending"]  # no_id/rescued are subsets of kept
    return title, sections, stats


def label(sid: str) -> str:
    """'section-137' -> '137', 'regulation-5' -> 'reg 5', 'schedule-1-paragraph-3' -> 'Sch 1 para 3'."""
    s = sid
    for pre, rep in (("section-", ""), ("regulation-", "reg "), ("article-", "art "),
                     ("rule-", "rule "), ("schedule-", "Sch ")):
        if s.startswith(pre):
            s = rep + s[len(pre):]
            break
    for a, b in (("-paragraph-", " para "), ("-part-", " Pt "), ("-chapter-", " ch ")):
        s = s.replace(a, b)
    return s.replace("-", " ")


def to_entries(path: str, act_title: str, sections) -> list[dict]:
    nums = [label(s["sid"]) for s in sections]
    counts = {n: nums.count(n) for n in set(nums)}
    entries, used = [], set()
    for s, num in zip(sections, nums):
        if counts[num] > 1:  # concurrent versions (England & Wales vs Scotland...)
            num = f'{num} [{s["extent"] or "?"}]'
        eid = f"uk-{path.replace('/', '-')}-{num.replace(' ', '')}"
        while eid in used:
            eid += "x"
        used.add(eid)
        entries.append({
            "id": eid, "code": act_title, "number": num,
            "title": s["heading"] or f"Provision {num}",
            "text": s["text"], "extent": s["extent"],
            "url": f"https://www.legislation.gov.uk/{path}"
                   + ("" if s["sid"].startswith("unnumbered-") else "/" + s["sid"].replace("-", "/")),
            "retrieved_at": time.strftime("%Y-%m-%d"),
        })
    return entries


def fetch(path: str, refresh: bool = False) -> bytes:
    cached = config.RAW / (path.replace("/", "_") + ".xml")
    if cached.exists() and not refresh:
        return cached.read_bytes()
    url = f"https://www.legislation.gov.uk/{path}/data.xml"
    req = urllib.request.Request(url, headers={"User-Agent": "devils-advocate-learning-project"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read()
    config.RAW.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(data)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="legislation.gov.uk paths (default: all SOURCES)")
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached")
    a = ap.parse_args()
    config.DATA.mkdir(exist_ok=True)
    problems = 0
    for path in a.paths or SOURCES:
        try:
            title, sections, st = parse_act(fetch(path, a.refresh))
        except Exception as e:
            print(f"FAILED {path}: {e}")
            problems += 1
            continue
        entries = to_entries(path, title, sections)
        out = config.DATA / f"corpus_uk_{path.replace('/', '_')}.json"
        out.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
        ok = st["expected"] == st["accounted"]
        problems += not ok
        print(f"{title}: {len(entries)} entries ({st['schedules_whole']} whole schedules) | "
              f"skipped: {st['not_in_force']} not in force, {st['empty']} empty, "
              f"{st['amending']} in amending schedules | "
              f"coverage {st['accounted']}/{st['expected']} {'OK' if ok else 'MISMATCH'} -> {out.name}")
        if st["no_id"] or st["rescued"]:
            print(f"   note: {st['no_id']} provisions without id and {st['rescued']} rescued "
                  "(kept as 'unnumbered-N'). Samples:")
            for sample in st["samples"][:6]:
                print(f"     - {sample}")
        time.sleep(1)  # be polite
    if problems:
        print(f"\n{problems} source(s) with a problem: read the lines above.")


if __name__ == "__main__":
    main()
