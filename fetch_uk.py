"""Download WHOLE UK Acts from legislation.gov.uk (CLML XML) -> data/corpus_uk_*.json"""
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ACTS = [  # path on legislation.gov.uk. The script prints each Act's real title: CHECK IT.
    "ukpga/1980/66",      # Highways Act 1980
    "ukpga/1986/64",      # Public Order Act 1986
    "ukpga/1998/42",      # Human Rights Act 1998
    "ukpga/1968/60",      # Theft Act 1968
    "ukpga/1971/48",      # Criminal Damage Act 1971
    "ukpga/1988/52",      # Road Traffic Act 1988
    "ukpga/1978/30",      # Interpretation Act 1978
    "ukpga/2014/12",      # Anti-social Behaviour, Crime and Policing Act 2014
    "ukpga/1994/33",      # Criminal Justice and Public Order Act 1994
    "ukpga/Vict/24-25/100",  # Offences against the Person Act 1861
]
DC_TITLE = "{http://purl.org/dc/elements/1.1/}title"


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


SKIP_STATUS = {"Repealed", "Discarded", "Prospective"}


def parse_act(xml_bytes: bytes):
    """Return (act_title, sections, stats). Each section: dict(number, heading, text, extent)."""
    root = ET.fromstring(xml_bytes)
    act_title = next((e.text.strip() for e in root.iter(DC_TITLE) if e.text), "?")
    sections = []
    stats = {"skipped_not_in_force": 0, "skipped_empty": 0}

    def walk(el, extent):
        name = local(el.tag)
        if name == "BlockAmendment":  # quoted text of OTHER laws, not provisions of this Act
            return
        if el.get("Match") == "false" or el.get("Status") in SKIP_STATUS:
            if name in ("P1", "P1group"):
                stats["skipped_not_in_force"] += 1
            return
        extent = el.get("RestrictExtent", extent)  # inherit territory from ancestors
        if name == "P1group":
            heading = next((clean(" ".join(c.itertext())) for c in el if local(c.tag) == "Title"), "")
            for p1 in el:
                if local(p1.tag) != "P1":
                    continue
                sid = p1.get("id", "")
                if not sid.startswith("section-"):
                    continue
                if p1.get("Match") == "false" or p1.get("Status") in SKIP_STATUS:
                    stats["skipped_not_in_force"] += 1
                    continue
                text = clean(" ".join(p1.itertext()))
                if len(re.sub(r"[\s.\d]", "", text)) < 15:  # ". . . ." shells
                    stats["skipped_empty"] += 1
                    continue
                sections.append({"number": sid[len("section-"):], "heading": heading,
                                 "text": text, "extent": p1.get("RestrictExtent", extent) or ""})
            return
        for c in el:
            walk(c, extent)

    walk(root, "")
    return act_title, sections, stats


def to_entries(path: str, act_title: str, sections) -> list[dict]:
    counts: dict[str, int] = {}
    for s in sections:
        counts[s["number"]] = counts.get(s["number"], 0) + 1
    entries, used = [], set()
    for s in sections:
        num = s["number"]
        if counts[num] > 1:  # concurrent versions (e.g. England & Wales vs Scotland)
            num = f'{num} [{s["extent"] or "?"}]'
        eid = f"uk-{path.replace('/', '-')}-{num.replace(' ', '')}"
        while eid in used:  # last-resort uniqueness
            eid += "x"
        used.add(eid)
        entries.append({
            "id": eid, "jurisdiction": "UK", "lang": "en",
            "code": act_title, "number": num,
            "title": s["heading"] or f"Section {num}",
            "text": s["text"], "extent": s["extent"],
            "url": f"https://www.legislation.gov.uk/{path}/section/{s['number']}",
            "keywords": "", "retrieved_at": time.strftime("%Y-%m-%d"),
        })
    return entries


def fetch(path: str) -> bytes:
    url = f"https://www.legislation.gov.uk/{path}/data.xml"
    req = urllib.request.Request(url, headers={"User-Agent": "devils-advocate-learning-project"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for path in ACTS:
        try:
            act_title, sections, stats = parse_act(fetch(path))
        except Exception as e:
            print(f"FAILED {path}: {e}")
            continue
        entries = to_entries(path, act_title, sections)
        out = Path(f"data/corpus_uk_{path.replace('/', '_')}.json")
        out.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
        dups = sum(1 for e in entries if "[" in e["number"])
        print(f"{act_title}: {len(entries)} sections kept | {stats['skipped_not_in_force']} repealed/"
              f"prospective skipped | {stats['skipped_empty']} empty skipped | "
              f"{dups} territorial variants -> {out.name}")
        time.sleep(1)  # be polite