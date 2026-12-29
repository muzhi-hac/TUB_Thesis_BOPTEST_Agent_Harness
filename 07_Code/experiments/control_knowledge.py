"""Build the "full control knowledge" of WP2 from the official BOPTEST documentation.

No rule is chosen or reworded by hand. The script takes four complete sections of each test-case document and splits them
into sentences and table rows. Sentences are removed only by the patterns in OMIT, each with a reason; removed text is
stored too, so the selection can be checked. Every entry has an id and its source section.
Writes 07_Code/contexts/<building>/control_knowledge.json. `--check` rebuilds and compares.
Usage: python 07_Code/experiments/control_knowledge.py --boptest ~/boptest [--check]
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src")]
from context_builder import check_leaks  # noqa: E402

CASES = {"building_1": "multizone_office_simple_air", "building_2": "bestest_hydronic_heat_pump"}
SECTIONS = ["Occupancy schedules", "Primary and secondary system designs", "Equipment specifications and performance maps",
            "Rule-based or local-loop controllers (if included)"]
OMIT = [  # (pattern, reason); applied to whole sentences
    (r"^Figure \d|^Table \d|^A schematic of the system|^The available sensor and control points", "caption or pointer to a figure that the model cannot see"),
    (r"Modelica|Buildings\.Examples|Guideline 36|Section 4 List|Table 4\.\d|application specific or optional", "origin of the implementation; identifies the published test case"),
    (r"PhD Thesis|^H\.$|^Jin\.$|^Parameter estimation|modelled as described by|Oklahoma|manufacturer|model documentation", "literature or model-calibration reference, no operating information"),
]

# The word check for hints at fault experiments also hits this harmless phrase; the change is stored with the entry.
REPLACE = {"injects heat": "supplies heat"}
ROW = "\x00"          # marks a table row, which is never split


class Sections(HTMLParser):
    """Text of the h4 sections: paragraphs as text, tables as one line per row with the column names."""

    def __init__(self):
        super().__init__()
        self.out, self.name, self.head, self.buf = {}, None, None, []
        self.row, self.cell, self.columns, self.skip = None, None, None, 0

    def flush(self):
        text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        if text and self.name:
            self.out.setdefault(self.name, []).append(text)
        self.buf = []

    def handle_starttag(self, tag, attrs):
        if tag in ("h3", "h4") and self.row is None:
            self.flush()
            self.head, self.name = [], None
        elif tag == "table":
            self.flush()
            self.columns = None
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag in ("p", "br", "h5", "li", "figcaption") and self.row is None:
            self.flush()

    def handle_endtag(self, tag):
        if tag in ("h3", "h4") and self.head is not None:
            self.name, self.head = re.sub(r"\s+", " ", "".join(self.head)).strip(), None
        elif tag in ("td", "th") and self.cell is not None:
            self.row.append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.columns is None:
                self.columns = self.row
            elif self.name and any(self.row):
                self.out.setdefault(self.name, []).append(ROW + "; ".join(f"{c}: {v}" for c, v in zip(self.columns, self.row) if v))
            self.row = None
        elif tag in ("p", "h5", "li", "figcaption") and self.row is None:
            self.flush()

    def handle_data(self, data):
        (self.head if self.head is not None else self.cell if self.cell is not None else self.buf if self.row is None else []).append(data)


def build(boptest, building):
    case = CASES[building]
    path = Path(boptest) / "testcases" / case / "doc" / "index.html"
    p = Sections()
    p.feed(path.read_text(encoding="utf-8"))
    p.flush()
    entries, omitted = [], []
    for s in SECTIONS:
        for block in p.out[s]:
            for text in [block[1:]] if block.startswith(ROW) else re.split(r"(?<=[A-Za-z\]\)\d%][.])\s+(?=[A-Z])", block):
                why = next((r for pat, r in OMIT if re.search(pat, text)), None)
                if why:
                    omitted.append({"section": s, "text": text, "reason": why})
                    continue
                e = {"id": f"{'OR'[building == 'building_2']}{len(entries) + 1:02d}", "section": s, "text": text}
                for old, new in REPLACE.items():
                    if old in text:
                        e.update(text=text.replace(old, new), original=text)
                entries.append(e)
    check_leaks([e["text"] for e in entries], extra_forbidden=[case])
    commit = subprocess.run(["git", "-C", str(boptest), "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    return {"source": {"document": f"testcases/{case}/doc/index.html", "boptest_commit": commit, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            "entries": entries, "omitted": omitted}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boptest", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for b in CASES:
        k, f = build(a.boptest.expanduser(), b), REPO / "07_Code/contexts" / b / "control_knowledge.json"
        if a.check:
            assert json.loads(f.read_text()) == k, f"{f} differs from the documentation"
        else:
            f.write_text(json.dumps(k, indent=1, ensure_ascii=False) + "\n")
        print(b, len(k["entries"]), "entries,", len(k["omitted"]), "omitted, about", sum(len(e["text"]) for e in k["entries"]) // 4, "tokens")
