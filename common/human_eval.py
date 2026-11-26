"""results/human_eval.csv - one file for both human evaluations (Sections 3.3 and 3.5).

Rows:   section = "diffusion_blind" (item = sheet number 1..40) or "rag" (item = qid)
Columns per member:  <m>_label, <m>_correct (diffusion);  <m>_supported, <m>_correct (rag)

This project has a single member. To add a second rater, append "member2" to MEMBERS,
give them a copy of the label sheet, and re-run the two `score` commands.
"""

import csv

from common.paths import HUMAN, RESULTS

MEMBERS = ("member1",)
CSV_PATH = RESULTS / "human_eval.csv"


def columns():
    cols = ["section", "item", "truth"]
    for m in MEMBERS:
        cols += [f"{m}_label", f"{m}_correct", f"{m}_supported"]
    return cols


def read_rows():
    if not CSV_PATH.exists():
        return []
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_section(section: str, rows: list[dict]) -> None:
    """Replace all rows of `section` in human_eval.csv, keep the other section."""
    kept = [r for r in read_rows() if r["section"] != section]
    cols = columns()
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in kept + [{"section": section, **r} for r in rows]:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"updated {CSV_PATH} ({section}: {len(rows)} rows)")


def label_sheet_path(section: str, member: str):
    return HUMAN / f"{section}_labels_{member}.csv"


def write_label_template(section: str, items: list, fields: list[str]) -> None:
    for m in MEMBERS:
        path = label_sheet_path(section, m)
        if path.exists():
            print(f"kept existing {path} (delete it to start over)")
            continue
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item", *fields])
            for it in items:
                w.writerow([it, *[""] * len(fields)])
        print(f"fill in: {path}")


def read_labels(section: str, member: str) -> dict:
    path = label_sheet_path(section, member)
    with path.open(newline="", encoding="utf-8") as f:
        rows = {r["item"]: r for r in csv.DictReader(f)}
    missing = [k for k, r in rows.items() if any(v.strip() == "" for kk, v in r.items() if kk != "item")]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} rows not filled in yet (e.g. items {missing[:5]})")
    return rows
