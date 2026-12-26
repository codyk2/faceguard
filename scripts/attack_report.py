"""Summarise logged login attempts by attack_label.

Reads the `attempts` table that POST /api/login writes (data/faceguard.db by default,
FACEGUARD_DB overrides) and reports, per attack_label: number of attempts, count of each
decision, liveness pass rate, accept rate, mean similarity / similarity_min / P(fake).

Usage (from backend/):
    uv run python ../scripts/attack_report.py
    uv run python ../scripts/attack_report.py --db /path/to/faceguard.db
Outputs: report/attack_results.md, report/attack_results.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import _common as C

from app.schemas import Decision  # noqa: E402

REPORT_DIR = C.ROOT / "report"
DECISIONS = [d.value for d in Decision]
LABEL_ORDER = ["genuine", "l1_print", "l1_screen", "l2_replay", "other", "unlabeled"]


def load_attempts(db: Path) -> list[dict]:
    if not db.exists():
        return []
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        has = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='attempts'"
        ).fetchone()
        if not has:
            return []
        return [dict(r) for r in conn.execute("SELECT * FROM attempts ORDER BY id")]
    finally:
        conn.close()


def _mean(vals):
    v = [x for x in vals if x is not None]
    return round(sum(v) / len(v), 3) if v else None


def summarize(rows: list[dict]) -> list[dict]:
    labels = sorted({r["attack_label"] for r in rows},
                    key=lambda l: (LABEL_ORDER.index(l) if l in LABEL_ORDER else 99, l))
    out = []
    for label in labels:
        rs = [r for r in rows if r["attack_label"] == label]
        n = len(rs)
        row = {"attack_label": label, "attempts": n}
        for d in DECISIONS:
            row[d] = sum(r["decision"] == d for r in rs)
        row["accept_rate"] = round(row["ACCEPT"] / n, 3)
        row["liveness_pass_rate"] = round(sum(bool(r["liveness_passed"]) for r in rs) / n, 3)
        row["mean_similarity"] = _mean(r["similarity"] for r in rs)
        row["mean_similarity_min"] = _mean(r["similarity_min"] for r in rs)
        row["mean_fake_probability"] = _mean(r["fake_probability"] for r in rs)
        out.append(row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path,
                    default=Path(os.getenv("FACEGUARD_DB", C.DATA_DIR / "faceguard.db")))
    ap.add_argument("--out", type=Path, default=REPORT_DIR)
    args = ap.parse_args()

    rows = load_attempts(args.db)
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)

    cols = ["attack_label", "attempts", *DECISIONS, "accept_rate", "liveness_pass_rate",
            "mean_similarity", "mean_similarity_min", "mean_fake_probability"]
    with open(args.out / "attack_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        db_shown = Path(args.db).resolve().relative_to(C.ROOT)
    except ValueError:
        db_shown = Path(args.db).name  # keep local absolute paths out of committed reports
    md = [
        "# Login attempts by attack label",
        "",
        f"Generated {now} by `make attack-report` from `{db_shown}` ({len(rows)} attempts).",
        "",
    ]
    if not rows:
        md.append("No login attempts logged yet. Log some via the login page (choose an attack "
                  "label), then rerun `make attack-report`.")
    else:
        reasons: dict[str, dict[str, int]] = {}
        for r in rows:
            if not r["liveness_passed"]:
                d = reasons.setdefault(r["attack_label"], {})
                d[r["liveness_reason"] or "?"] = d.get(r["liveness_reason"] or "?", 0) + 1
        md += [
            "| label | attempts | " + " | ".join(DECISIONS) + " | accept rate | liveness pass | mean sim | mean sim_min | mean P(fake) |",
            "|---|---|" + "---|" * len(DECISIONS) + "---|---|---|---|---|",
        ]
        for s in summary:
            md.append(
                f"| {s['attack_label']} | {s['attempts']} | "
                + " | ".join(str(s[d]) for d in DECISIONS)
                + f" | {s['accept_rate']:.0%} | {s['liveness_pass_rate']:.0%} | {s['mean_similarity']} | "
                f"{s['mean_similarity_min']} | {s['mean_fake_probability']} |"
            )
        md += ["", "Liveness failure reasons:", ""]
        for label, d in reasons.items():
            md.append(f"- **{label}**: " + ", ".join(f"{k} x{v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])))
    md.append("")
    (args.out / "attack_results.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"wrote {args.out / 'attack_results.md'} and {args.out / 'attack_results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
