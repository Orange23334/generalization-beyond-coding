#!/usr/bin/env python3
"""Load InsightBench's tables into Postgres and write DataSTORM's per-instance domain directories.

DataSTORM's InsightBench runs query "per-instance flag-{i} tables loaded into a Postgres database
named insight_bench" (eval/insight_bench_ablation/README.md) through a datatalk domain
`insight_bench/insight_bench_{i}`. Neither the loader nor the domain files are released, so this
script builds both from the SAME CSVs the coding agent's tasks stage (the benchmark adapter's
pinned source cache):

  <pg>  table "flag_{i}"          <- data/notebooks/csvs/flag-{i}.csv           (always)
        table "flag_{i}_sysuser"  <- data/notebooks/csvs/flag-{i}-sysuser.csv   (9 instances)
  <domains>/insight_bench/insight_bench_{i}/
        db_details.json                 {"db_type": "postgres", "database_name": "insight_bench"}
        _lookup_table.csv               table_name,id_field_name,type,table_CREATE_command
        domain_specific_instructions.csv header only (no domain rules; the released run had none
                                         we can see, and adding any would be our authorship)

Column types are inferred with pandas (int -> BIGINT, float -> DOUBLE PRECISION, bool -> BOOLEAN,
parseable datetimes -> TIMESTAMP, else TEXT) and every identifier is double-quoted, which is what
the released SQL prompt tells the model to expect of PostgreSQL. The CREATE command in the lookup
table carries no comment beyond the source file name: the flag's `dataset_description` is withheld
because the coding agent is not given it either (the benchmark's dataset_adapter.py explains why).

    insightbench_pg_load.py --only 1,2,3      # or --all
Environment: DATASTORM_PG_HOST/PORT/USER (default 127.0.0.1 / 5439 / the current user), PGPASSWORD
if needed; the loading role must own the database. INSIGHTBENCH_SOURCE_CACHE is the folder that
holds the unpacked insight-bench release (default: the benchmark adapter's own cache);
DATATALK_DOMAINS_ROOT defaults to AGENT_DIR/datatalk_domains. Each flag's table(s) are granted
SELECT only to that flag's own login role ds_flag_{i} (created if absent), which datastorm_run.py
connects as for instance flag-{i}; nothing is granted to the shared select_user. Treat the per-flag
grants as a convention that holds because datastorm_run.py pins the connection role, not as an
enforced boundary, unless the cluster's pg_hba.conf authenticates the roles: under `trust` any
process that reaches the server may connect as any role.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from compare.paths import DATASETS  # noqa: E402

CACHE = Path(os.environ.get("INSIGHTBENCH_SOURCE_CACHE") or DATASETS / "insightbench")
SRC = CACHE / "insight-bench-33c27c1282cb7ed73267d36fb84e27b6ea8aac2b"
DOMAINS = Path(os.environ.get("DATATALK_DOMAINS_ROOT") or Path(os.environ["AGENT_DIR"]) / "datatalk_domains")
PG_ADMIN = os.environ.get("DATASTORM_PG_USER") or getpass.getuser()
DB = "insight_bench"


def pg_type(series: pd.Series) -> str:
    s = series.dropna()
    if s.empty:
        return "TEXT"
    if pd.api.types.is_bool_dtype(s):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(s):
        return "BIGINT"
    if pd.api.types.is_float_dtype(s):
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "TIMESTAMP"
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        sample = s.astype(str).head(200)
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except Exception:                                    # noqa: BLE001
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() > 0.95 and sample.str.contains(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}", regex=True).mean() > 0.95:
            return "TIMESTAMP"
    return "TEXT"


def qi(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def psql(sql: str, *, db: str = DB) -> str:
    env = dict(os.environ)
    cmd = ["psql", "-h", os.environ.get("DATASTORM_PG_HOST", "127.0.0.1"), "-p", os.environ.get("DATASTORM_PG_PORT", "5439"),
           "-U", PG_ADMIN, "-d", db, "-v", "ON_ERROR_STOP=1", "-q", "-tA", "-c", sql]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"psql failed: {r.stderr.strip()[:400]}\nSQL: {sql[:300]}")
    return r.stdout.strip()


def load_table(csv_path: Path, table: str, role: str) -> tuple[str, int]:
    df = pd.read_csv(csv_path, low_memory=False)
    cols = [(c, pg_type(df[c])) for c in df.columns]
    ddl = f"CREATE TABLE {qi(table)} (\n" + ",\n".join(f"    {qi(c)} {t}" for c, t in cols) + "\n);"
    psql(f"DROP TABLE IF EXISTS {qi(table)};")
    psql(ddl)
    # \copy from the CSV as text; Postgres parses numbers/timestamps by the declared types.
    # Empty strings become NULL (CSV NULL ''), which is how pandas read them too.
    copy = (f"\\copy {qi(table)} FROM '{csv_path}' WITH (FORMAT csv, HEADER true, NULL '')")
    env = dict(os.environ)
    cmd = ["psql", "-h", os.environ.get("DATASTORM_PG_HOST", "127.0.0.1"), "-p", os.environ.get("DATASTORM_PG_PORT", "5439"),
           "-U", PG_ADMIN, "-d", DB, "-v", "ON_ERROR_STOP=1", "-q", "-c", copy]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        # A column typed TIMESTAMP/BIGINT by a 200-row sample may hold an odd value further down:
        # fall back to TEXT for every non-numeric column and retry once.
        cols2 = [(c, t if t in ("BIGINT", "DOUBLE PRECISION", "BOOLEAN") else "TEXT") for c, t in cols]
        ddl = f"CREATE TABLE {qi(table)} (\n" + ",\n".join(f"    {qi(c)} {t}" for c, t in cols2) + "\n);"
        psql(f"DROP TABLE IF EXISTS {qi(table)};"); psql(ddl)
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"\\copy failed for {table}: {r.stderr.strip()[:400]}")
    # Per-instance isolation (one clean environment per question): the agent's login
    # role for flag-{i} is ds_flag_{i}, and it alone is granted this flag's table(s). Nothing is
    # granted to the shared select_user (it could read every flag's table).
    psql(f"DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') "
         f"THEN CREATE ROLE {qi(role)} LOGIN; END IF; END $$;")
    psql(f"GRANT CONNECT ON DATABASE {qi(DB)} TO {qi(role)};")
    psql(f"GRANT SELECT ON {qi(table)} TO {qi(role)};")
    n = int(psql(f"SELECT count(*) FROM {qi(table)};"))
    if n != len(df):
        raise RuntimeError(f"{table}: loaded {n} rows, CSV has {len(df)}")
    return ddl, n


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--only", help="comma-separated flag numbers (1-based)")
    g.add_argument("--all", action="store_true")
    a = ap.parse_args()
    flags = [int(x) for x in a.only.split(",")] if a.only else list(range(1, 101))
    out = []
    for i in flags:
        d = json.loads((SRC / "data" / "notebooks" / f"flag-{i}.json").read_text(encoding="utf-8"))
        tables = [(SRC / d["dataset_csv_path"], f"flag_{i}")]
        if d.get("user_dataset_csv_path"):
            tables.append((SRC / d["user_dataset_csv_path"], f"flag_{i}_sysuser"))
        rows = []
        for csv_path, table in tables:
            ddl, n = load_table(csv_path, table, f"ds_flag_{i}")
            rows.append({"table_name": table, "id_field_name": "", "type": "table",
                         "table_CREATE_command": f"-- loaded from {csv_path.name}\n{ddl}"})
            print(f"  flag-{i}: {table} <- {csv_path.name} ({n} rows, {ddl.count(chr(10))-1} columns)", flush=True)
        dom = DOMAINS / "insight_bench" / f"insight_bench_{i}"
        dom.mkdir(parents=True, exist_ok=True)
        (dom / "db_details.json").write_text(json.dumps({"db_type": "postgres", "database_name": DB}, indent=2) + "\n")
        with (dom / "_lookup_table.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["table_name", "id_field_name", "type", "table_CREATE_command"])
            w.writeheader(); w.writerows(rows)
        (dom / "domain_specific_instructions.csv").write_text("table_name,instruction,report_controller_flag\n")
        out.append({"flag": i, "tables": [r["table_name"] for r in rows], "goal": d["metadata"]["goal"]})
    print(json.dumps({"loaded": len(out), "domains_root": str(DOMAINS)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
