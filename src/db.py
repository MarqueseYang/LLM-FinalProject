"""Read-only SQLite execution and comparison of complete result tables."""
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time

import sqlglot
from sqlglot import exp


@dataclass
class Result:
    columns: tuple
    rows: list
    ordered: bool

    def preview(self):
        return {"columns": self.columns, "rows": self.rows[:3], "row_count": len(self.rows)}


def connect(path):
    uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=2)
    con.execute("PRAGMA query_only=ON")
    return con


def schema(path, max_values=10):
    """CREATE statements, plus the distinct values of low-cardinality text columns as SQL
    comments, so the model filters on real category values instead of guessing them."""
    with closing(connect(path)) as con:
        objects = [(name, sql) for name, sql in con.execute(
            "SELECT name, sql FROM sqlite_schema WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name") if sql]
        parts = []
        for name, sql in objects:
            parts.append(sql)
            if not max_values:
                continue
            try:
                cols = con.execute(f'PRAGMA table_info("{name}")').fetchall()
            except sqlite3.Error:
                continue
            for col in cols:
                cname, ctype = col[1], (col[2] or "").upper()
                if any(t in ctype for t in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC")):
                    # Numeric range, so thresholds for vague terms ("large") are on the data's scale.
                    if col[5] or cname.lower() == "id" or cname.lower().endswith("_id"):
                        continue  # skip keys
                    try:
                        lo, hi, avg = con.execute(
                            f'SELECT MIN("{cname}"), MAX("{cname}"), AVG("{cname}") FROM "{name}"').fetchone()
                    except sqlite3.Error:
                        continue
                    if lo is not None:
                        parts.append(f"-- {name}.{cname} range: min {lo}, max {hi}, mean {avg:.6g}")
                    continue
                if ctype and not any(t in ctype for t in ("CHAR", "TEXT", "CLOB")):
                    continue
                try:
                    vals = [r[0] for r in con.execute(
                        f'SELECT DISTINCT "{cname}" FROM "{name}" WHERE "{cname}" IS NOT NULL '
                        f'LIMIT {max_values + 1}')]
                except sqlite3.Error:
                    continue
                if vals and len(vals) <= max_values and all(isinstance(v, str) for v in vals):
                    parts.append(f"-- {name}.{cname} values: " + ", ".join(repr(v) for v in vals))
        return "\n".join(parts)


def authorize(action, arg1, arg2, database, source):
    if action in {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in {
        "load_extension", "readfile", "writefile", "fts3_tokenizer"
    }:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute(path, sql, timeout=2.0, max_rows=10000):
    parsed = sqlglot.parse(sql, read="sqlite")
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Query):
        raise ValueError("Expected one SELECT or WITH ... SELECT")
    deadline = time.monotonic() + timeout
    with closing(connect(path)) as con:
        con.set_authorizer(authorize)
        con.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            raise ValueError(f"Result exceeds {max_rows} rows; comparison unavailable")
        return Result(tuple(col[0] for col in cur.description), rows, bool(parsed[0].args.get("order")))


def numeric(x):
    return isinstance(x, (int, float))


def near(a, b, tol):
    # Subtract integers directly to retain precision for large integer IDs.
    return a == b or (numeric(a) and numeric(b) and abs(a-b) <= tol)


def near_row(a, b, tol):
    return all(near(x, y, tol) for x, y in zip(a, b))


def groups(rows):
    out = defaultdict(list)
    for row in rows:
        key = tuple((0,) if numeric(x) else (1, x) for x in row)
        out[key].append(tuple(x for x in row if numeric(x)))
    return out


def match_numeric(left, right, tol):
    if Counter(left) == Counter(right):
        return True
    if len(left[0]) == 1:
        return all(near(a[0], b[0], tol) for a, b in zip(sorted(left), sorted(right)))
    # Only rare fuzzy multi-column groups require bipartite matching.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    from bisect import bisect_left, bisect_right
    right = sorted(right)
    first = [r[0] for r in right]
    cols, starts = [], [0]
    for a in left:
        lo = bisect_left(first, a[0]-tol)
        hi = bisect_right(first, a[0]+tol)
        cols.extend(j for j in range(lo, hi) if near_row(a, right[j], tol))
        if len(cols) == starts[-1]:
            return False
        starts.append(len(cols))
    graph = csr_matrix(([1]*len(cols), cols, starts), shape=(len(left), len(right)))
    return bool((maximum_bipartite_matching(graph, perm_type="column") >= 0).all())


def equivalent(a, b, *, ordered, tol=1e-6):
    if len(a.columns) != len(b.columns) or len(a.rows) != len(b.rows):
        return False
    if ordered:
        return all(near_row(x, y, tol) for x, y in zip(a.rows, b.rows))
    if Counter(a.rows) == Counter(b.rows):
        return True
    left, right = groups(a.rows), groups(b.rows)
    return left.keys() == right.keys() and all(
        len(rows) == len(right[key]) and match_numeric(rows, right[key], tol)
        for key, rows in left.items()
    )


def clusters(results):
    grouped = []
    for i, result in enumerate(results):
        for group in grouped:
            # Absolute tolerance is not transitive. Require agreement with every member.
            if all(equivalent(result, results[j], ordered=result.ordered or results[j].ordered)
                   for j in group):
                group.append(i)
                break
        else:
            grouped.append([i])
    return sorted(grouped, key=lambda g: -len(g))  # Stable tie: earliest generated.
