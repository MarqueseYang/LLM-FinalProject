from dataclasses import dataclass, field
import re
import sqlite3

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError
from db import clusters, execute, schema

STRATEGIES = ("S0", "S1", "S2", "S3", "S4", "S5-AND", "S5-OR")


@dataclass
class Trace:
    status: str
    reason: str
    drafts: list = field(default_factory=list)
    results: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    history: list = field(default_factory=list)


def all_zero(res):
    """A single aggregate row of 0/NULL (e.g. COUNT(*) = 0) usually means an off-scale filter."""
    return len(res.rows) == 1 and all(v in (0, None) for v in res.rows[0])


def context(path, domain, question):
    return {"question": question, "domain": domain, "schema": schema(path),
            "domain_instruction": {
                "banking": "Respect loan status, amount and date definitions.",
                "retail": "Respect order status, paid versus gross revenue, and returns."
            }.get(domain.lower(), "Use the supplied schema and explicit business terms.")}


def prepare(model, path, ctx, n=5, rounds=2):
    if not 0 <= rounds <= 2 or n < 1:
        raise ValueError("Expected n >= 1 and 0 to 2 revision rounds")
    gate = model.gate(ctx)
    if not gate.answerable:
        return Trace("unanswerable", gate.reason)
    trace = Trace("ok", gate.reason)
    initial = model.generate(ctx, n)
    if len(initial) != n:
        raise ValueError(f"Generator returned {len(initial)} candidates, expected {n}")
    for candidate_id, draft in enumerate(initial):
        accepted = None
        for attempt in range(rounds+1):
            entry = {"id": candidate_id, "attempt": attempt, **draft.model_dump()}
            trace.history.append(entry)
            try:
                res = execute(path, draft.sql)
                entry["preview"] = res.preview()
                accepted = draft, res
                if res.rows and not all_zero(res):
                    break
                observation = ("Query ran successfully and returned zero rows." if not res.rows else
                               "Query ran successfully but every value is 0 or NULL; check filters and thresholds "
                               "against the listed value ranges.")
            except (sqlite3.Error, SqlglotError, ValueError) as e:
                observation = str(e)
                entry["error"] = observation
            if attempt < rounds:
                revised = model.revise(ctx, draft, observation)
                if revised == draft:
                    break
                draft = revised
        if accepted:
            draft, result = accepted
            keep = model.verify(ctx, draft)
            trace.history.append({"id": candidate_id, "verified_sql": draft.sql, "keep": keep})
            if keep:
                trace.drafts.append(draft)
                trace.results.append(result)
    trace.groups = clusters(trace.results)
    if not trace.groups:
        trace.status = "generation_failed"
        trace.reason = "No candidate passed both SQLite execution and verification."
    return trace


def decision(strategy, sizes, k, self_ask=None, taxonomy_ask=None):
    if not sizes:
        return False
    if strategy == "S0":
        return False
    if strategy == "S1":
        return True
    if strategy == "S2":
        if self_ask is None:
            raise ValueError("S2 judgment missing")
        return self_ask
    disagreement = max(sizes) < k
    if strategy == "S4":
        return disagreement
    if taxonomy_ask is None:
        raise ValueError("S3 judgment missing")
    if strategy == "S3":
        return taxonomy_ask
    if strategy == "S5-AND":
        return taxonomy_ask and disagreement
    if strategy == "S5-OR":
        return taxonomy_ask or disagreement
    raise ValueError(strategy)


def options(trace, previews=True):
    # Preserve different interpretations even when their results happen to agree.
    out, seen = [], set()
    for group_id, group in enumerate(trace.groups):
        for idx in group:
            draft = trace.drafts[idx]
            key = (group_id, draft.interpretation.casefold().strip(), tuple(draft.assumptions))
            if key in seen:
                continue
            seen.add(key)
            option = {"candidate": idx, "label": draft.interpretation, "assumptions": draft.assumptions}
            if previews:
                option["preview"] = trace.results[idx].preview()
            out.append(option)
    return out


def _sql_parts(sql):
    """Clauses of a single SELECT, one string each, e.g. ['show COUNT(*)', 'FROM loans', 'amount > 20000']."""
    q = parse_one(sql, read="sqlite")
    if not isinstance(q, exp.Select):
        raise ValueError("not a plain SELECT")
    parts = ["show " + e.sql("sqlite") for e in q.expressions]
    source = q.args.get("from") or q.args.get("from_")
    if source:
        parts.append(source.sql("sqlite"))
    parts += [j.sql("sqlite") for j in q.args.get("joins") or []]
    where = q.args.get("where")
    if where:
        cond = where.this
        parts += [c.sql("sqlite") for c in (cond.flatten() if isinstance(cond, exp.And) else [cond])]
    for key in ("group", "having", "order", "limit"):
        if q.args.get(key):
            parts.append(q.args[key].sql("sqlite"))
    return parts


def short_labels(trace, opts, limit=120):
    """For a clarifying question: only the part of each option's SQL that differs from the others.

    'amount > 20000' rather than a full sentence; falls back to the option's own wording when the
    queries cannot be compared clause by clause (for example nested queries).
    """
    try:
        parts = [_sql_parts(trace.drafts[o["candidate"]].sql) for o in opts]
    except (SqlglotError, ValueError):
        return [o["label"] for o in opts]
    common = set.intersection(*map(set, parts)) if parts else set()
    labels = []
    for p, o in zip(parts, opts):
        diff = "; ".join(x for x in dict.fromkeys(p) if x not in common)
        labels.append(diff if diff and len(diff) <= limit else o["label"])
    return labels


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def clarify_options(trace):
    """The options a person sees: one per distinct choice, labelled by what differs, numbers in order.

    Returns a list of (option, short_label). Options whose labels all contain numbers are sorted by
    them (e.g. amount > 15000, > 20000, > 25000); otherwise the cluster order is kept.
    """
    opts = options(trace, previews=False)
    labels = short_labels(trace, opts)
    pairs = [(o, l) for i, (o, l) in enumerate(zip(opts, labels)) if l not in labels[:i]]
    if pairs and all(_NUMBER.search(l) for _, l in pairs):
        pairs.sort(key=lambda p: (_NUMBER.sub("#", p[1]), [float(x) for x in _NUMBER.findall(p[1])]))
    return pairs
