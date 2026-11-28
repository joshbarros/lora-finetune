from __future__ import annotations


def keyword_recall(expected: str, actual: str) -> float:
    e = set(expected.lower().split())
    a = set(actual.lower().split())
    if not e:
        return 1.0
    return len(e & a) / len(e)


def score_records(records: list[dict]) -> dict:
    """records: [{expected, actual}] -> mean keyword recall + pass rate at 0.5."""
    if not records:
        return {"mean_recall": 0.0, "pass_rate": 0.0, "n": 0}
    recalls = [keyword_recall(r["expected"], r["actual"]) for r in records]
    passed = sum(1 for x in recalls if x >= 0.5)
    return {
        "mean_recall": round(sum(recalls) / len(recalls), 3),
        "pass_rate": round(passed / len(recalls), 3),
        "n": len(recalls),
    }
