"""Compare a fresh run with the recorded paper run, pairing individual tasks."""
import csv
from math import isclose
from pathlib import Path

IDENTIFIERS = ("family", "semantics", "scope", "method", "seed", "instance", "epsilon",
               "dataset", "depth", "source_index", "attempt_budget", "dataset_row_index_zero_based")


def agrees(a, b):
    if a == b:
        return True
    try:
        return isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    except (ValueError, TypeError):
        return False


def compare(reference, actual):
    with reference.open(newline="", encoding="utf-8") as archived, actual.open(newline="", encoding="utf-8") as fresh:
        expected, measured = csv.DictReader(archived), csv.DictReader(fresh)
        fields = [key for key in expected.fieldnames if "seconds" not in key and "runtime" not in key]
        keys = [key for key in IDENTIFIERS if key in fields]
        def task(row):
            return tuple(row[key] for key in keys)
        old = sorted(expected, key=task)
        new = sorted(measured, key=task)
        if len(old) != len({task(row) for row in old}):
            raise ValueError(f"Non-unique identifiers in {reference}")
        if len(old) != len(new):
            raise ValueError(f"Expected {len(old)} rows in {actual}, found {len(new)}")
        for a, b in zip(old, new):
            for field in fields:
                if not agrees(a[field], b[field]):
                    raise ValueError(f"{actual}: {task(a)}, {field}: {b[field]} vs {a[field]}")
        print(f"{len(old):5} matched rows  {actual}")


def main():
    source = Path("reference")
    files = sorted((source / "journal_experiments").glob("*/*runs.csv"))
    files += sorted((source / "journal_experiments").glob("scalability_retries_*/cumulative_validity.csv"))
    files += [source/"argllm_contestability/cases.csv", source/"neural_joint_contest/independent_repairs.csv"]
    for ref in files:
        compare(ref, Path("results") / ref.relative_to(source))
    import json
    ref = source / "hu_liu_qbafs/canon_fixed_preference_contest.json"
    measured = json.loads((Path("results")/ref.relative_to(source)).read_text())
    for key in ("iterations", "success", "fixed_preferences", "fixed_values_preserved",
                "final_strength", "initial_strength_after_user_fix"):
        if not agrees(json.loads(ref.read_text())[key], measured[key]):
            raise ValueError(f"Canon result differs for {key}")
    print("Canon fixed-preference result matched.")


if __name__ == "__main__":
    main()
