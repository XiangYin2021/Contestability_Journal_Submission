"""Run the published experiments from this directory with explicit stage dependencies."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
J = Path("code/journal_experiments")
C = Path("code/case_studies")
R = Path("results/journal_experiments")
A_EFF = R / "effectiveness_acyclic_depth7_adam_lr0p01"
C_EFF = R / "effectiveness_cyclic_qe_adam_lr0p01"
PY = sys.executable
ACYCLIC = os.environ.get("EWQBAF_ACYCLIC_PYTHON", PY)
TABLE3 = os.environ.get("EWQBAF_TABLE3_PYTHON", PY)


def run(script, *args, python=PY):
    cmd = [python, str(script), *map(str, args)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def effectiveness():
    run(J / "run_effectiveness.py", "--output", A_EFF, python=ACYCLIC)
    run(J / "run_effectiveness_cyclic.py", "--output", C_EFF)
    run(J / "effectiveness_baseline_table.py", python=TABLE3)


def scalability():
    for family in ("acyclic", "cyclic"):
        interpreter = ACYCLIC if family == "acyclic" else PY
        first = R / f"scalability_{family}_qe_adam_lr0p01"
        retries = R / f"scalability_retries_{family}_qe_adam_lr0p01"
        data = R / "data" / ("trees" if family == "acyclic" else "cyclic")
        run(J / f"run_scalability_{family}.py", "--output", first, "--max-attempts", 1, python=interpreter)
        run(J / "run_scalability_retries.py", "--kind", family, "--source", first,
            "--data", data, "--output", retries, python=interpreter)
        run(J / "audit_scalability_retries.py", "--kind", family, "--results", retries, python=interpreter)


def robustness():
    for family in ("acyclic", "cyclic"):
        run(J / f"run_robustness_{family}.py", "--output", R / f"robustness_{family}_qe_adam_lr0p01",
            python=ACYCLIC if family == "acyclic" else PY)


def cases():
    run(J / "run_argllm_contestability.py", python=ACYCLIC)
    run(J / "make_argllm_case_figure.py")
    run(J / "make_argllm_case_figure.py", "--before-only", "--output", "figures/case1_intro_with_claim.png")
    run(C / "build_hu_liu_qbafs.py")
    run(C / "run_constrained_canon_contest.py")
    run(C / "draw_canon_qbaf.py")
    run(C / "run_neural_joint_contest.py")


def report(source):
    run(J / "paper_report.py", "--source", source)


def main():
    stages = {"effectiveness": effectiveness, "scalability": scalability,
              "robustness": robustness, "cases": cases,
              "gradients": lambda: run(J / "check_backends.py")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", *stages, "report", "verify"])
    parser.add_argument("--source", choices=["reference", "results"], default="reference",
                        help="Input to the standalone report stage.")
    args = parser.parse_args()
    if args.stage in ("all", "effectiveness", "robustness", "gradients"):
        sys.path.insert(0, str(ROOT / J))
        from generate_structures import prepare_effectiveness_trees
        prepare_effectiveness_trees(ROOT / "bags")
    if args.stage == "all":
        for task in stages.values():
            task()
        report("results")
        run(J / "verify_results.py")
    elif args.stage == "verify":
        run(J / "verify_results.py")
    elif args.stage == "report":
        report(args.source)
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
