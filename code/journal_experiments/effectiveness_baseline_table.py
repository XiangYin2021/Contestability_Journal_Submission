"""Time full Adam, three attribution ablations with Adam, and uniform search.

Run after the acyclic and cyclic effectiveness tasks have produced their target files:
python code/journal_experiments/effectiveness_baseline_table.py
"""
import argparse
import itertools
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from qe_ablation import ARCHIVES, BUDGET, DELTA, RESULTS, ROOT, SCOPES, save_rows
from qe_ablation import canonical, qe_value_grad, read_csv, restart_points, search, topology
from cyclic_experiment_common import cycle_breaking_target
from table3_results import SEEDS, RATE, ATTEMPTS, MAIN, summarize, write_table
from unified_contestability import load_bags, solved_delta


OUT = RESULTS / "qe_effectiveness_adam_three_seeds"


def uniform_attempt(x0, args, active, initial, goal, rng):
    x = x0.copy()
    for trial in range(1, BUDGET + 1):
        x[active] = rng.random(x[active].size)
        s, _, ok = qe_value_grad(x, *args, False)
        if ok and solved_delta(initial, s, goal, DELTA):
            return x, s, trial, 0, "solved"
    return x, s, BUDGET, 0, "draw_budget"


def measure(graph, args, family_index, i, scope, reference, endpoints, method, seed):
    start = perf_counter_ns()
    x0 = np.r_[graph.base_scores, graph.edge_weights]
    n = len(graph.names)
    active = {"base":slice(None, n), "edge":slice(n, None), "joint":slice(None)}[scope]
    initial, _, converged = qe_value_grad(x0, *args, False)
    assert converged
    goal = float(reference["desired_strength"])
    scope_index = SCOPES.index(scope)
    stream = [seed, family_index, i, scope_index]
    points = restart_points(graph, args[4], scope, endpoints, i,
                            rng=np.random.default_rng([*stream, 0]))
    total_steps = 0
    for attempt in range(1, ATTEMPTS + 1):
        rng = np.random.default_rng(stream if attempt == 1 else [*stream, attempt])
        if method == "uniform":
            # Each attempt draws a fresh independent block of uniform candidates.
            x, s, steps, _, reason = uniform_attempt(x0, args, active, initial, goal, rng)
        else:
            point = x0 if attempt == 1 else next(points)
            x, s, steps, _, reason = search(point, args, scope, initial, goal, method, RATE, rng)
        success = reason == "solved"
        total_steps += steps
        if attempt == 1:
            first_ok, first_steps = success, steps
            first_x, first_strength = x, s
            first_seconds = (perf_counter_ns()-start) / 1e9
        if success:
            break
    d = x-x0
    l1 = np.linalg.norm(d, 1) if success else None
    l2 = np.linalg.norm(d) if success else None
    seconds = (perf_counter_ns()-start) / 1e9
    # All verification and CSV output are outside the measured duration.
    cyclic = bool(family_index)
    assert abs(initial-float(reference["initial_strength"])) < 1e-12
    for point, strength, valid in ((first_x, first_strength, first_ok), (x, s, success)):
        assert np.all((0 <= point) & (point <= 1))
        assert scope != "base" or np.array_equal(point[n:], x0[n:])
        assert scope != "edge" or np.array_equal(point[:n], x0[:n])
        checked, _ = canonical(graph, point, cyclic)
        assert abs(checked-strength) < 1e-11 and solved_delta(initial, checked, goal, DELTA) == valid
        if attempt == 1:
            break
    first_d = first_x-x0
    return dict(family="cyclic" if cyclic else "acyclic", instance=reference["instance"], scope=scope,
                method=method, seed=seed, first_ok=int(first_ok), valid=int(success), attempts=attempt,
                initial=initial, target=goal, final_strength=s, reason=reason,
                first_steps=first_steps, total_steps=total_steps, first_strength=first_strength,
                first_l1=np.linalg.norm(first_d, 1) if first_ok else None,
                first_l2=np.linalg.norm(first_d) if first_ok else None, l1=l1, l2=l2,
                first_seconds=first_seconds, runtime_seconds=seconds)


def verify_first(r, reference):
    if r["method"] == "adam":
        assert r["valid"] == r["first_ok"] == 1 and r["first_steps"] == int(reference["iterations"])
        for k in ("l1","l2"):
            assert abs(r[k]-float(reference[k+"_distance"])) < 1e-7
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Continue from the last verified checkpoint.")
    resume = parser.parse_args().resume
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    jobs = list(itertools.product(MAIN, SEEDS))
    order = random.Random(6724)
    rows = []
    finished = set()
    if resume and (OUT/"runs.csv").exists():
        for r in read_csv(OUT/"runs.csv"):
            for col in ("first_ok","valid","attempts","first_steps","total_steps"):
                r[col] = int(r[col])
            for col in ("initial","target","final_strength","first_strength","first_l1","first_l2",
                        "l1","l2","first_seconds","runtime_seconds"):
                r[col] = float(r[col]) if r[col] else None
            r["seed"] = int(r["seed"]) if r["seed"] else None
            rows.append(r)
        finished = {(r["family"], r["instance"]) for r in rows}
        assert len(rows) == len(finished) * len(jobs) * len(SCOPES)
        print(f"Loaded {len(finished)} completed instances", flush=True)
    with threadpool_limits(limits=1):
        for family_index,(family, archive) in enumerate(ARCHIVES.items()):
            refs = {(r["instance"],r["scope"]):r for r in read_csv(RESULTS/archive) if r["semantics"]=="qe"}
            names = sorted({name for name,_ in refs},key=lambda name:int(Path(name).stem.rsplit("_",1)[1]))
            assert len(names)==100
            folder = ROOT/"bags" if family=="acyclic" else RESULTS/"data/cyclic/n100"
            for i,(path,graph) in enumerate(load_bags([folder/name for name in names],2026)):
                if (family,path.name) in finished:
                    for _ in SCOPES:
                        order.shuffle(jobs)
                    continue
                args = topology(graph,bool(family_index))
                x0 = np.r_[graph.base_scores,graph.edge_weights]
                # Warm both compiled signatures and verify the exact QE evaluator.
                forward = qe_value_grad(x0,*args,False)[0]
                s,g,ok = qe_value_grad(x0,*args)
                check,exact_g = canonical(graph,x0,bool(family_index),True)
                assert ok and abs(s-check)<1e-12 and forward==s and np.allclose(g,exact_g,atol=1e-12)
                endpoints = cycle_breaking_target(graph,args[4],"qe",order_seed=31415+i) if family_index else None
                for scope in SCOPES:
                    reference = refs[path.name,scope]
                    order.shuffle(jobs)
                    for method,seed in jobs:
                        row = measure(graph,args,family_index,i,scope,reference,endpoints,method,seed)
                        verify_first(row,reference)
                        rows.append(row)
                if (i+1)%10==0:
                    print(f"{family} {i+1}/100",flush=True)
                    save_rows(OUT/"runs.csv",rows)
    assert len(rows) == len({(r["family"],r["scope"],r["instance"],r["method"],r["seed"]) for r in rows}) == 9000
    summary = summarize(rows)
    save_rows(OUT/"summary.csv",summary)
    write_table(summary, OUT / "effectiveness_table.tex")


if __name__ == "__main__":
    main()
