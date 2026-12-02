"""QE evaluation and projected Adam updates used for Table 3."""
import csv
from pathlib import Path
import numpy as np
from numba import njit
from cyclic_contestability import evaluate_cyclic
from cyclic_experiment_common import cyclic_restart
from unified_contestability import evaluate_strength, strength_and_gradients, topological_order, solved_delta, intervention_extreme

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "journal_experiments"
ARCHIVES = {
    "acyclic": "effectiveness_acyclic_depth7_adam_lr0p01/effectiveness_runs.csv",
    "cyclic": "effectiveness_cyclic_qe_adam_lr0p01/effectiveness_cyclic_runs.csv",
}
SCOPES = ("base", "edge", "joint")
BUDGET = 1000
DELTA = 0.1

def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@njit(cache=True)
def qe_value_grad(parameters, n, source, target, signs, topic, dag_depth, gradients=True):
    # Use synchronous sparse updates. For a DAG, its maximum path length is
    # sufficient for the exact value and derivative, even at a stationary input.
    base = parameters[:n]
    weights = parameters[n:]
    state = base.copy()
    states = [state]
    aggregates = []
    converged = dag_depth >= 0
    for _ in range(dag_depth if converged else 10000):
        agg = np.zeros(n)
        for k in range(len(weights)):
            agg[target[k]] += signs[k] * weights[k] * state[source[k]]
        new = np.empty(n)
        residual = 0.0
        for i in range(n):
            a = agg[i]
            influence = a*a / (1.0 + a*a)
            new[i] = base[i] + influence*(1.0-base[i]) if a > 0 else base[i] - influence*base[i]
            residual = max(residual, abs(new[i]-state[i]))
        if gradients:
            aggregates.append(agg)
            states.append(new)
        state = new
        if dag_depth < 0 and residual <= 1e-8:
            converged = True
            break
    grad = np.zeros(len(parameters))
    if gradients and converged:
        adj = np.zeros(n)
        adj[topic] = 1.0
        for t in range(len(aggregates)-1, -1, -1):
            agg = aggregates[t]
            prev = states[t]
            for i in range(n):
                a = agg[i]
                denom = 1.0 + a*a
                grad[i] += adj[i] * (1.0-a*a/denom)
                adj[i] *= 2*a/(denom*denom) * ((1-base[i]) if a > 0 else -base[i])
            prev_adj = np.zeros(n)
            for k in range(len(weights)):
                signed_adj = adj[target[k]]*signs[k]
                grad[n+k] += signed_adj*prev[source[k]]
                prev_adj[source[k]] += signed_adj*weights[k]
            adj = prev_adj
        grad[:n] += adj
    return state[topic], grad, converged


def topology(graph, cyclic):
    n = len(graph.names)
    source = np.array([e.source for e in graph.edges])
    target = np.array([e.target for e in graph.edges])
    signs = np.array([e.polarity for e in graph.edges], dtype=float)
    depth = -1
    if not cyclic:
        levels = np.zeros(n, dtype=int)
        for i in topological_order(graph):
            for j in target[source == i]:
                levels[j] = max(levels[j], levels[i]+1)
        depth = int(levels.max())
    return n, source, target, signs, graph.names.index("0"), depth


def canonical(graph, x, cyclic, gradient=False):
    q = graph.copy()
    n = len(graph.names)
    q.base_scores[:] = x[:n]
    q.edge_weights[:] = x[n:]
    topic = q.names.index("0")
    if cyclic:
        r = evaluate_cyclic(q, topic, "qe", gradients=gradient)
        assert r.converged
        return r.strength, np.r_[r.base_gradients, r.edge_gradients] if gradient else None
    if gradient:
        s, gb, ge = strength_and_gradients(q, topic, "qe")
        return s, np.r_[gb, ge]
    return evaluate_strength(q, topic, "qe"), None


def search(starting_point, graph_args, scope, initial, goal, mode, rate, rng=None):
    x = starting_point.copy()
    n, *_, depth = graph_args
    active = {"base": slice(None,n), "edge": slice(n,None), "joint": slice(None)}[scope]
    current, g, ok = qe_value_grad(x, *graph_args)
    if not ok:
        return x, current, 0, 0, "ill_defined_start"
    m = np.zeros_like(x[active])
    v = np.zeros_like(m)
    iterations = halvings = 0
    reason = "maximum_iterations"
    while iterations < BUDGET and not solved_delta(initial,current,goal,DELTA):
        attr = g[active]
        residual = current-goal
        loss_grad = residual*attr
        stationary_grad = loss_grad if depth < 0 else attr
        if np.dot(stationary_grad,stationary_grad) <= 1e-24:
            reason = "stationary_point"
            break
        # Ablate only the topic attribution fed to Adam. Keep the signed
        # loss residual, stationary check, moments, and projection common.
        if mode == "adam_sign":
            loss_grad = residual * np.sign(attr)
        elif mode in ("adam_magnitude", "adam_neither"):
            if rng is None:
                raise ValueError("An Adam ablation with random signs requires a generator")
            signs = 2 * rng.integers(0, 2, size=attr.size, dtype=np.int8) - 1
            magnitude = np.abs(attr) if mode == "adam_magnitude" else (attr != 0)
            loss_grad = residual * (signs * magnitude)
        t = iterations+1
        m = 0.9*m + (1-0.9)*loss_grad
        v = 0.999*v + (1-0.999)*np.square(loss_grad)
        direction = (m/(1-0.9**t))/(np.sqrt(v/(1-0.999**t))+1e-8)
        proposal = x.copy()
        for trial in range(13 if depth < 0 else 1):
            proposal[active] = np.clip(x[active] - (0.5**trial)*rate*direction, 0.0, 1.0)
            if np.array_equal(x, proposal):
                reason = "boundary_configuration"
                break
            value, new_g, ok = qe_value_grad(proposal, *graph_args)
            if ok:
                x, current, g = proposal, value, new_g
                iterations += 1
                halvings += trial
                break
        else:
            reason = "ill_defined_proposal"
            break
        if reason == "boundary_configuration":
            break
    valid = solved_delta(initial, current, goal, DELTA)
    return x, current, iterations, halvings, "solved" if valid else reason


def read_csv(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def restart_points(graph, topic, scope, cyclic_target, instance_index, rng=None):
    if rng is None:
        rng = np.random.default_rng(2024 + 10000*instance_index + SCOPES.index(scope))
    for attempt in range(2, 11):
        if cyclic_target is not None or (attempt-2)%3 == 0:
            # The random branch of cyclic_restart is identical for DAGs and
            # cycles and uses no cycle-breaking witness.
            q = cyclic_restart(graph,topic,scope,cyclic_target,attempt,rng)
        else:
            q = intervention_extreme(graph,topic,scope,upper=(attempt-2)%3==1)
        yield np.r_[q.base_scores,q.edge_weights]


