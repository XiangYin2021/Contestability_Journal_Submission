"""Summarise the paired runs and typeset Table 3."""
import itertools
from statistics import fmean

FAMILIES = ("acyclic", "cyclic")
SCOPES = ("base", "edge", "joint")
SEEDS = (2026, 2027, 2028)
RATE = 0.01
ATTEMPTS = 10
MAIN = ("uniform", "adam_neither", "adam_sign", "adam_magnitude", "adam")
METHOD_NAMES = dict(adam="Sign + magnitude (Ours)", adam_sign="Sign only", adam_magnitude="Magnitude only",
                    adam_neither="Neither sign nor magnitude", uniform="Uniform random search")
SCOPE_NAMES = dict(base="Base score", edge="Edge weight", joint="Joint")


def summarize(rows):
    result = []
    for family, scope, method in itertools.product(FAMILIES, SCOPES, MAIN):
        group = [r for r in rows if (r["family"],r["scope"],r["method"]) == (family,scope,method)]
        assert len(group) == 100 * len(SEEDS)
        valid = [r for r in group if r["valid"]]
        result.append(dict(family=family,scope=scope,method=method,runs=len(group),
                           first_successes=sum(r["first_ok"] for r in group), final_successes=len(valid),
                           first_rate=fmean(r["first_ok"] for r in group), validity=len(valid)/len(group),
                           mean_l1=fmean(r["l1"] for r in valid), mean_l2=fmean(r["l2"] for r in valid),
                           mean_first_seconds=fmean(r["first_seconds"] for r in group),
                           mean_seconds=fmean(r["runtime_seconds"] for r in group),
                           max_attempts=max(r["attempts"] for r in group)))
    return result


def write_table(summary, output):
    data = {(r["family"], r["scope"], r["method"]): r for r in summary}
    columns = ("first_rate", "validity", "mean_l1", "mean_l2", "mean_seconds")

    def entry(scope, method, metric, family):
        maximize = metric in ("first_rate", "validity")
        def format_value(value):
            if maximize:
                return f"{100 * value:.1f}".removesuffix(".0")
            return format(value, ".2e" if metric == "mean_seconds" else ".2f")
        values = [float(data[family,scope,m][metric]) for m in MAIN]
        value = format_value(float(data[family,scope,method][metric]))
        best = value == format_value((max if maximize else min)(values))
        if metric == "mean_seconds":
            mantissa, exponent = value.split("e")
            sci = mantissa + r"\times10^{" + str(int(exponent)) + "}"
            return "$" + (r"\mathbf{" + sci + "}" if best else sci) + "$"
        return r"\textbf{" + value + "}" if best else value

    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Effectiveness under QE (acyclic/cyclic EW-QBAFs). The four attribution variants use Adam. First and Validity give success rates on the first attempt and within ten attempts, respectively. Each method uses seeds 2026, 2027 and 2028 on the same 100 instances per graph family and scope. Distances are averaged over successful runs and runtimes over all runs, including restarts.}",
        r"\label{table:effectiveness_qe}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}llccccrr@{}}", r"\toprule",
        r" & & & & & & \multicolumn{2}{c}{Runtime (s)} \\", r"\cmidrule(l){7-8}",
        r"Method & Scope & First (\%) & Validity (\%) & $L_1$ & $L_2$ & Acyclic & Cyclic \\"]
    for method in MAIN:
        lines.append(r"\midrule")
        for i, scope in enumerate(SCOPES):
            name = METHOD_NAMES[method] if i == 0 else ""
            if name and method == "adam":
                name = r"\textbf{" + name + "}"
            pairs = ["/".join(entry(scope,method,k,f) for f in FAMILIES) for k in columns[:-1]]
            times = [entry(scope,method,"mean_seconds",f) for f in FAMILIES]
            lines.append(" & ".join([name, SCOPE_NAMES[scope], *pairs, *times]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"])
    output.write_text("\n".join(lines)+"\n", encoding="utf-8")


