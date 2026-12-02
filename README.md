# A Theory of Contestable AI through Quantitative Argumentation

Code and data for the three synthetic experiments and the claim-verification, recommendation and neural-network case studies. The same entry point also produces the supplementary effectiveness tables, iteration counts, cumulative restart counts and the NumPy/PyTorch gradient check.

## Recreate the paper tables and plots

From the repository root, install NumPy and Matplotlib in a Python environment and run:

```sh
python -m pip install numpy==2.4.4 matplotlib==3.10.8
python reproduce.py report
```

This quick run reads the recorded per-instance measurements in `reference/`. It writes Table 3 in LaTeX, the appendix and case-study results in CSV/JSON, and three data-driven figures to `reports/reference/`. The original manuscript PDFs, including the two conceptual diagrams, are in `paper_figures/`. The regenerated plots use the same observations and statistics; spacing, fonts and annotation positions can differ from the original artwork.

## Rerun the experiments

Use a Python 3.11 virtual environment and install the experiment dependencies. All computation is on the CPU. All inputs are included. The case studies run offline, including the one using previously generated argumentative LLM graphs.

```sh
python -m pip install -r requirements.txt
python reproduce.py all
```

Fresh runs write to `results/`, `figures/` and `reports/results/`. The final verification pairs the new per-instance results with the recorded ones, checks discrete outcomes and compares numerical values with floating-point tolerance. Runtime is measured anew and depends on the CPU, software and load. Use the quick run above for the timings printed in the manuscript.

| Command | Results reproduced |
| --- | --- |
| `python reproduce.py effectiveness` | QE comparison of five methods across three scopes and two graph families. Also produces the full method's appendix results on REB and DF-QuAD. |
| `python reproduce.py scalability` | First-attempt runs for trees and cyclic graphs, followed by retries and independent validation of the initially unsuccessful cases. |
| `python reproduce.py robustness` | Explanation and strength differences at eight perturbation magnitudes, including the cyclic medians and the edge-weight outliers. |
| `python reproduce.py cases` | All eligible claim-verification graphs, the Canon G3 constrained modification and MLP training followed by 33 independent contests. |
| `python reproduce.py gradients` | Topic strengths and both gradient vectors on 100 shared trees under QE, REB and DF-QuAD. |
| `python reproduce.py report --source results` | Compile fresh results into tables, figure data and plots after running the three experiments and case studies. |
| `python reproduce.py verify` | Compare the fresh run records against the reference records. |

Run the stages individually to reproduce a particular section. `reproduce.py all` schedules them in dependency order. The scalability stage generates its large graphs locally. For timings, run on an otherwise idle machine.

## Paper results and output files

Paths below are relative to `reports/reference/` or `reports/results/`, depending on the selected source.

| Paper result | Output |
| --- | --- |
| Table 3, first-attempt and final validity, distances, runtimes | `table3.tex`, `table3.csv` |
| Initial-to-target strength gaps and interquartile ranges | `initial_target_gaps.csv` |
| Figures 4 and 5, runtime and IQR by depth or size | `scalability_acyclic.pdf`, `scalability_cyclic.pdf` and corresponding CSVs |
| Figure 6, two rows of robustness measurements | `robustness.pdf`, `robustness.csv` (includes the 90th percentile) |
| Claim-verification correction counts and three worked cases | `fact_checking.csv`, `case_results.json` |
| Appendix REB and DF-QuAD validity, distances and timing | `appendix_effectiveness.csv` |
| Main-text and appendix iteration counts | `iteration_counts.csv` |
| Appendix cumulative edge-weight successes | `appendix_restarts.csv` |

The case runners also write the before/after node values in the claim diagrams, the Canon product graphs and modified weights, and the trained MLP, predictions and per-sample changes. The gradient check writes `results/backend_differences.json`. The scalability audit writes `audit.json` in each retry directory.

## Method and environment details

- **Table 3.** Each method uses seeds 2026, 2027 and 2028 on the same 100 graphs per family, giving 9,000 runs. All four attribution variants share projected Adam updates. A removed sign is resampled per active coordinate per iteration. A removed magnitude becomes one for a nonzero attribution and zero otherwise. Uniform search independently samples the permitted entries. Distances are conditional on success. Mean runtimes include all runs and restarts.
- **Timing implementation.** The Table 3 benchmark uses a Numba-compiled QE evaluator for all five methods, warms it before timing, and validates results against the NumPy/PyTorch evaluators. It reads the targets produced by the effectiveness runners. The original timing environment used Python 3.12.14, NumPy 2.4.4, Numba 0.65.1 and PyTorch 2.15.0+cpu. To match that environment, install `requirements-table3.txt` under Python 3.12 and set `EWQBAF_TABLE3_PYTHON` to its Python executable before calling the driver.
- **Other experiments.** The original acyclic runs used Python 3.14.2 and NumPy 2.4.0. Set `EWQBAF_ACYCLIC_PYTHON` to a separate Python executable with that NumPy version to select it. The cyclic and MLP runs used Python 3.11.9, NumPy 2.4.4 and PyTorch 2.13.0+cpu. The MLP split uses scikit-learn 1.9.0. The driver uses its current Python interpreter unless an override is set.
- **Reporting.** First-attempt scalability statistics include eligible unsuccessful attempts. Retry timings are recorded separately. Tree depth one contains only the topic and contributes no eligible instances. Cyclic scalability and cyclic effectiveness use different target ordering seeds, as in the original runs.

## Data

- `bags/` is generated on first use. The generator reconstructs all 100 original depth-seven binary trees used in effectiveness, robustness and gradient validation, then checks their combined SHA-256 digest. The scalability trees and cyclic benchmark graphs are regenerated with fixed seeds.
- `data/argllm-graphs.zip` contains the numerical projection of the six GPT-4o-mini result files from Freedman et al., *Argumentative LLMs*. It preserves graph relations, initial scores, labels, stored DF-QuAD predictions, the missing-argument flags and the original item order. The runner also accepts the original release ZIP with `--archive`. TruthfulClaim depth two, zero-based source index 159, is the George Lucas example. The upstream notice is in `data/ARGLLM-LICENSE.txt`.
- `data/review_annotations/` contains review boundaries and feature/sentiment annotations from the Hu and Liu (2004) Customer Review Dataset. These are the fields used by the graph builder. It also accepts the original five annotated files via `--data`. The supplied files contain 99, 45, 95, 34 and 40 review markers respectively (313 in total). The manuscript describes the collection as containing 314 reviews. The Canon G3 calculation uses its 45 marked reviews. [Dataset authors' page](https://www.cs.uic.edu/~liub/FBS/FBS.html)
- `data/pima.csv` preserves the exact row order used for training and the stratified split. Row 456 (zero-based) is the illustrative MLP case. The labels and feature values correspond to the Pima Indians Diabetes dataset. [OpenML dataset 37](https://www.openml.org/d/37)

