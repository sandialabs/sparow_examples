from pathlib import Path
import json
import shutil


def create_experimental_setups(
    experimental_name: str,
    case_study: str,
    scenarios: list[str],
    alpha: dict,
    growth_rate: float,
    num_representative_days: dict[str, int],
    power_flow_fidelity: dict,
    relaxations: dict,
    include_commitment: dict,
    number_of_commitment: dict,
    base_dir: str = ".",
    run_aos: bool = True,
    aos_rel_gap: float = 1e-4,
    aos_filter_rel_gap: float = 0.02,
    aos_num_solutions: int = 100,
    aos_generate_file: str | None = "aos_true_solutions.json",
    aos_iterate_file: str | None = "aos_iterate_solutions.json",
) -> None:
    """
    Create a master experiment directory and per-scenario subdirectories.

    Each directory gets an __init__.py.
    Each scenario directory also gets:
      - scenario_config.json
      - data/ copied from ./model in the current working directory

    The generated execute_run.py solves the SP with SPAROW BendersSolver
    and, if run_aos is True, runs a best-effort AOS-Benders generate+filter
    pass on the final master plus a second filter pass on the feasible
    iterate pool. Both filter passes share the generate `data` munch.
    Enumeration is hardcoded to Gurobi's solution pool (one solver call).
    """

    scenario_dicts = {
        "alpha": alpha,
        "num_representative_days": num_representative_days,
        "power_flow_fidelity": power_flow_fidelity,
        "relaxations": relaxations,
        "include_commitment": include_commitment,
        "number_of_commitment": number_of_commitment,
    }

    for dict_name, d in scenario_dicts.items():
        missing = [s for s in scenarios if s not in d]
        if missing:
            raise ValueError(
                f"Missing scenario entries in '{dict_name}' for: {missing}"
            )

    experiment_path = Path(base_dir) / experimental_name
    experiment_path.mkdir(parents=True, exist_ok=True)

    # Save master config
    master_config = {
        "experimental_name": experimental_name,
        "case_study": case_study,
        "scenarios": scenarios,
        "growth_rate": growth_rate,
        "num_representative_days": num_representative_days,
        "aos": {
            "run_aos": run_aos,
            "rel_gap": aos_rel_gap,
            "filter_rel_gap": aos_filter_rel_gap,
            "num_solutions": aos_num_solutions,
            "enumeration_method": "gurobi_pool",
            "generate_file": aos_generate_file,
            "iterate_file": aos_iterate_file,
        },
    }

    with open(experiment_path / "experiment_config.json", "w") as f:
        json.dump(master_config, f, indent=4)

    execute_run_template = f'''import pytest
from sparow.ef import ExtensiveFormSolver
from sparow.ph import ProgressiveHedgingSolver
from sparow.benders import BendersSolver
from or_topas.solnpool import PyomoPoolManager, PoolPolicy
from or_topas.solnpool.solution import PyomoSolution
from or_topas.benders.aos_benders import (
    aos_benders_generate_candidates,
    aos_benders_filter,
)
import pyomo.opt
import pyomo.environ as pyo
from pyomo.common import unittest
from sparow.sp.util import relax_second_stage
import time
import json
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
#from post_process_gtep_solution import post_process

solvers = set(pyomo.opt.check_available_solvers("gurobi"))

try:
    from sparow_examples.bus_123_benders.{experimental_name} import create_sp

    dummy_available = True
except:
    dummy_available = False


relaxations = {repr(relaxations)}
rd = {{k: v["relax_second_stage"] for k, v in relaxations.items()}}

script_start = time.perf_counter()
sp = create_sp()
sp.add_transformation(relax_second_stage, relax_dict=rd)
solver = BendersSolver()

TIME_LIMIT = 360000
CONVERGENCE_TOL = 1e-3
REL_TOL = 0.01
MAX_ITERATIONS = 1000
ETA_LOWER_BOUND_DEFAULT = -1e6
ITERATE_POOL_SIZE = 50
PRINT_CUT_SNIPPETS = True
CUT_SNIPPET_LEN = 200

# AOS-Benders knobs (baked by experimental_setup.create_experimental_setups).
# generate rel_gap is a tight window on the master eta-objective.
# filter_rel_gap is a looser window on true cost c'x + sum Q_s, because
# eta underestimates Q on this model. Enumeration is Gurobi pool only.
RUN_AOS = {repr(run_aos)}
AOS_REL_GAP = {aos_rel_gap}
AOS_FILTER_REL_GAP = {aos_filter_rel_gap}
AOS_NUM_SOLUTIONS = {aos_num_solutions}
AOS_GENERATE_FILE = {repr(aos_generate_file)}
AOS_ITERATE_FILE = {repr(aos_iterate_file)}

eta_bounds_map = {{b: (ETA_LOWER_BOUND_DEFAULT, None) for b in sp.bundles}}


def _on_iteration(data):
    benders = data.upper_model.benders
    n_cuts = len(data.cuts_added) if data.cuts_added is not None else 0
    n_cut_pool = (
        len(benders.cuts) if getattr(benders, "cuts", None) is not None else None
    )
    qs = None
    if (
        getattr(benders, "records_last_eval_results", False)
        and benders.last_iterate_is_feasible()
    ):
        qs = benders.last_subproblem_etas()
        if qs is not None and any(q is None for q in qs):
            qs = None
    best_lb = data.best_lb
    best_ub = data.best_ub
    if best_lb is not None and best_ub is not None and abs(best_lb) > 0:
        rel_gap = (best_ub - best_lb) / abs(best_lb)
        gap_str = f"{{rel_gap}}"
    else:
        gap_str = "n/a"
    print(f"  --- Benders iteration {{data.iter_idx}} ---", flush=True)
    print(
        f"      cuts_added={{n_cuts}}  cut_pool_size={{n_cut_pool}}",
        flush=True,
    )
    print(f"      L_k={{data.L_k}}  U_k={{data.U_k}}", flush=True)
    print(f"      Q_s={{qs}}", flush=True)
    print(
        f"      best_lower_bound={{best_lb}}  best_upper_bound={{best_ub}}  "
        f"rel_gap={{gap_str}}",
        flush=True,
    )
    if PRINT_CUT_SNIPPETS and data.cuts_added:
        for i, cut in enumerate(data.cuts_added):
            text = str(cut.expr)
            print(
                f"      cut[{{i}}]: {{text[:CUT_SNIPPET_LEN]}}",
                flush=True,
            )


def _solution_objective(sol):
    try:
        if hasattr(sol, "objective") and callable(sol.objective):
            return sol.objective().value
        if hasattr(sol, "objectives") and callable(sol.objectives):
            objs = list(sol.objectives())
            if objs:
                return objs[0].value
    except Exception:
        return None
    return None


def _solution_variables(sol):
    """Dump every variable the solution already carries (master = first-stage + etas)."""
    try:
        var_iter = sol.variables()
    except TypeError:
        var_iter = sol.variables
    out = {{}}
    for vinfo in var_iter:
        name = getattr(vinfo, "name", None)
        if not name:
            continue
        val = getattr(vinfo, "value", None)
        out[name] = float(val) if val is not None else None
    return out


def _archive_pool(pool, path, description, extra_meta):
    if not path:
        return None
    recs = []
    for s in (pool or []):
        recs.append(
            {{
                "id": getattr(s, "id", None),
                "objective": _solution_objective(s),
                "variables": _solution_variables(s),
            }}
        )
    n_vars = len(recs[0]["variables"]) if recs else 0
    payload = {{
        "metadata": {{
            "description": description,
            "source_script": "execute_run.py",
            "num_solutions": 0 if pool is None else len(pool),
            "generate_rel_gap": AOS_REL_GAP,
            "filter_rel_gap": AOS_FILTER_REL_GAP,
            "enumeration_method": "gurobi_pool",
            "n_variables_per_sol": n_vars,
            **extra_meta,
        }},
        "solutions": recs,
    }}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(
        f"  wrote {{path}}: n_sol={{len(recs)}}  n_vars_per_sol={{n_vars}}",
        flush=True,
    )
    return payload


iterate_pool = PyomoPoolManager()
iterate_pool.add_pool(
    name="feasible_benders_iterates",
    policy=PoolPolicy.keep_latest,
    max_pool_size=ITERATE_POOL_SIZE,
)

solver.set_options(
    solver="gurobi_persistent",
    subproblem_solver="gurobi_persistent",
    max_iterations=MAX_ITERATIONS,
    is_persistent_solver=True,
    allow_infeasible_subproblems=True,
    loglevel="INFO",
    solver_options={{"TimeLimit": TIME_LIMIT, "timelimit": TIME_LIMIT}},
    rel_tol=REL_TOL,
    feasible_iterate_pool=iterate_pool,
)

print(
    f"--- Calling solve_and_return_model "
    f"(TimeLimit={{TIME_LIMIT}}s, generate_cut_tol={{CONVERGENCE_TOL}}, "
    f"rel_tol={{REL_TOL}}, keep_latest={{ITERATE_POOL_SIZE}}) ---",
    flush=True,
)

solve_start = time.perf_counter()
res_munch = solver.solve_and_return_model(
    sp,
    eta_bounds_map,
    subproblem_transforms=[relax_second_stage],
    master_transforms=None,
    on_iteration=_on_iteration,
    convergence_tol=CONVERGENCE_TOL,
)
results = res_munch.solutions
solve_end = time.perf_counter()

results_dict = results.to_dict()

soln = next(iter(results_dict["solutions"].values()))

final_master_obj = soln["objectives"][0]["value"]
best_lb = res_munch.best_lb
best_ub = res_munch.best_ub
pool = res_munch.feasible_iterate_pool
n_iterates = 0 if pool is None else len(pool)
total_end = time.perf_counter()

print("=== Converged summary ===", flush=True)
print(f"termination: {{results.metadata.termination_condition}}", flush=True)
print(f"best solution objective (min U_k / best_ub): {{best_ub}}", flush=True)
print(f"best lower bound (max L_k / best_lb): {{best_lb}}", flush=True)
print(f"final master objective: {{final_master_obj}}", flush=True)
if best_lb is not None and best_ub is not None and abs(best_lb) > 0:
    print(
        f"relative gap: {{(best_ub - best_lb) / abs(best_lb)}}",
        flush=True,
    )
print(f"Solve time (seconds): {{solve_end - solve_start:.4f}}", flush=True)
print(f"Total runtime (seconds): {{total_end - script_start:.4f}}", flush=True)

print("=== Feasible iterate pool ===", flush=True)
print(f"n_feasible_iterates_kept: {{n_iterates}}", flush=True)
if pool is None:
    print("  (no iterate pool)", flush=True)
else:
    print("  id  lower_bound(L_k)  upper_bound(U_k)", flush=True)
    for stored in pool:
        print(
            f"  {{stored.id}}  {{stored.objective(0).value}}  "
            f"{{stored.objective(1).value}}",
            flush=True,
        )

# ---------------------------------------------------------------------------
# AOS-Benders, best-effort.
# Snapshot the incumbent BEFORE generate_candidates mutates the master.
# Pass A: filter the Gurobi-pool candidates (plus injected incumbent).
# Pass B: filter the last ITERATE_POOL_SIZE feasible BD iterates.
# Both passes share the generate `data` munch and the same true-cost window.
# After either filter the live master holds the last loaded point — do not
# reread value(master.obj) as if it were the Benders incumbent.
# ---------------------------------------------------------------------------
if RUN_AOS:
    try:
        master = res_munch.upper_model
        if master is None:
            raise RuntimeError("solve_and_return_model did not return upper_model")

        print(
            "--- AOS-Benders: snapshot incumbent (before generate) ---",
            flush=True,
        )
        snap_vars = list(master.benders.root_vars) + list(master.etas.values())
        benders_snap = PyomoSolution(variables=snap_vars, objectives=[master.obj])
        snap_obj = _solution_objective(benders_snap)
        print(f"  incumbent objective = {{snap_obj}}", flush=True)

        print(
            f"--- AOS-Benders: generate_candidates "
            f"(gurobi_pool, rel_gap={{AOS_REL_GAP}}, n={{AOS_NUM_SOLUTIONS}}) ---",
            flush=True,
        )
        t_gen = time.perf_counter()
        candidates, aos_data = aos_benders_generate_candidates(
            m=master,
            rel_gap=AOS_REL_GAP,
            num_solutions=AOS_NUM_SOLUTIONS,
            mip_solver="gurobi",
            enumeration_method="gurobi_pool",
            tee=False,
        )
        print(
            f"  generate pool size={{len(candidates)}}  "
            f"({{time.perf_counter() - t_gen:.1f}}s)",
            flush=True,
        )

        n_before = len(candidates)
        try:
            candidates.add(benders_snap)
            print(
                f"  injected Benders incumbent: pool {{n_before}} -> {{len(candidates)}}",
                flush=True,
            )
        except Exception as exc:
            print(
                f"  WARNING: could not inject incumbent ({{exc}}); "
                f"filter will run on generate pool only",
                flush=True,
            )

        override_upper = aos_data.lower_bound * (1.0 + AOS_FILTER_REL_GAP)
        print(
            f"  generate rel_gap={{AOS_REL_GAP}}; "
            f"filter_rel_gap={{AOS_FILTER_REL_GAP}}",
            flush=True,
        )
        print(
            f"  inclusion LB={{aos_data.lower_bound}}  "
            f"override UB={{override_upper}}  "
            f"(generate UB was {{aos_data.upper_bound}})",
            flush=True,
        )

        print("--- AOS-Benders: filter generate pool ---", flush=True)
        t_filter = time.perf_counter()
        true_pool = aos_benders_filter(
            candidates,
            aos_data,
            tee=False,
            tee_final=True,
            override_upper_bound=override_upper,
        )
        print(
            f"  true solutions from generate: {{len(true_pool)}}  "
            f"({{time.perf_counter() - t_filter:.1f}}s)",
            flush=True,
        )
        if len(true_pool) == 0:
            print(
                "  WARNING: generate filter accepted nothing "
                "(including injected incumbent if inject succeeded).",
                flush=True,
            )
        else:
            for i, sol in enumerate(true_pool):
                print(
                    f"    gen sol {{i}}: objective={{_solution_objective(sol)}}",
                    flush=True,
                )

        iterate_src = res_munch.feasible_iterate_pool
        true_iterates = None
        if iterate_src is None or len(iterate_src) == 0:
            print(
                "  WARNING: feasible iterate pool empty; skipping iterate filter",
                flush=True,
            )
        else:
            print(
                f"--- AOS-Benders: filter iterate pool "
                f"(n={{len(iterate_src)}}, same data/window) ---",
                flush=True,
            )
            t_it = time.perf_counter()
            true_iterates = aos_benders_filter(
                iterate_src,
                aos_data,
                tee=False,
                tee_final=True,
                override_upper_bound=override_upper,
            )
            print(
                f"  true solutions from iterates: {{len(true_iterates)}}  "
                f"({{time.perf_counter() - t_it:.1f}}s)",
                flush=True,
            )
            if len(true_iterates) == 0:
                print(
                    "  WARNING: iterate filter accepted nothing. "
                    "If the generate true_pool is nonempty this is likely a "
                    "load_into_model name mismatch, not an empty path.",
                    flush=True,
                )
            else:
                for i, sol in enumerate(true_iterates):
                    print(
                        f"    iterate sol {{i}}: objective={{_solution_objective(sol)}}",
                        flush=True,
                    )

        extra_meta = {{
            "experimental_name": {repr(experimental_name)},
            "case_study": {repr(case_study)},
            "benders_best_lb": best_lb,
            "benders_best_ub": best_ub,
            "benders_final_master_obj": final_master_obj,
        }}
        if AOS_GENERATE_FILE:
            print("--- AOS-Benders: archive generate true pool ---", flush=True)
            _archive_pool(
                true_pool,
                AOS_GENERATE_FILE,
                "AOS-Benders generate+filter survivors (full master variables)",
                extra_meta,
            )
        if AOS_ITERATE_FILE and true_iterates is not None:
            print("--- AOS-Benders: archive iterate true pool ---", flush=True)
            _archive_pool(
                true_iterates,
                AOS_ITERATE_FILE,
                "AOS-filtered Benders feasible iterates (full master variables)",
                extra_meta,
            )
        print("=== AOS-Benders complete ===", flush=True)
    except Exception as exc:
        print(
            f"WARNING: AOS-Benders failed ({{type(exc).__name__}}: {{exc}}). "
            f"Benders results above are still valid.",
            flush=True,
        )

#mod_object=res_munch.model.s['model','scenario_A']
#post_process(mod_object)
'''
    with open(experiment_path / "execute_run.py", "w") as f:
        f.write(execute_run_template)

    source_model_dir = Path.cwd() / "model"
    if not source_model_dir.exists() or not source_model_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find source data directory at: {source_model_dir}"
        )

    # Build model_data["scenarios"] dynamically
    model_scenarios = []
    probability = 1.0 / len(scenarios) if scenarios else 0.0

    for scenario in scenarios:
        model_scenarios.append(
            {
                "ID": scenario,
                "Demand": growth_rate,
                "Probability": probability,
                "alpha": alpha[scenario],
                "PF": power_flow_fidelity[scenario],
                "num_reps": num_representative_days[scenario],
                "num_commit": number_of_commitment[scenario],
                "include_commitment": include_commitment[scenario],
            }
        )

    # Build experiment-level __init__.py
    app_data = {
        "stages": 3,
        # "num_reps": num_representative_days,
        "len_reps": 24,
        # "num_commit": next(iter(number_of_commitment.values())),
        "num_dispatch": 1,
    }

    experiment_init_content = f"""# sparow_examples.bus_123_benders.{experimental_name}

from sparow.sp import stochastic_program
import importlib


app_data = {repr(app_data)}
model_data = {repr({"scenarios": model_scenarios})}


def model_builder(data, args):
    num_stages = data["stages"]
    num_rep_days = data["num_reps"]
    len_rep_days = data["len_reps"]
    num_commit_p = data["num_commit"]
    num_disp = data["num_dispatch"]
    alpha = data["alpha"]
    PF = data["PF"]
    include_commitment = data["include_commitment"]

    scenario = importlib.import_module(
        "sparow_examples.bus_123_benders.{experimental_name}." + data["ID"]
    )
    return scenario.create_gtep_model(
        num_stages=num_stages,
        num_rep_days=num_rep_days,
        len_rep_days=len_rep_days,
        num_commit_p=num_commit_p,
        num_disp=num_disp,
        alpha=alpha,
        flow_model=PF,
        include_commitment=include_commitment,
    )


def create_sp():
    sp = stochastic_program(
        first_stage_variables=[
            "investmentStage[*].renewableOperational[*]",
            "investmentStage[*].renewableInstalled[*]",
            "investmentStage[*].renewableRetired[*]",
            "investmentStage[*].renewableExtended[*]",
            "investmentStage[*].renewableDisabled[*]",
            "investmentStage[*].genOperational[*].binary_indicator_var",
            "investmentStage[*].genInstalled[*].binary_indicator_var",
            "investmentStage[*].genRetired[*].binary_indicator_var",
            "investmentStage[*].genDisabled[*].binary_indicator_var",
            "investmentStage[*].genExtended[*].binary_indicator_var",
            "investmentStage[*].branchOperational[*].binary_indicator_var",
            "investmentStage[*].branchInstalled[*].binary_indicator_var",
            "investmentStage[*].branchRetired[*].binary_indicator_var",
            "investmentStage[*].branchDisabled[*].binary_indicator_var",
            "investmentStage[*].branchExtended[*].binary_indicator_var",
        ]
    )
    sp.initialize_application(app_data=app_data)
    sp.initialize_model(
        name="model", model_data=model_data, model_builder=model_builder
    )
    return sp
"""
    with open(experiment_path / "__init__.py", "w") as f:
        f.write(experiment_init_content)

    # Create per-scenario directories and config files
    for scenario in scenarios:
        scenario_path = experiment_path / scenario
        scenario_path.mkdir(parents=True, exist_ok=True)

        scenario_config = {
            "experimental_name": experimental_name,
            "case_study": case_study,
            "scenario": scenario,
            "alpha": alpha[scenario],
            "growth_rate": growth_rate,
            "num_representative_days": num_representative_days[scenario],
            "power_flow_fidelity": power_flow_fidelity[scenario],
            "relaxations": relaxations[scenario],
            "number_of_commitment": number_of_commitment[scenario],
            "include_commitment": include_commitment[scenario],
        }

        # Copy data directory into scenario directory
        destination_model_dir = scenario_path
        if destination_model_dir.exists():
            shutil.rmtree(destination_model_dir)
        shutil.copytree(source_model_dir, destination_model_dir)

        with open(scenario_path / "scenario_config.json", "w") as f:
            json.dump(scenario_config, f, indent=4)

    print(f"Experimental setup created at: {experiment_path.resolve()}")


if __name__ == "__main__":

    experimental_name = "aos_hundred_one_scen_mini_test"
    case_study = "bus_123_benders"

    scenarios = [
        "scenario_minus50",
        "scenario_minus49",
        "scenario_minus48",
        "scenario_minus47",
        "scenario_minus46",
        "scenario_minus45",
        "scenario_minus44",
        "scenario_minus43",
        "scenario_minus42",
        "scenario_minus41",
        "scenario_minus40",
        "scenario_minus39",
        "scenario_minus38",
        "scenario_minus37",
        "scenario_minus36",
        "scenario_minus35",
        "scenario_minus34",
        "scenario_minus33",
        "scenario_minus32",
        "scenario_minus31",
        "scenario_minus30",
        "scenario_minus29",
        "scenario_minus28",
        "scenario_minus27",
        "scenario_minus26",
        "scenario_minus25",
        "scenario_minus24",
        "scenario_minus23",
        "scenario_minus22",
        "scenario_minus21",
        "scenario_minus20",
        "scenario_minus19",
        "scenario_minus18",
        "scenario_minus17",
        "scenario_minus16",
        "scenario_minus15",
        "scenario_minus14",
        "scenario_minus13",
        "scenario_minus12",
        "scenario_minus11",
        "scenario_minus10",
        "scenario_minus09",
        "scenario_minus08",
        "scenario_minus07",
        "scenario_minus06",
        "scenario_minus05",
        "scenario_minus04",
        "scenario_minus03",
        "scenario_minus02",
        "scenario_minus01",
        "scenario_zero",
        "scenario_plus01",
        "scenario_plus02",
        "scenario_plus03",
        "scenario_plus04",
        "scenario_plus05",
        "scenario_plus06",
        "scenario_plus07",
        "scenario_plus08",
        "scenario_plus09",
        "scenario_plus10",
        "scenario_plus11",
        "scenario_plus12",
        "scenario_plus13",
        "scenario_plus14",
        "scenario_plus15",
        "scenario_plus16",
        "scenario_plus17",
        "scenario_plus18",
        "scenario_plus19",
        "scenario_plus20",
        "scenario_plus21",
        "scenario_plus22",
        "scenario_plus23",
        "scenario_plus24",
        "scenario_plus25",
        "scenario_plus26",
        "scenario_plus27",
        "scenario_plus28",
        "scenario_plus29",
        "scenario_plus30",
        "scenario_plus31",
        "scenario_plus32",
        "scenario_plus33",
        "scenario_plus34",
        "scenario_plus35",
        "scenario_plus36",
        "scenario_plus37",
        "scenario_plus38",
        "scenario_plus39",
        "scenario_plus40",
        "scenario_plus41",
        "scenario_plus42",
        "scenario_plus43",
        "scenario_plus44",
        "scenario_plus45",
        "scenario_plus46",
        "scenario_plus47",
        "scenario_plus48",
        "scenario_plus49",
        "scenario_plus50",
    ]
    alpha = {
        "scenario_minus50": 0.50,
        "scenario_minus49": 0.51,
        "scenario_minus48": 0.52,
        "scenario_minus47": 0.53,
        "scenario_minus46": 0.54,
        "scenario_minus45": 0.55,
        "scenario_minus44": 0.56,
        "scenario_minus43": 0.57,
        "scenario_minus42": 0.58,
        "scenario_minus41": 0.59,
        "scenario_minus40": 0.60,
        "scenario_minus39": 0.61,
        "scenario_minus38": 0.62,
        "scenario_minus37": 0.63,
        "scenario_minus36": 0.64,
        "scenario_minus35": 0.65,
        "scenario_minus34": 0.66,
        "scenario_minus33": 0.67,
        "scenario_minus32": 0.68,
        "scenario_minus31": 0.69,
        "scenario_minus30": 0.70,
        "scenario_minus29": 0.71,
        "scenario_minus28": 0.72,
        "scenario_minus27": 0.73,
        "scenario_minus26": 0.74,
        "scenario_minus25": 0.75,
        "scenario_minus24": 0.76,
        "scenario_minus23": 0.77,
        "scenario_minus22": 0.78,
        "scenario_minus21": 0.79,
        "scenario_minus20": 0.80,
        "scenario_minus19": 0.81,
        "scenario_minus18": 0.82,
        "scenario_minus17": 0.83,
        "scenario_minus16": 0.84,
        "scenario_minus15": 0.85,
        "scenario_minus14": 0.86,
        "scenario_minus13": 0.87,
        "scenario_minus12": 0.88,
        "scenario_minus11": 0.89,
        "scenario_minus10": 0.90,
        "scenario_minus09": 0.91,
        "scenario_minus08": 0.92,
        "scenario_minus07": 0.93,
        "scenario_minus06": 0.94,
        "scenario_minus05": 0.95,
        "scenario_minus04": 0.96,
        "scenario_minus03": 0.97,
        "scenario_minus02": 0.98,
        "scenario_minus01": 0.99,
        "scenario_zero": 1.0,
        "scenario_plus01": 1.01,
        "scenario_plus02": 1.02,
        "scenario_plus03": 1.03,
        "scenario_plus04": 1.04,
        "scenario_plus05": 1.05,
        "scenario_plus06": 1.06,
        "scenario_plus07": 1.07,
        "scenario_plus08": 1.08,
        "scenario_plus09": 1.09,
        "scenario_plus10": 1.10,
        "scenario_plus11": 1.11,
        "scenario_plus12": 1.12,
        "scenario_plus13": 1.13,
        "scenario_plus14": 1.14,
        "scenario_plus15": 1.15,
        "scenario_plus16": 1.16,
        "scenario_plus17": 1.17,
        "scenario_plus18": 1.18,
        "scenario_plus19": 1.19,
        "scenario_plus20": 1.20,
        "scenario_plus21": 1.21,
        "scenario_plus22": 1.22,
        "scenario_plus23": 1.23,
        "scenario_plus24": 1.24,
        "scenario_plus25": 1.25,
        "scenario_plus26": 1.26,
        "scenario_plus27": 1.27,
        "scenario_plus28": 1.28,
        "scenario_plus29": 1.29,
        "scenario_plus30": 1.30,
        "scenario_plus31": 1.31,
        "scenario_plus32": 1.32,
        "scenario_plus33": 1.33,
        "scenario_plus34": 1.34,
        "scenario_plus35": 1.35,
        "scenario_plus36": 1.36,
        "scenario_plus37": 1.37,
        "scenario_plus38": 1.38,
        "scenario_plus39": 1.39,
        "scenario_plus40": 1.40,
        "scenario_plus41": 1.41,
        "scenario_plus42": 1.42,
        "scenario_plus43": 1.43,
        "scenario_plus44": 1.44,
        "scenario_plus45": 1.45,
        "scenario_plus46": 1.46,
        "scenario_plus47": 1.47,
        "scenario_plus48": 1.48,
        "scenario_plus49": 1.49,
        "scenario_plus50": 1.50,
    }

    growth_rate = 1.00

    num_representative_days = {
        "scenario_minus50": 1,
        "scenario_minus49": 1,
        "scenario_minus48": 1,
        "scenario_minus47": 1,
        "scenario_minus46": 1,
        "scenario_minus45": 1,
        "scenario_minus44": 1,
        "scenario_minus43": 1,
        "scenario_minus42": 1,
        "scenario_minus41": 1,
        "scenario_minus40": 1,
        "scenario_minus39": 1,
        "scenario_minus38": 1,
        "scenario_minus37": 1,
        "scenario_minus36": 1,
        "scenario_minus35": 1,
        "scenario_minus34": 1,
        "scenario_minus33": 1,
        "scenario_minus32": 1,
        "scenario_minus31": 1,
        "scenario_minus30": 1,
        "scenario_minus29": 1,
        "scenario_minus28": 1,
        "scenario_minus27": 1,
        "scenario_minus26": 1,
        "scenario_minus25": 1,
        "scenario_minus24": 1,
        "scenario_minus23": 1,
        "scenario_minus22": 1,
        "scenario_minus21": 1,
        "scenario_minus20": 1,
        "scenario_minus19": 1,
        "scenario_minus18": 1,
        "scenario_minus17": 1,
        "scenario_minus16": 1,
        "scenario_minus15": 1,
        "scenario_minus14": 1,
        "scenario_minus13": 1,
        "scenario_minus12": 1,
        "scenario_minus11": 1,
        "scenario_minus10": 1,
        "scenario_minus09": 1,
        "scenario_minus08": 1,
        "scenario_minus07": 1,
        "scenario_minus06": 1,
        "scenario_minus05": 1,
        "scenario_minus04": 1,
        "scenario_minus03": 1,
        "scenario_minus02": 1,
        "scenario_minus01": 1,
        "scenario_zero": 1,
        "scenario_plus01": 1,
        "scenario_plus02": 1,
        "scenario_plus03": 1,
        "scenario_plus04": 1,
        "scenario_plus05": 1,
        "scenario_plus06": 1,
        "scenario_plus07": 1,
        "scenario_plus08": 1,
        "scenario_plus09": 1,
        "scenario_plus10": 1,
        "scenario_plus11": 1,
        "scenario_plus12": 1,
        "scenario_plus13": 1,
        "scenario_plus14": 1,
        "scenario_plus15": 1,
        "scenario_plus16": 1,
        "scenario_plus17": 1,
        "scenario_plus18": 1,
        "scenario_plus19": 1,
        "scenario_plus20": 1,
        "scenario_plus21": 1,
        "scenario_plus22": 1,
        "scenario_plus23": 1,
        "scenario_plus24": 1,
        "scenario_plus25": 1,
        "scenario_plus26": 1,
        "scenario_plus27": 1,
        "scenario_plus28": 1,
        "scenario_plus29": 1,
        "scenario_plus30": 1,
        "scenario_plus31": 1,
        "scenario_plus32": 1,
        "scenario_plus33": 1,
        "scenario_plus34": 1,
        "scenario_plus35": 1,
        "scenario_plus36": 1,
        "scenario_plus37": 1,
        "scenario_plus38": 1,
        "scenario_plus39": 1,
        "scenario_plus40": 1,
        "scenario_plus41": 1,
        "scenario_plus42": 1,
        "scenario_plus43": 1,
        "scenario_plus44": 1,
        "scenario_plus45": 1,
        "scenario_plus46": 1,
        "scenario_plus47": 1,
        "scenario_plus48": 1,
        "scenario_plus49": 1,
        "scenario_plus50": 1,
    }

    power_flow_fidelity = {
        "scenario_minus50": "DC",
        "scenario_minus49": "DC",
        "scenario_minus48": "DC",
        "scenario_minus47": "DC",
        "scenario_minus46": "DC",
        "scenario_minus45": "DC",
        "scenario_minus44": "DC",
        "scenario_minus43": "DC",
        "scenario_minus42": "DC",
        "scenario_minus41": "DC",
        "scenario_minus40": "DC",
        "scenario_minus39": "DC",
        "scenario_minus38": "DC",
        "scenario_minus37": "DC",
        "scenario_minus36": "DC",
        "scenario_minus35": "DC",
        "scenario_minus34": "DC",
        "scenario_minus33": "DC",
        "scenario_minus32": "DC",
        "scenario_minus31": "DC",
        "scenario_minus30": "DC",
        "scenario_minus29": "DC",
        "scenario_minus28": "DC",
        "scenario_minus27": "DC",
        "scenario_minus26": "DC",
        "scenario_minus25": "DC",
        "scenario_minus24": "DC",
        "scenario_minus23": "DC",
        "scenario_minus22": "DC",
        "scenario_minus21": "DC",
        "scenario_minus20": "DC",
        "scenario_minus19": "DC",
        "scenario_minus18": "DC",
        "scenario_minus17": "DC",
        "scenario_minus16": "DC",
        "scenario_minus15": "DC",
        "scenario_minus14": "DC",
        "scenario_minus13": "DC",
        "scenario_minus12": "DC",
        "scenario_minus11": "DC",
        "scenario_minus10": "DC",
        "scenario_minus09": "DC",
        "scenario_minus08": "DC",
        "scenario_minus07": "DC",
        "scenario_minus06": "DC",
        "scenario_minus05": "DC",
        "scenario_minus04": "DC",
        "scenario_minus03": "DC",
        "scenario_minus02": "DC",
        "scenario_minus01": "DC",
        "scenario_zero": "DC",
        "scenario_plus01": "DC",
        "scenario_plus02": "DC",
        "scenario_plus03": "DC",
        "scenario_plus04": "DC",
        "scenario_plus05": "DC",
        "scenario_plus06": "DC",
        "scenario_plus07": "DC",
        "scenario_plus08": "DC",
        "scenario_plus09": "DC",
        "scenario_plus10": "DC",
        "scenario_plus11": "DC",
        "scenario_plus12": "DC",
        "scenario_plus13": "DC",
        "scenario_plus14": "DC",
        "scenario_plus15": "DC",
        "scenario_plus16": "DC",
        "scenario_plus17": "DC",
        "scenario_plus18": "DC",
        "scenario_plus19": "DC",
        "scenario_plus20": "DC",
        "scenario_plus21": "DC",
        "scenario_plus22": "DC",
        "scenario_plus23": "DC",
        "scenario_plus24": "DC",
        "scenario_plus25": "DC",
        "scenario_plus26": "DC",
        "scenario_plus27": "DC",
        "scenario_plus28": "DC",
        "scenario_plus29": "DC",
        "scenario_plus30": "DC",
        "scenario_plus31": "DC",
        "scenario_plus32": "DC",
        "scenario_plus33": "DC",
        "scenario_plus34": "DC",
        "scenario_plus35": "DC",
        "scenario_plus36": "DC",
        "scenario_plus37": "DC",
        "scenario_plus38": "DC",
        "scenario_plus39": "DC",
        "scenario_plus40": "DC",
        "scenario_plus41": "DC",
        "scenario_plus42": "DC",
        "scenario_plus43": "DC",
        "scenario_plus44": "DC",
        "scenario_plus45": "DC",
        "scenario_plus46": "DC",
        "scenario_plus47": "DC",
        "scenario_plus48": "DC",
        "scenario_plus49": "DC",
        "scenario_plus50": "DC",
    }

    relaxations = {
        "scenario_minus50": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus49": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus48": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus47": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus46": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus45": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus44": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus43": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus42": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus41": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus40": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus39": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus38": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus37": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus36": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus35": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus34": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus33": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus32": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus31": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus30": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus29": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus28": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus27": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus26": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus25": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus24": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus23": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus22": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus21": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus20": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus19": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus18": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus17": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus16": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus15": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus14": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus13": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus12": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus11": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus10": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus09": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus08": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus07": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus06": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus05": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus04": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus03": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus02": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_minus01": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_zero": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus01": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus02": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus03": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus04": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus05": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus06": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus07": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus08": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus09": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus10": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus11": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus12": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus13": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus14": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus15": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus16": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus17": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus18": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus19": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus20": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus21": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus22": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus23": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus24": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus25": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus26": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus27": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus28": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus29": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus30": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus31": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus32": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus33": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus34": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus35": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus36": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus37": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus38": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus39": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus40": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus41": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus42": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus43": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus44": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus45": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus46": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus47": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus48": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus49": {"relax_second_stage": True, "unit_commitment": True},
        "scenario_plus50": {"relax_second_stage": True, "unit_commitment": True},
    }

    include_commitment = {
        "scenario_minus50": True,
        "scenario_minus49": True,
        "scenario_minus48": True,
        "scenario_minus47": True,
        "scenario_minus46": True,
        "scenario_minus45": True,
        "scenario_minus44": True,
        "scenario_minus43": True,
        "scenario_minus42": True,
        "scenario_minus41": True,
        "scenario_minus40": True,
        "scenario_minus39": True,
        "scenario_minus38": True,
        "scenario_minus37": True,
        "scenario_minus36": True,
        "scenario_minus35": True,
        "scenario_minus34": True,
        "scenario_minus33": True,
        "scenario_minus32": True,
        "scenario_minus31": True,
        "scenario_minus30": True,
        "scenario_minus29": True,
        "scenario_minus28": True,
        "scenario_minus27": True,
        "scenario_minus26": True,
        "scenario_minus25": True,
        "scenario_minus24": True,
        "scenario_minus23": True,
        "scenario_minus22": True,
        "scenario_minus21": True,
        "scenario_minus20": True,
        "scenario_minus19": True,
        "scenario_minus18": True,
        "scenario_minus17": True,
        "scenario_minus16": True,
        "scenario_minus15": True,
        "scenario_minus14": True,
        "scenario_minus13": True,
        "scenario_minus12": True,
        "scenario_minus11": True,
        "scenario_minus10": True,
        "scenario_minus09": True,
        "scenario_minus08": True,
        "scenario_minus07": True,
        "scenario_minus06": True,
        "scenario_minus05": True,
        "scenario_minus04": True,
        "scenario_minus03": True,
        "scenario_minus02": True,
        "scenario_minus01": True,
        "scenario_zero": True,
        "scenario_plus01": True,
        "scenario_plus02": True,
        "scenario_plus03": True,
        "scenario_plus04": True,
        "scenario_plus05": True,
        "scenario_plus06": True,
        "scenario_plus07": True,
        "scenario_plus08": True,
        "scenario_plus09": True,
        "scenario_plus10": True,
        "scenario_plus11": True,
        "scenario_plus12": True,
        "scenario_plus13": True,
        "scenario_plus14": True,
        "scenario_plus15": True,
        "scenario_plus16": True,
        "scenario_plus17": True,
        "scenario_plus18": True,
        "scenario_plus19": True,
        "scenario_plus20": True,
        "scenario_plus21": True,
        "scenario_plus22": True,
        "scenario_plus23": True,
        "scenario_plus24": True,
        "scenario_plus25": True,
        "scenario_plus26": True,
        "scenario_plus27": True,
        "scenario_plus28": True,
        "scenario_plus29": True,
        "scenario_plus30": True,
        "scenario_plus31": True,
        "scenario_plus32": True,
        "scenario_plus33": True,
        "scenario_plus34": True,
        "scenario_plus35": True,
        "scenario_plus36": True,
        "scenario_plus37": True,
        "scenario_plus38": True,
        "scenario_plus39": True,
        "scenario_plus40": True,
        "scenario_plus41": True,
        "scenario_plus42": True,
        "scenario_plus43": True,
        "scenario_plus44": True,
        "scenario_plus45": True,
        "scenario_plus46": True,
        "scenario_plus47": True,
        "scenario_plus48": True,
        "scenario_plus49": True,
        "scenario_plus50": True,
    }

    number_of_commitment = {
        "scenario_minus50": 1,
        "scenario_minus49": 1,
        "scenario_minus48": 1,
        "scenario_minus47": 1,
        "scenario_minus46": 1,
        "scenario_minus45": 1,
        "scenario_minus44": 1,
        "scenario_minus43": 1,
        "scenario_minus42": 1,
        "scenario_minus41": 1,
        "scenario_minus40": 1,
        "scenario_minus39": 1,
        "scenario_minus38": 1,
        "scenario_minus37": 1,
        "scenario_minus36": 1,
        "scenario_minus35": 1,
        "scenario_minus34": 1,
        "scenario_minus33": 1,
        "scenario_minus32": 1,
        "scenario_minus31": 1,
        "scenario_minus30": 1,
        "scenario_minus29": 1,
        "scenario_minus28": 1,
        "scenario_minus27": 1,
        "scenario_minus26": 1,
        "scenario_minus25": 1,
        "scenario_minus24": 1,
        "scenario_minus23": 1,
        "scenario_minus22": 1,
        "scenario_minus21": 1,
        "scenario_minus20": 1,
        "scenario_minus19": 1,
        "scenario_minus18": 1,
        "scenario_minus17": 1,
        "scenario_minus16": 1,
        "scenario_minus15": 1,
        "scenario_minus14": 1,
        "scenario_minus13": 1,
        "scenario_minus12": 1,
        "scenario_minus11": 1,
        "scenario_minus10": 1,
        "scenario_minus09": 1,
        "scenario_minus08": 1,
        "scenario_minus07": 1,
        "scenario_minus06": 1,
        "scenario_minus05": 1,
        "scenario_minus04": 1,
        "scenario_minus03": 1,
        "scenario_minus02": 1,
        "scenario_minus01": 1,
        "scenario_zero": 1,
        "scenario_plus01": 1,
        "scenario_plus02": 1,
        "scenario_plus03": 1,
        "scenario_plus04": 1,
        "scenario_plus05": 1,
        "scenario_plus06": 1,
        "scenario_plus07": 1,
        "scenario_plus08": 1,
        "scenario_plus09": 1,
        "scenario_plus10": 1,
        "scenario_plus11": 1,
        "scenario_plus12": 1,
        "scenario_plus13": 1,
        "scenario_plus14": 1,
        "scenario_plus15": 1,
        "scenario_plus16": 1,
        "scenario_plus17": 1,
        "scenario_plus18": 1,
        "scenario_plus19": 1,
        "scenario_plus20": 1,
        "scenario_plus21": 1,
        "scenario_plus22": 1,
        "scenario_plus23": 1,
        "scenario_plus24": 1,
        "scenario_plus25": 1,
        "scenario_plus26": 1,
        "scenario_plus27": 1,
        "scenario_plus28": 1,
        "scenario_plus29": 1,
        "scenario_plus30": 1,
        "scenario_plus31": 1,
        "scenario_plus32": 1,
        "scenario_plus33": 1,
        "scenario_plus34": 1,
        "scenario_plus35": 1,
        "scenario_plus36": 1,
        "scenario_plus37": 1,
        "scenario_plus38": 1,
        "scenario_plus39": 1,
        "scenario_plus40": 1,
        "scenario_plus41": 1,
        "scenario_plus42": 1,
        "scenario_plus43": 1,
        "scenario_plus44": 1,
        "scenario_plus45": 1,
        "scenario_plus46": 1,
        "scenario_plus47": 1,
        "scenario_plus48": 1,
        "scenario_plus49": 1,
        "scenario_plus50": 1,
    }

    create_experimental_setups(
        experimental_name=experimental_name,
        case_study=case_study,
        scenarios=scenarios,
        alpha=alpha,
        growth_rate=growth_rate,
        num_representative_days=num_representative_days,
        power_flow_fidelity=power_flow_fidelity,
        relaxations=relaxations,
        number_of_commitment=number_of_commitment,
        include_commitment=include_commitment,
        base_dir=".",
        run_aos=True,
        aos_rel_gap=1e-4,
        aos_filter_rel_gap=0.02,
        aos_num_solutions=100,
    )
