"""Reproduce the two Wright-style learning calibrations and their SI results."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import brentq

from scripts.run_cost_floor_sensitivity import _dwl
from src.config.revised_baseline import ENDOGENOUS_LEARNING_ROBUSTNESS
from src.revised_experiment import build_saved_revised_model


ROOT = Path(__file__).resolve().parents[1]
SI_DATA = ROOT / "data/si_sensitivities"
SAVED = SI_DATA / "wright_learning_2026-12-02"
DAMAGE = ROOT / "data/revised_default/full_damages.npz"
REFERENCE_YEAR = 2100
SCENARIOS = {0: "optimal", 5: "delay_5", 10: "delay_10", 15: "delay_15"}


def calibrate():
    """Match the 2100 mean multiplier on the archived no-delay share policy."""
    source = ROOT / "data/R_and_R/download-technology/certified_node_metrics.csv"
    if not source.is_file():
        source = source.with_suffix(".csv.gz")
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", newline="") as stream:
        rows = sorted((r for r in csv.DictReader(stream)
                       if r["sample_index"] == "tech_grid_004"
                       and r["scenario"] == "optimal" and r["delay_year"] == "10"),
                      key=lambda r: int(r["node"]))
    original = build_saved_revised_model(DAMAGE, tech_scale=ENDOGENOUS_LEARNING_ROBUSTNESS)
    tree = original.tree
    if [int(r["node"]) for r in rows] != list(range(tree.num_decision_nodes)):
        raise ValueError("The archived no-delay learning policy must cover the full tree")
    period = list(tree.calendar_years).index(REFERENCE_YEAR)
    elapsed = REFERENCE_YEAR - tree.base_year
    first, last = tree.get_nodes_in_period(period)
    reference_nodes = rows[first:last+1]
    if any(int(r["year"]) != REFERENCE_YEAR for r in reference_nodes):
        raise ValueError("The archived learning policy has a different calendar")
    weights = np.asarray([float(r["probability"]) for r in reference_nodes])
    np.testing.assert_allclose(weights, tree.get_probs_in_period(period), rtol=0, atol=1e-12)
    cumulative_bau = original.emit.baseline_cumemit_periods
    q_ref = cumulative_bau[period] - cumulative_bau[0]
    cumulative_net = np.asarray([float(r["cumulative_emissions_1000_gtco2"])
                                 for r in reference_nodes])
    q_ratio = (cumulative_bau[period] - cumulative_net) / q_ref
    policy = np.asarray([float(r["mitigation"]) for r in rows])
    target = float(weights @ original.technology_by_year(policy)[elapsed])
    exogenous = original.technology_multiplier(REFERENCE_YEAR)

    def gap(b):
        return exogenous * (weights @ (1 + q_ratio)**(-b)) - target

    matched = brentq(gap, 0, 10, xtol=1e-14)
    return dict(matched=matched, illustrative_20pct=float(-np.log2(0.8))), dict(
        reference_year=REFERENCE_YEAR, q_ref_gtco2=float(1000 * q_ref),
        mean_original_multiplier_2100=target, exogenous_multiplier_2100=exogenous,
        reference_policy="tech_grid_004, optimal scenario in the 10-year comparison",
        reference_policy_source=source.relative_to(ROOT).as_posix())


def warm_start(name, delay):
    if name == "matched":
        return (SI_DATA / "quantity_learning_ref2100_2026-10-22" /
                f"technology_grid_quantity_ref2100_delay{delay or 10}_tasklocal" /
                ("delay" if delay else "optimal") / "policy.npz")
    return SI_DATA / "cost_floor_2026-10-22/floor_00" / SCENARIOS[delay] / "policy.npz"


def solve(output, name, b, delay):
    folder = output / name / SCENARIOS[delay]
    if (folder / "manifest.json").is_file():
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.run_revised_adjoint",
               "--tree", "full", "--tech-scale", "0", "--learning-reference-year",
               str(REFERENCE_YEAR), "--wright-exponent", str(b), "--fixed-years",
               str(delay), "--start", str(warm_start(name, delay)),
               "--safe-refinement", "--output", str(folder)]
    print(f"Solving {name} with {delay} years of delay", flush=True)
    log_path = folder.with_suffix(".log")
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Solve failed. See {log_path}")


def summarize(output, exponents, calibration):
    results = {}
    for name, b in exponents.items():
        model = build_saved_revised_model(DAMAGE, tech_scale=0,
            learning_reference_year=REFERENCE_YEAR, wright_exponent=b)
        reference_period = list(model.tree.calendar_years).index(REFERENCE_YEAR)
        elapsed = REFERENCE_YEAR - model.tree.base_year
        probabilities = model.tree.get_probs_in_period(reference_period)
        runs = {}
        for delay, label in SCENARIOS.items():
            folder = output / name / label
            manifest = json.loads((folder / "manifest.json").read_text())
            if (not manifest["local_stationarity_certified"] or manifest["fixed_years"] != delay
                    or manifest["learning_reference_year"] != REFERENCE_YEAR
                    or not np.isclose(manifest["wright_exponent"], b, rtol=0, atol=1e-12)):
                raise ValueError(f"Unexpected or uncertified solve: {folder}")
            with np.load(folder / "policy.npz", allow_pickle=False) as saved:
                policy = saved["mitigation"]
            utility, _ = model.value_and_gradient(policy)
            np.testing.assert_allclose(utility, manifest["final_utility"], rtol=0, atol=1e-9)
            row = dict(utility=utility,
                max_feasible_foc_gap_dollars_per_ton=manifest["final_feasible_foc_gap_dollars_per_ton"],
                mean_cost_multiplier_2100=float(probabilities @ model.technology_by_year(policy)[elapsed]))
            if delay == 0:
                optimal = policy
                diagnostics = model.diagnostics()
                price = -diagnostics["direct_cost_gradient"][0] / diagnostics["dollar_denominator"][0]
            else:
                row["dwl_pct_per_year"] = _dwl(model, optimal, policy, delay)
            runs[str(delay)] = row
        results[name] = dict(wright_exponent_minus_b=-b,
            shifted_stock_doubling_cost_reduction_pct=100*(1-2**(-b)),
            no_delay_price_2025_dollars_per_ton=float(price),
            no_delay_mitigation_2025_pct=100*float(optimal[0]), policies=runs)
    return dict(calibration=calibration, calibrations=results,
                dwl_definition="Annual consumption compensation during the entire delay window, in percent.")


def table_values(results):
    for group in results["calibrations"].values():
        yield [group["wright_exponent_minus_b"], group["no_delay_price_2025_dollars_per_ton"],
               *(group["policies"][str(delay)]["dwl_pct_per_year"] for delay in (5, 10, 15))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Output directory for local solves and their summary")
    mode.add_argument("--verify", action="store_true", help="Recalculate the packaged SI rows from saved policies")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    exponents, calibration = calibrate()
    if args.verify:
        summary = summarize(SAVED, exponents, calibration)
        published = json.loads((SAVED / "summary.json").read_text())
        np.testing.assert_allclose(list(table_values(summary)), list(table_values(published)),
                                   rtol=0, atol=1e-8)
    else:
        output = args.output.resolve()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(solve, output, name, b, delay)
                       for name, b in exponents.items() for delay in SCENARIOS]
            for future in futures:
                future.result()
        summary = summarize(output, exponents, calibration)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, (_, price, dwl5, dwl10, dwl15) in zip(exponents, table_values(summary)):
        print(f"{name}: 2025 price {price:.2f}; DWL {dwl5:.2f}%, {dwl10:.2f}%, {dwl15:.2f}%")


if __name__ == "__main__":
    main()
