"""Reproducible local command-line interface for the CVRP solver."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from parser import VRPParseError, parse_vrp_file
from solver import solve_cvrp
from validator import validate_solution


def run_benchmark(
    vrp_path: str | Path,
    time_limit: float = 30.0,
    seed: int = 42,
    capacity_override: int | None = None,
    max_vehicles: int | None = None,
) -> dict:
    """Parse, solve afresh, and independently validate a .vrp instance."""
    instance = parse_vrp_file(vrp_path)
    solve_res = solve_cvrp(
        instance,
        time_limit=time_limit,
        seed=seed,
        capacity_override=capacity_override,
        max_vehicles=max_vehicles,
    )
    val_res = validate_solution(
        instance,
        solve_res.routes,
        reported_distance=solve_res.total_distance,
        capacity_override=capacity_override,
        max_vehicles=max_vehicles,
    )
    return {
        "instance_name": instance.name,
        "dimension": instance.dimension,
        "num_customers": instance.num_customers,
        "depot_id": instance.depot_id,
        "capacity": solve_res.capacity_used,
        "max_vehicles": max_vehicles,
        "seed": solve_res.seed,
        "time_limit": solve_res.time_limit,
        "elapsed_time": solve_res.elapsed_time,
        "best_found_time": solve_res.best_found_time,
        "iterations_completed": solve_res.iterations_completed,
        "solver_feasible": solve_res.feasible_found,
        "validation_feasible": val_res.is_feasible,
        "validation_errors": list(val_res.errors),
        "total_distance": val_res.total_distance if val_res.is_feasible else solve_res.total_distance,
        "num_vehicles": val_res.num_vehicles,
        "customers_served": val_res.customers_served,
        "total_demand_served": val_res.total_demand_served,
        "routes": [list(r) for r in solve_res.routes],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible local CVRP solver (uses identical solver & defaults as app.py)."
    )
    parser.add_argument("vrp_file", help="Path to a compatible EUC_2D CVRP .vrp file.")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=30.0,
        help="Optimization wall-clock time limit in seconds (max 30.0, default: 30.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=None,
        help="Optional capacity override for scenario testing.",
    )
    parser.add_argument(
        "--max-vehicles",
        type=int,
        default=None,
        help="Optional fleet size limit for scenario testing.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full result as JSON.",
    )
    args = parser.parse_args(argv)

    try:
        result = run_benchmark(
            args.vrp_file,
            time_limit=args.time_limit,
            seed=args.seed,
            capacity_override=args.capacity,
            max_vehicles=args.max_vehicles,
        )
    except VRPParseError as exc:
        print(f"Parse Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Instance          : {result['instance_name']} ({result['dimension']} nodes, {result['num_customers']} customers)")
        print(f"Depot ID          : {result['depot_id']}")
        print(f"Capacity          : {result['capacity']}")
        print(f"Seed / Time Limit : {result['seed']} / {result['time_limit']:.2f}s")
        print(f"Elapsed Time      : {result['elapsed_time']:.4f}s")
        best_t = f"{result['best_found_time']:.4f}s" if result["best_found_time"] is not None else "N/A"
        print(f"Best Found Time   : {best_t}")
        print(f"Iterations        : {result['iterations_completed']}")
        print(f"Total Distance    : {result['total_distance']}")
        print(f"Vehicles Used     : {result['num_vehicles']}")
        print(f"Validation Status : {'FEASIBLE' if result['validation_feasible'] else 'INVALID / INFEASIBLE'}")
        if result["validation_errors"]:
            for err in result["validation_errors"]:
                print(f"  - Error: {err}")
        print(f"Routes ({len(result['routes'])}):")
        for idx, route in enumerate(result["routes"], start=1):
            print(f"  V{idx}: {' -> '.join(map(str, route))}")

    return 0 if result["validation_feasible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
