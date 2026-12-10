"""Comprehensive unit and integration tests for parser, validator, solver, visualization, and insights."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from insights import generate_management_insights
from parser import VRPParseError, parse_vrp_file, parse_vrp_text
from solver import solve_cvrp
from validator import euc_2d_distance, validate_solution
from visualization import (
    build_convergence_chart,
    build_distance_chart,
    build_route_map,
    build_utilization_chart,
)

SAMPLE_VRP = """\
NAME : sample_small
TYPE : CVRP
DIMENSION : 6
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 3 4
3 6 8
4 -3 4
5 0 10
6 5 0
DEMAND_SECTION
1 0
2 4
3 4
4 3
5 3
6 5
DEPOT_SECTION
1
-1
EOF
"""


class TestParser(unittest.TestCase):
    def test_valid_parse_arbitrary_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "arbitrary_client_file_name.vrp"
            p.write_text(SAMPLE_VRP, encoding="utf-8")
            inst = parse_vrp_file(p)
            self.assertEqual(inst.dimension, 6)
            self.assertEqual(inst.num_customers, 5)
            self.assertEqual(inst.depot_id, 1)
            self.assertEqual(inst.capacity, 10)

    def test_empty_or_malformed(self) -> None:
        with self.assertRaises(VRPParseError):
            parse_vrp_text("")
        with self.assertRaises(VRPParseError):
            parse_vrp_text("INVALID HEADER WITHOUT COLON\n")

    def test_unsupported_type_and_edge_weight(self) -> None:
        bad_type = SAMPLE_VRP.replace("TYPE : CVRP", "TYPE : TSP")
        with self.assertRaises(VRPParseError):
            parse_vrp_text(bad_type)

        bad_ew = SAMPLE_VRP.replace("EDGE_WEIGHT_TYPE : EUC_2D", "EDGE_WEIGHT_TYPE : GEO")
        with self.assertRaises(VRPParseError):
            parse_vrp_text(bad_ew)

    def test_missing_required_sections(self) -> None:
        no_demand = SAMPLE_VRP.split("DEMAND_SECTION")[0] + "DEPOT_SECTION\n1\n-1\nEOF\n"
        with self.assertRaises(VRPParseError):
            parse_vrp_text(no_demand)

    def test_invalid_demand_values(self) -> None:
        neg_dem = SAMPLE_VRP.replace("2 4", "2 -5", 1)
        # Replace only in DEMAND_SECTION
        parts = SAMPLE_VRP.split("DEMAND_SECTION")
        bad = parts[0] + "DEMAND_SECTION" + parts[1].replace("2 4", "2 -5", 1)
        with self.assertRaises(VRPParseError):
            parse_vrp_text(bad)

        non_num = parts[0] + "DEMAND_SECTION" + parts[1].replace("2 4", "2 abc", 1)
        with self.assertRaises(VRPParseError):
            parse_vrp_text(non_num)

    def test_duplicate_node_ids(self) -> None:
        dup = SAMPLE_VRP.replace("6 5 0", "5 5 0", 1)
        with self.assertRaises(VRPParseError):
            parse_vrp_text(dup)

    def test_missing_depot_info(self) -> None:
        no_depot = SAMPLE_VRP.replace("DEPOT_SECTION\n1\n-1", "DEPOT_SECTION\n-1")
        with self.assertRaises(VRPParseError):
            parse_vrp_text(no_depot)

        bad_depot_id = SAMPLE_VRP.replace("DEPOT_SECTION\n1\n-1", "DEPOT_SECTION\n999\n-1")
        with self.assertRaises(VRPParseError):
            parse_vrp_text(bad_depot_id)


class TestValidatorAndSolver(unittest.TestCase):
    def setUp(self) -> None:
        self.inst = parse_vrp_text(SAMPLE_VRP, "sample.vrp")

    def test_euc2d_rounding(self) -> None:
        self.assertEqual(euc_2d_distance((0, 0), (3, 4)), 5)
        self.assertEqual(euc_2d_distance((0, 0), (1, 1)), 1)  # sqrt(2)=1.414 -> 1
        self.assertEqual(euc_2d_distance((0, 0), (1, 2)), 2)  # sqrt(5)=2.236 -> 2

    def test_solver_and_independent_validation(self) -> None:
        res = solve_cvrp(self.inst, time_limit=1.0, seed=42)
        self.assertTrue(res.feasible_found)
        self.assertLessEqual(res.elapsed_time, 1.5)
        val = validate_solution(self.inst, res.routes, reported_distance=res.total_distance)
        self.assertTrue(val.is_feasible)
        self.assertEqual(val.customers_served, 5)
        self.assertEqual(val.total_demand_served, 19)

    def test_validator_catches_capacity_violation(self) -> None:
        # All customers in one route: load = 19 > 10
        bad_routes = [[1, 2, 3, 4, 5, 6, 1]]
        val = validate_solution(self.inst, bad_routes)
        self.assertFalse(val.is_feasible)
        self.assertTrue(any("exceeds capacity" in e for e in val.errors))

    def test_validator_catches_missing_and_duplicate_customers(self) -> None:
        # Customer 6 omitted, customer 2 duplicated
        bad_routes = [[1, 2, 3, 1], [1, 2, 4, 5, 1]]
        val = validate_solution(self.inst, bad_routes)
        self.assertFalse(val.is_feasible)
        self.assertTrue(any("omitted" in e for e in val.errors))
        self.assertTrue(any("visited more than once" in e for e in val.errors))

    def test_validator_catches_distance_mismatch(self) -> None:
        res = solve_cvrp(self.inst, time_limit=0.5, seed=42)
        val = validate_solution(self.inst, res.routes, reported_distance=(res.total_distance or 0) + 10)
        self.assertFalse(val.is_feasible)
        self.assertTrue(any("does not match" in e for e in val.errors))

    def test_different_seeds_and_repeated_runs(self) -> None:
        r1 = solve_cvrp(self.inst, time_limit=0.5, seed=42)
        r2 = solve_cvrp(self.inst, time_limit=0.5, seed=42)
        r3 = solve_cvrp(self.inst, time_limit=0.5, seed=7)
        self.assertEqual(r1.total_distance, r2.total_distance)
        self.assertTrue(r3.feasible_found)

    def test_scenarios_and_invalid_scenario_inputs(self) -> None:
        # Invalid capacity <= 0
        res_bad_cap = solve_cvrp(self.inst, time_limit=0.5, capacity_override=0)
        self.assertFalse(res_bad_cap.feasible_found)

        # Capacity smaller than max customer demand (5)
        res_too_small = solve_cvrp(self.inst, time_limit=0.5, capacity_override=4)
        self.assertFalse(res_too_small.feasible_found)

        # Impossible fleet size (1 vehicle for total demand 19, cap 10)
        res_fleet = solve_cvrp(self.inst, time_limit=0.5, max_vehicles=1)
        self.assertFalse(res_fleet.feasible_found)

        # Increased capacity scenario
        res_big_cap = solve_cvrp(self.inst, time_limit=0.5, capacity_override=20)
        val_big = validate_solution(self.inst, res_big_cap.routes, capacity_override=20)
        self.assertTrue(val_big.is_feasible)
        self.assertEqual(val_big.num_vehicles, 1)

    def test_visualization_and_insights(self) -> None:
        res = solve_cvrp(self.inst, time_limit=0.5, seed=42)
        val = validate_solution(self.inst, res.routes, reported_distance=res.total_distance)
        fig_map = build_route_map(self.inst, val)
        fig_util = build_utilization_chart(val)
        fig_dist = build_distance_chart(val)
        fig_conv = build_convergence_chart(res.history)
        self.assertGreater(len(fig_map.data), 0)
        self.assertGreater(len(fig_util.data), 0)
        self.assertGreater(len(fig_dist.data), 0)
        self.assertGreater(len(fig_conv.data), 0)

        ins = generate_management_insights(self.inst, val)
        self.assertTrue(len(ins["observed_facts"]) > 0)
        self.assertTrue(len(ins["recommendations"]) > 0)


if __name__ == "__main__":
    unittest.main()
