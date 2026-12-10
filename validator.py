"""Independent post-run CVRP solution validator."""

from __future__ import annotations

import math
from typing import Sequence

from models import CVRPInstance, RouteDetail, ValidationResult


def euc_2d_distance(coord_a: tuple[float, float], coord_b: tuple[float, float]) -> int:
    """Compute TSPLIB EUC_2D integer edge distance: floor(sqrt(dx^2 + dy^2) + 0.5)."""
    dx = coord_a[0] - coord_b[0]
    dy = coord_a[1] - coord_b[1]
    return int(math.floor(math.sqrt(dx * dx + dy * dy) + 0.5))


def validate_solution(
    instance: CVRPInstance,
    routes: Sequence[Sequence[int]],
    reported_distance: int | None = None,
    capacity_override: int | None = None,
    max_vehicles: int | None = None,
    demands_override: dict[int, int] | None = None,
) -> ValidationResult:
    """Independently validate a CVRP solution against the instance data."""
    errors: list[str] = []
    capacity = capacity_override if capacity_override is not None else instance.capacity
    demands = demands_override if demands_override is not None else instance.demands
    depot = instance.depot_id
    expected_customers = set(instance.customer_ids)
    all_nodes = set(instance.node_ids)

    if capacity <= 0:
        errors.append(f"Effective vehicle capacity must be positive, got {capacity}.")

    if not routes:
        errors.append("Solution contains no routes.")

    if max_vehicles is not None and len(routes) > max_vehicles:
        errors.append(
            f"Fleet size constraint violated: {len(routes)} vehicles used, "
            f"maximum allowed is {max_vehicles}."
        )

    visited_counts: dict[int, int] = {}
    route_details: list[RouteDetail] = []
    total_distance = 0
    total_demand_served = 0

    for idx, raw_route in enumerate(routes, start=1):
        route = tuple(raw_route)
        if len(route) < 3:
            errors.append(
                f"Vehicle {idx}: route {list(route)} is empty or malformed "
                "(must contain depot, at least one customer, and return to depot)."
            )
            continue

        if route[0] != depot or route[-1] != depot:
            errors.append(
                f"Vehicle {idx}: route must start and end at depot {depot}, "
                f"got start={route[0]}, end={route[-1]}."
            )

        # Check interior nodes
        interior = route[1:-1]
        if not interior:
            errors.append(f"Vehicle {idx}: route has no customer visits.")
            continue

        route_load = 0
        route_dist = 0
        valid_nodes_for_dist = True

        for nid in route:
            if nid not in all_nodes:
                errors.append(f"Vehicle {idx}: unknown node ID {nid} in route.")
                valid_nodes_for_dist = False

        for nid in interior:
            if nid == depot:
                errors.append(
                    f"Vehicle {idx}: depot {depot} appears in the middle of the route."
                )
                continue
            if nid in expected_customers:
                visited_counts[nid] = visited_counts.get(nid, 0) + 1
                route_load += demands[nid]

        if valid_nodes_for_dist:
            for a, b in zip(route[:-1], route[1:]):
                route_dist += euc_2d_distance(instance.coords[a], instance.coords[b])

        if route_load > capacity:
            errors.append(
                f"Vehicle {idx}: route load {route_load} exceeds capacity {capacity}."
            )

        util_pct = (route_load / capacity * 100.0) if capacity > 0 else 0.0
        route_details.append(
            RouteDetail(
                vehicle_number=idx,
                route=route,
                customers=tuple(interior),
                num_customers=len(interior),
                load=route_load,
                capacity=capacity,
                utilization_pct=util_pct,
                distance=route_dist,
            )
        )
        total_distance += route_dist
        total_demand_served += route_load

    missing_customers = sorted(expected_customers - set(visited_counts.keys()))
    if missing_customers:
        sample = missing_customers[:10]
        errors.append(
            f"{len(missing_customers)} customer(s) omitted (e.g., {sample})."
        )

    duplicated_customers = sorted(
        cid for cid, count in visited_counts.items() if count > 1
    )
    if duplicated_customers:
        sample = duplicated_customers[:10]
        errors.append(
            f"{len(duplicated_customers)} customer(s) visited more than once (e.g., {sample})."
        )

    sum_route_distances = sum(rd.distance for rd in route_details)
    if total_distance != sum_route_distances:
        errors.append(
            f"Internal distance mismatch: total {total_distance} != sum of routes {sum_route_distances}."
        )

    if reported_distance is not None and reported_distance != total_distance:
        errors.append(
            f"Reported distance ({reported_distance}) does not match independently "
            f"computed EUC_2D distance ({total_distance})."
        )

    is_feasible = len(errors) == 0
    customers_served = sum(1 for cid in expected_customers if visited_counts.get(cid, 0) == 1)

    return ValidationResult(
        is_feasible=is_feasible,
        errors=tuple(errors),
        total_distance=total_distance,
        num_vehicles=len(route_details),
        customers_served=customers_served,
        total_demand_served=total_demand_served,
        route_details=tuple(route_details),
    )
