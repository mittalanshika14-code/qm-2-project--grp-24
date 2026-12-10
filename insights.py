"""Dynamic management insights computed strictly from actual instance and solution data."""

from __future__ import annotations

import statistics

from models import CVRPInstance, ValidationResult


def generate_management_insights(
    instance: CVRPInstance,
    validation: ValidationResult,
    capacity_override: int | None = None,
) -> dict[str, list[str]]:
    """Compute observed facts and operational recommendations from actual results."""
    facts: list[str] = []
    recommendations: list[str] = []

    if not validation.route_details:
        facts.append("No valid routes are available to analyze.")
        return {"observed_facts": facts, "recommendations": recommendations}

    cap = capacity_override if capacity_override is not None else instance.capacity
    utils = [rd.utilization_pct for rd in validation.route_details]
    dists = [rd.distance for rd in validation.route_details]
    stops = [rd.num_customers for rd in validation.route_details]
    demands = [instance.demands[cid] for cid in instance.customer_ids]

    avg_util = statistics.mean(utils)
    min_util = min(utils)
    max_util = max(utils)
    avg_dist = statistics.mean(dists)
    max_dist = max(dists)
    min_dist = min(dists)

    high_util_vehicles = [rd for rd in validation.route_details if rd.utilization_pct >= 90.0]
    low_util_vehicles = [rd for rd in validation.route_details if rd.utilization_pct < 60.0]
    long_routes = [rd for rd in validation.route_details if rd.distance > avg_dist * 1.35]

    # Theoretical minimum vehicles by total demand / capacity
    import math
    theoretical_min_vehicles = math.ceil(instance.total_demand / cap) if cap > 0 else 0
    extra_vehicles = validation.num_vehicles - theoretical_min_vehicles

    # Observed facts
    facts.append(
        f"Fleet utilization across {validation.num_vehicles} active vehicles averages "
        f"{avg_util:.1f}% (range: {min_util:.1f}% to {max_util:.1f}%)."
    )
    facts.append(
        f"Theoretical capacity lower bound is {theoretical_min_vehicles} vehicle(s) "
        f"(total demand {instance.total_demand} / capacity {cap}); the current plan uses "
        f"{validation.num_vehicles} vehicle(s) ({extra_vehicles} above the pure-capacity bound)."
    )
    facts.append(
        f"Route distances average {avg_dist:.1f} units (min: {min_dist}, max: {max_dist}), "
        f"with customer counts per route ranging from {min(stops)} to {max(stops)}."
    )

    if high_util_vehicles:
        v_list = ", ".join(f"V{rd.vehicle_number} ({rd.utilization_pct:.1f}%)" for rd in high_util_vehicles[:6])
        more = f" and {len(high_util_vehicles) - 6} more" if len(high_util_vehicles) > 6 else ""
        facts.append(
            f"{len(high_util_vehicles)} vehicle(s) operate at >=90% capacity: {v_list}{more}."
        )

    if low_util_vehicles:
        v_list = ", ".join(f"V{rd.vehicle_number} ({rd.utilization_pct:.1f}%)" for rd in low_util_vehicles[:6])
        more = f" and {len(low_util_vehicles) - 6} more" if len(low_util_vehicles) > 6 else ""
        facts.append(
            f"{len(low_util_vehicles)} vehicle(s) operate below 60% capacity: {v_list}{more}."
        )

    if long_routes:
        r_list = ", ".join(f"V{rd.vehicle_number} ({rd.distance} units)" for rd in long_routes[:5])
        facts.append(
            f"{len(long_routes)} route(s) exceed 135% of average route distance: {r_list}."
        )

    avg_dem = statistics.mean(demands)
    max_dem = max(demands)
    large_customers = [cid for cid in instance.customer_ids if instance.demands[cid] > cap * 0.4]
    facts.append(
        f"Customer demand averages {avg_dem:.1f} units (max: {max_dem}, which is "
        f"{(max_dem / cap * 100):.1f}% of vehicle capacity); {len(large_customers)} customer(s) "
        f"individually consume >40% of a vehicle's capacity."
    )

    # Recommendations / operational hypotheses (clearly separated from facts)
    if low_util_vehicles and extra_vehicles > 0:
        recommendations.append(
            "Because some vehicles are under-utilized (<60%) and the fleet exceeds the pure-capacity "
            "lower bound, geographic dispersion or tight bin-packing around high-demand stops may be "
            "preventing further route consolidation. Test an increased-capacity scenario to quantify potential fleet savings."
        )
    if long_routes:
        recommendations.append(
            "Long-distance routes (>135% of mean) likely serve outlying customer clusters. "
            "Inspect these routes in Vehicle Analysis to evaluate whether dedicated regional dispatch or "
            "vehicle sizing adjustments could reduce deadhead travel."
        )
    if high_util_vehicles:
        recommendations.append(
            "Vehicles operating near capacity (>=90%) have minimal buffer for demand surges. "
            "Use Scenario Comparison (+10% or +20% demand) to test operational resilience."
        )
    if max(stops) - min(stops) > max(5, statistics.mean(stops) * 0.75):
        recommendations.append(
            "Stop-count imbalance across routes is notable; if driver shift duration or service time per "
            "stop is a concern in practice, review the high-stop routes for workload balancing."
        )
    if not recommendations:
        recommendations.append(
            "Fleet utilization and route distances are well balanced across vehicles; "
            "use Scenario Comparison to stress-test demand growth or fleet restrictions."
        )

    return {"observed_facts": facts, "recommendations": recommendations}
