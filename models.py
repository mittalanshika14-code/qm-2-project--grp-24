"""Shared data models for the CVRP Decision-Support System."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CVRPInstance:
    """Parsed classical single-depot CVRP instance."""

    name: str
    problem_type: str
    dimension: int
    edge_weight_type: str
    capacity: int
    depot_id: int
    node_ids: tuple[int, ...]
    coords: dict[int, tuple[float, float]]
    demands: dict[int, int]
    comment: str = ""

    @property
    def customer_ids(self) -> tuple[int, ...]:
        """Return all non-depot node IDs in input order."""
        return tuple(nid for nid in self.node_ids if nid != self.depot_id)

    @property
    def num_customers(self) -> int:
        return self.dimension - 1

    @property
    def total_demand(self) -> int:
        return sum(self.demands[cid] for cid in self.customer_ids)


@dataclass(frozen=True)
class RouteDetail:
    """Detailed metrics for a single vehicle route."""

    vehicle_number: int
    route: tuple[int, ...]  # Full route [depot, ..., depot]
    customers: tuple[int, ...]  # Customer IDs only
    num_customers: int
    load: int
    capacity: int
    utilization_pct: float
    distance: int


@dataclass(frozen=True)
class ValidationResult:
    """Result of independent post-run solution validation."""

    is_feasible: bool
    errors: tuple[str, ...]
    total_distance: int
    num_vehicles: int
    customers_served: int
    total_demand_served: int
    route_details: tuple[RouteDetail, ...]


@dataclass(frozen=True)
class SolveResult:
    """Complete output of a CVRP solver run."""

    routes: tuple[tuple[int, ...], ...]
    total_distance: int | None
    elapsed_time: float
    best_found_time: float | None
    feasible_found: bool
    seed: int
    time_limit: float
    capacity_used: int
    max_vehicles: int | None
    iterations_completed: int
    status_message: str
    history: tuple[tuple[float, int], ...] = field(default_factory=tuple)
