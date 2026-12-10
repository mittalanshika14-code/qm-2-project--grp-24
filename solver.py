"""Self-implemented CVRP heuristic/metaheuristic solver with strict 30s deadline."""

from __future__ import annotations

import math
import random
import time
from typing import Callable

import numpy as np

from models import CVRPInstance, SolveResult


def _build_distance_matrix(coords_arr: np.ndarray) -> np.ndarray:
    """Build TSPLIB EUC_2D integer distance matrix using vectorized NumPy."""
    dx = coords_arr[:, 0:1] - coords_arr[:, 0:1].T
    dy = coords_arr[:, 1:2] - coords_arr[:, 1:2].T
    return np.floor(np.sqrt(dx * dx + dy * dy) + 0.5).astype(np.int64)


def _route_distance(route: list[int], dist: list[list[int]]) -> int:
    """Compute integer distance of a single route (depot 0 implicit at ends)."""
    if not route:
        return 0
    total = dist[0][route[0]] + dist[route[-1]][0]
    for i in range(len(route) - 1):
        total += dist[route[i]][route[i + 1]]
    return total


def _total_distance(routes: list[list[int]], dist: list[list[int]]) -> int:
    return sum(_route_distance(r, dist) for r in routes)


def _clarke_wright_savings(
    n_cust: int,
    demands: list[int],
    capacity: int,
    dist: list[list[int]],
    lam: float = 1.0,
    deadline: float = float("inf"),
) -> list[list[int]] | None:
    """Parallel Clarke-Wright savings construction."""
    # Start with singleton routes: route_id 1..n_cust
    routes: dict[int, list[int]] = {i: [i] for i in range(1, n_cust + 1)}
    loads: dict[int, int] = {i: demands[i] for i in range(1, n_cust + 1)}
    node_route: list[int] = list(range(n_cust + 1))  # node_route[i] = route_id

    savings: list[tuple[int, int, int]] = []
    d0 = dist[0]
    for i in range(1, n_cust + 1):
        if i % 64 == 0 and time.monotonic() >= deadline:
            return None
        di = dist[i]
        d0i = d0[i]
        for j in range(i + 1, n_cust + 1):
            s = int(d0i + d0[j] - lam * di[j])
            if s > 0:
                savings.append((s, i, j))

    savings.sort(key=lambda x: x[0], reverse=True)

    for idx, (_, i, j) in enumerate(savings):
        if idx % 2048 == 0 and time.monotonic() >= deadline:
            break
        ri = node_route[i]
        rj = node_route[j]
        if ri == rj:
            continue
        if loads[ri] + loads[rj] > capacity:
            continue

        route_i = routes[ri]
        route_j = routes[rj]
        # i and j must be endpoints of their respective routes
        i_is_first = route_i[0] == i
        i_is_last = route_i[-1] == i
        j_is_first = route_j[0] == j
        j_is_last = route_j[-1] == j

        if not ((i_is_first or i_is_last) and (j_is_first or j_is_last)):
            continue

        # Orient so route_i ends with i and route_j starts with j
        if i_is_first and not i_is_last:
            route_i.reverse()
        if j_is_last and not j_is_first:
            route_j.reverse()

        route_i.extend(route_j)
        loads[ri] += loads[rj]
        for node in route_j:
            node_route[node] = ri
        del routes[rj]
        del loads[rj]

    return [r for r in routes.values() if r]


def _two_opt_route(route: list[int], dist: list[list[int]]) -> bool:
    """Intra-route 2-opt first-improvement until local optimum."""
    n = len(route)
    if n < 3:
        return False
    improved = False
    while True:
        found = False
        for i in range(n - 1):
            a = 0 if i == 0 else route[i - 1]
            b = route[i]
            dab = dist[a][b]
            for j in range(i + 1, n):
                c = route[j]
                d = 0 if j == n - 1 else route[j + 1]
                delta = (dist[a][c] + dist[b][d]) - (dab + dist[c][d])
                if delta < 0:
                    route[i : j + 1] = reversed(route[i : j + 1])
                    found = True
                    improved = True
                    b = route[i]
                    dab = dist[a][b]
        if not found:
            break
    return improved


def _build_pos_maps(routes: list[list[int]], n_cust: int) -> tuple[list[int], list[int]]:
    route_of = [-1] * (n_cust + 1)
    pos_of = [-1] * (n_cust + 1)
    for r_idx, r in enumerate(routes):
        for p_idx, node in enumerate(r):
            route_of[node] = r_idx
            pos_of[node] = p_idx
    return route_of, pos_of


def _vnd_polish(
    routes: list[list[int]],
    loads: list[int],
    demands: list[int],
    capacity: int,
    dist: list[list[int]],
    neighbors: list[list[int]],
    n_cust: int,
    deadline: float,
) -> tuple[list[list[int]], list[int]]:
    """Variable Neighborhood Descent using candidate neighbor lists."""
    for r in routes:
        if time.monotonic() >= deadline:
            return routes, loads
        _two_opt_route(r, dist)

    route_of, pos_of = _build_pos_maps(routes, n_cust)

    for _pass in range(25):
        if time.monotonic() >= deadline:
            break
        improved = False

        # 1. Relocate (1-0) using candidate neighbors
        for u in range(1, n_cust + 1):
            if u % 64 == 0 and time.monotonic() >= deadline:
                break
            ru = route_of[u]
            pu = pos_of[u]
            r_u = routes[ru]
            prev_u = 0 if pu == 0 else r_u[pu - 1]
            next_u = 0 if pu == len(r_u) - 1 else r_u[pu + 1]
            rem_delta = dist[prev_u][next_u] - (dist[prev_u][u] + dist[u][next_u])
            du = demands[u]

            best_delta = 0
            best_target: tuple[int, int] | None = None  # (rv, insert_pos)

            for v in neighbors[u]:
                rv = route_of[v]
                if rv == ru:
                    continue
                if loads[rv] + du > capacity:
                    continue
                pv = pos_of[v]
                r_v = routes[rv]
                # Try inserting u after v
                next_v = 0 if pv == len(r_v) - 1 else r_v[pv + 1]
                ins_after = (dist[v][u] + dist[u][next_v]) - dist[v][next_v]
                delta = rem_delta + ins_after
                if delta < best_delta:
                    best_delta = delta
                    best_target = (rv, pv + 1)

                # Try inserting u before v
                prev_v = 0 if pv == 0 else r_v[pv - 1]
                ins_before = (dist[prev_v][u] + dist[u][v]) - dist[prev_v][v]
                delta_b = rem_delta + ins_before
                if delta_b < best_delta:
                    best_delta = delta_b
                    best_target = (rv, pv)

            if best_target is not None:
                rv, ins_pos = best_target
                r_u.pop(pu)
                loads[ru] -= du
                routes[rv].insert(ins_pos, u)
                loads[rv] += du
                # Update position maps for affected routes
                for idx, node in enumerate(r_u):
                    pos_of[node] = idx
                for idx, node in enumerate(routes[rv]):
                    route_of[node] = rv
                    pos_of[node] = idx
                improved = True

        if time.monotonic() >= deadline:
            break

        # 2. Swap (1-1) using candidate neighbors
        for u in range(1, n_cust + 1):
            if u % 64 == 0 and time.monotonic() >= deadline:
                break
            ru = route_of[u]
            pu = pos_of[u]
            r_u = routes[ru]
            prev_u = 0 if pu == 0 else r_u[pu - 1]
            next_u = 0 if pu == len(r_u) - 1 else r_u[pu + 1]
            du = demands[u]
            old_u_cost = dist[prev_u][u] + dist[u][next_u]

            best_delta = 0
            best_v = -1

            for v in neighbors[u]:
                rv = route_of[v]
                if rv == ru:
                    continue
                dv = demands[v]
                if loads[ru] - du + dv > capacity or loads[rv] - dv + du > capacity:
                    continue
                pv = pos_of[v]
                r_v = routes[rv]
                prev_v = 0 if pv == 0 else r_v[pv - 1]
                next_v = 0 if pv == len(r_v) - 1 else r_v[pv + 1]

                new_u_cost = dist[prev_u][v] + dist[v][next_u]
                old_v_cost = dist[prev_v][v] + dist[v][next_v]
                new_v_cost = dist[prev_v][u] + dist[u][next_v]
                delta = (new_u_cost + new_v_cost) - (old_u_cost + old_v_cost)
                if delta < best_delta:
                    best_delta = delta
                    best_v = v

            if best_v != -1:
                v = best_v
                rv = route_of[v]
                pv = pos_of[v]
                r_u[pu] = v
                routes[rv][pv] = u
                loads[ru] += demands[v] - du
                loads[rv] += du - demands[v]
                route_of[u], route_of[v] = rv, ru
                pos_of[u], pos_of[v] = pv, pu
                improved = True

        if time.monotonic() >= deadline:
            break

        # 3. Inter-route 2-opt* (tail exchange)
        for u in range(1, n_cust + 1):
            if u % 64 == 0 and time.monotonic() >= deadline:
                break
            ru = route_of[u]
            pu = pos_of[u]
            r_u = routes[ru]
            next_u = 0 if pu == len(r_u) - 1 else r_u[pu + 1]

            # Prefix load of r_u up to pu (inclusive)
            pref_u = sum(demands[x] for x in r_u[: pu + 1])
            suff_u = loads[ru] - pref_u

            for v in neighbors[u]:
                rv = route_of[v]
                if rv == ru:
                    continue
                pv = pos_of[v]
                r_v = routes[rv]
                next_v = 0 if pv == len(r_v) - 1 else r_v[pv + 1]

                pref_v = sum(demands[x] for x in r_v[: pv + 1])
                suff_v = loads[rv] - pref_v

                if pref_u + suff_v <= capacity and pref_v + suff_u <= capacity:
                    delta = (dist[u][next_v] + dist[v][next_u]) - (
                        dist[u][next_u] + dist[v][next_v]
                    )
                    if delta < 0:
                        new_ru = r_u[: pu + 1] + r_v[pv + 1 :]
                        new_rv = r_v[: pv + 1] + r_u[pu + 1 :]
                        routes[ru] = new_ru
                        routes[rv] = new_rv
                        loads[ru] = pref_u + suff_v
                        loads[rv] = pref_v + suff_u
                        for idx, node in enumerate(new_ru):
                            route_of[node] = ru
                            pos_of[node] = idx
                        for idx, node in enumerate(new_rv):
                            route_of[node] = rv
                            pos_of[node] = idx
                        improved = True
                        break  # r_u changed; move to next u

        # Clean up any empty routes and polish intra-route 2-opt
        if improved:
            non_empty = [(r, l) for r, l in zip(routes, loads) if r]
            if len(non_empty) != len(routes):
                routes = [r for r, _ in non_empty]
                loads = [l for _, l in non_empty]
            for r in routes:
                if time.monotonic() >= deadline:
                    break
                _two_opt_route(r, dist)
            route_of, pos_of = _build_pos_maps(routes, n_cust)
        else:
            break

    # Final intra-route 2-opt cleanup
    non_empty = [(r, l) for r, l in zip(routes, loads) if r]
    routes = [r for r, _ in non_empty]
    loads = [l for _, l in non_empty]
    for r in routes:
        if time.monotonic() >= deadline:
            break
        _two_opt_route(r, dist)
    return routes, loads


def _select_operator(weights: list[float], rng: random.Random) -> int:
    """Roulette-wheel selection over adaptive operator weights."""
    total = sum(weights)
    if total <= 0:
        return rng.randrange(len(weights))
    r = rng.random() * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if r <= acc:
            return idx
    return len(weights) - 1


def _destroy_radial(
    routes: list[list[int]],
    neighbors: list[list[int]],
    n_cust: int,
    k: int,
    rng: random.Random,
) -> set[int]:
    """Radial spatial removal around a random seed customer."""
    seed_cust = rng.randint(1, n_cust)
    removed = {seed_cust}
    for nb in neighbors[seed_cust]:
        if len(removed) >= k:
            break
        removed.add(nb)
    return removed


def _destroy_sisr_string(
    routes: list[list[int]],
    neighbors: list[list[int]],
    n_cust: int,
    k: int,
    rng: random.Random,
) -> set[int]:
    """SISR-inspired consecutive customer string removal across adjacent routes."""
    route_of, pos_of = _build_pos_maps(routes, n_cust)
    seed_cust = rng.randint(1, n_cust)
    removed: set[int] = set()
    visited_routes: set[int] = set()

    candidates = [seed_cust] + neighbors[seed_cust]
    for cust in candidates:
        if len(removed) >= k:
            break
        r_idx = route_of[cust]
        if r_idx in visited_routes or r_idx < 0:
            continue
        visited_routes.add(r_idx)
        r = routes[r_idx]
        if not r:
            continue
        remaining_budget = k - len(removed)
        str_len = min(len(r), remaining_budget, rng.randint(2, max(2, min(8, len(r)))))
        pos = pos_of[cust]
        start = max(0, min(len(r) - str_len, pos - rng.randint(0, str_len - 1)))
        for node in r[start : start + str_len]:
            removed.add(node)
    return removed


def _destroy_worst_edge(
    routes: list[list[int]],
    dist: list[list[int]],
    k: int,
    rng: random.Random,
) -> set[int]:
    """Remove customers with highest detour savings (randomized tournament)."""
    savings_list: list[tuple[int, int]] = []
    for r in routes:
        r_len = len(r)
        for idx, u in enumerate(r):
            prev_n = 0 if idx == 0 else r[idx - 1]
            next_n = 0 if idx == r_len - 1 else r[idx + 1]
            detour = (dist[prev_n][u] + dist[u][next_n]) - dist[prev_n][next_n]
            savings_list.append((detour, u))
    savings_list.sort(key=lambda x: x[0], reverse=True)
    removed: set[int] = set()
    pool = savings_list[: max(k * 2, len(savings_list))]
    while len(removed) < k and pool:
        # Bias toward highest-detour customers (SISR/ALNS randomized selection)
        pick = int((rng.random() ** 2) * len(pool))
        _, u = pool.pop(pick)
        removed.add(u)
    return removed


def _ruin_and_recreate(
    routes: list[list[int]],
    loads: list[int],
    demands: list[int],
    capacity: int,
    dist: list[list[int]],
    neighbors: list[list[int]],
    n_cust: int,
    max_vehicles: int | None,
    destroy_op: int,
    repair_op: int,
    rng: random.Random,
    deadline: float,
) -> tuple[list[list[int]], list[int]]:
    """ALNS ruin-and-recreate with radial, SISR-string, and worst-edge destroy + Regret-2/greedy repair."""
    new_routes = [r[:] for r in routes]
    new_loads = loads[:]

    k = rng.randint(max(4, min(12, n_cust // 4)), max(6, min(38, n_cust // 6)))
    if destroy_op == 0:
        removed_set = _destroy_radial(new_routes, neighbors, n_cust, k, rng)
    elif destroy_op == 1:
        removed_set = _destroy_sisr_string(new_routes, neighbors, n_cust, k, rng)
    else:
        removed_set = _destroy_worst_edge(new_routes, dist, k, rng)

    removed = list(removed_set)
    for r_idx in range(len(new_routes)):
        if time.monotonic() >= deadline:
            break
        kept: list[int] = []
        load_sum = 0
        for node in new_routes[r_idx]:
            if node not in removed_set:
                kept.append(node)
                load_sum += demands[node]
        new_routes[r_idx] = kept
        new_loads[r_idx] = load_sum

    # Drop empty routes
    non_empty = [(r, l) for r, l in zip(new_routes, new_loads) if r]
    new_routes = [r for r, _ in non_empty]
    new_loads = [l for _, l in non_empty]

    # Recreate using selected repair operator (0: Regret-2, 1: Greedy cheapest insertion)
    rng.shuffle(removed)
    uninserted = removed

    if repair_op == 1:
        # Greedy cheapest feasible insertion
        for u in uninserted:
            if time.monotonic() >= deadline:
                break
            du = demands[u]
            best_cost = 10**15
            best_target: tuple[int, int] | None = None
            for r_idx, r in enumerate(new_routes):
                if new_loads[r_idx] + du > capacity:
                    continue
                r_len = len(r)
                for pos in range(r_len + 1):
                    prev_n = 0 if pos == 0 else r[pos - 1]
                    next_n = 0 if pos == r_len else r[pos]
                    delta = dist[prev_n][u] + dist[u][next_n] - dist[prev_n][next_n]
                    if delta < best_cost:
                        best_cost = delta
                        best_target = (r_idx, pos)
            if best_target is None:
                new_routes.append([u])
                new_loads.append(du)
            else:
                r_idx, pos = best_target
                new_routes[r_idx].insert(pos, u)
                new_loads[r_idx] += du
        return new_routes, new_loads

    while uninserted and time.monotonic() < deadline:
        best_choice_idx = -1
        best_regret = -1
        best_ins: tuple[int, int, int] | None = None  # (r_idx, pos, cost)

        for idx, u in enumerate(uninserted):
            du = demands[u]
            best1_cost = 10**15
            best1_target: tuple[int, int] | None = None
            best2_cost = 10**15

            for r_idx, r in enumerate(new_routes):
                if new_loads[r_idx] + du > capacity:
                    continue
                r_len = len(r)
                for pos in range(r_len + 1):
                    prev_n = 0 if pos == 0 else r[pos - 1]
                    next_n = 0 if pos == r_len else r[pos]
                    delta = dist[prev_n][u] + dist[u][next_n] - dist[prev_n][next_n]
                    if delta < best1_cost:
                        best2_cost = best1_cost
                        best1_cost = delta
                        best1_target = (r_idx, pos)
                    elif delta < best2_cost:
                        best2_cost = delta

            if best1_target is None:
                new_cost = 2 * dist[0][u]
                regret = 10**12
                target = (-1, 0)
            else:
                regret = (best2_cost - best1_cost) if best2_cost < 10**14 else 10**9
                target = best1_target
                new_cost = best1_cost

            if regret > best_regret:
                best_regret = regret
                best_choice_idx = idx
                best_ins = (target[0], target[1], new_cost)

        if best_choice_idx == -1 or best_ins is None:
            break

        u = uninserted.pop(best_choice_idx)
        r_idx, pos, _ = best_ins
        if r_idx == -1:
            new_routes.append([u])
            new_loads.append(demands[u])
        else:
            new_routes[r_idx].insert(pos, u)
            new_loads[r_idx] += demands[u]

    return new_routes, new_loads


def _try_reduce_routes(
    routes: list[list[int]],
    loads: list[int],
    demands: list[int],
    capacity: int,
    dist: list[list[int]],
    max_vehicles: int,
    deadline: float,
) -> tuple[list[list[int]], list[int]]:
    """Attempt to pack customers from smallest routes into others to satisfy max_vehicles."""
    routes = [r[:] for r in routes]
    loads = loads[:]
    while len(routes) > max_vehicles and time.monotonic() < deadline:
        # Sort routes by number of customers ascending
        order = sorted(range(len(routes)), key=lambda i: (len(routes[i]), loads[i]))
        reduced = False
        for src_idx in order:
            src_route = routes[src_idx]
            temp_routes = [r[:] for i, r in enumerate(routes) if i != src_idx]
            temp_loads = [l for i, l in enumerate(loads) if i != src_idx]
            all_inserted = True
            for u in sorted(src_route, key=lambda x: demands[x], reverse=True):
                du = demands[u]
                best_delta = 10**15
                best_pos: tuple[int, int] | None = None
                for r_idx, r in enumerate(temp_routes):
                    if temp_loads[r_idx] + du > capacity:
                        continue
                    for pos in range(len(r) + 1):
                        prev_n = 0 if pos == 0 else r[pos - 1]
                        next_n = 0 if pos == len(r) else r[pos]
                        delta = dist[prev_n][u] + dist[u][next_n] - dist[prev_n][next_n]
                        if delta < best_delta:
                            best_delta = delta
                            best_pos = (r_idx, pos)
                if best_pos is None:
                    all_inserted = False
                    break
                r_idx, pos = best_pos
                temp_routes[r_idx].insert(pos, u)
                temp_loads[r_idx] += du
            if all_inserted:
                routes = temp_routes
                loads = temp_loads
                reduced = True
                break
        if not reduced:
            break
    return routes, loads


def solve_cvrp(
    instance: CVRPInstance,
    time_limit: float = 30.0,
    seed: int = 42,
    capacity_override: int | None = None,
    max_vehicles: int | None = None,
    demands_override: dict[int, int] | None = None,
    progress_callback: Callable[[float, int, int], None] | None = None,
) -> SolveResult:
    """Solve classical single-depot CVRP within strict monotonic wall-clock limit."""
    start_time = time.monotonic()
    effective_limit = min(float(time_limit), 30.0)
    hard_deadline = start_time + max(0.2, effective_limit - 0.15)

    capacity = capacity_override if capacity_override is not None else instance.capacity
    demands_map = demands_override if demands_override is not None else instance.demands

    customer_ids = instance.customer_ids
    n_cust = len(customer_ids)
    depot_id = instance.depot_id

    if capacity <= 0:
        elapsed = time.monotonic() - start_time
        return SolveResult(
            routes=(),
            total_distance=None,
            elapsed_time=elapsed,
            best_found_time=None,
            feasible_found=False,
            seed=seed,
            time_limit=effective_limit,
            capacity_used=capacity,
            max_vehicles=max_vehicles,
            iterations_completed=0,
            status_message=f"Invalid capacity ({capacity}); must be positive.",
        )

    max_cust_demand = max(demands_map[cid] for cid in customer_ids)
    if max_cust_demand > capacity:
        elapsed = time.monotonic() - start_time
        return SolveResult(
            routes=(),
            total_distance=None,
            elapsed_time=elapsed,
            best_found_time=None,
            feasible_found=False,
            seed=seed,
            time_limit=effective_limit,
            capacity_used=capacity,
            max_vehicles=max_vehicles,
            iterations_completed=0,
            status_message=(
                f"No feasible solution possible under capacity {capacity}: "
                f"maximum customer demand is {max_cust_demand}."
            ),
        )

    if max_vehicles is not None and max_vehicles <= 0:
        elapsed = time.monotonic() - start_time
        return SolveResult(
            routes=(),
            total_distance=None,
            elapsed_time=elapsed,
            best_found_time=None,
            feasible_found=False,
            seed=seed,
            time_limit=effective_limit,
            capacity_used=capacity,
            max_vehicles=max_vehicles,
            iterations_completed=0,
            status_message=f"Invalid fleet limit ({max_vehicles}); must be positive.",
        )

    # Map index 0 -> depot_id, 1..n_cust -> customer_ids
    idx_to_id = [depot_id] + list(customer_ids)
    coords_arr = np.array([instance.coords[nid] for nid in idx_to_id], dtype=np.float64)
    demands = [0] + [demands_map[cid] for cid in customer_ids]

    # Distance matrix construction (included inside the 30s monotonic timer)
    dist_np = _build_distance_matrix(coords_arr)
    dist: list[list[int]] = dist_np.tolist()

    # Candidate nearest neighbors (exclude depot 0 and self)
    k_nn = min(32, max(1, n_cust - 1))
    cust_sub = dist_np[1:, 1:]
    nn_indices = np.argsort(cust_sub, axis=1)[:, 1 : k_nn + 1] + 1
    neighbors: list[list[int]] = [[]] + nn_indices.tolist()

    rng = random.Random(seed)
    best_routes: list[list[int]] | None = None
    best_dist: int | None = None
    best_found_time: float | None = None
    history: list[tuple[float, int]] = []

    current_routes: list[list[int]] | None = None
    current_loads: list[int] | None = None
    current_dist: int = 10**18

    # Phase 1: Multi-lambda Clarke-Wright Savings + VND
    for lam in (1.0, 0.8, 1.2, 1.4, 0.6, 1.6):
        if time.monotonic() >= hard_deadline:
            break
        cw_routes = _clarke_wright_savings(
            n_cust, demands, capacity, dist, lam=lam, deadline=hard_deadline
        )
        if cw_routes is None:
            break
        cw_loads = [sum(demands[u] for u in r) for r in cw_routes]
        cw_routes, cw_loads = _vnd_polish(
            cw_routes, cw_loads, demands, capacity, dist, neighbors, n_cust, hard_deadline
        )
        if max_vehicles is not None and len(cw_routes) > max_vehicles:
            cw_routes, cw_loads = _try_reduce_routes(
                cw_routes, cw_loads, demands, capacity, dist, max_vehicles, hard_deadline
            )
            cw_routes, cw_loads = _vnd_polish(
                cw_routes, cw_loads, demands, capacity, dist, neighbors, n_cust, hard_deadline
            )

        is_fleet_ok = max_vehicles is None or len(cw_routes) <= max_vehicles
        d_val = _total_distance(cw_routes, dist)

        if is_fleet_ok and (best_dist is None or d_val < best_dist):
            best_dist = d_val
            best_routes = [r[:] for r in cw_routes]
            best_found_time = time.monotonic() - start_time
            history.append((best_found_time, best_dist))
            if progress_callback is not None:
                progress_callback(best_found_time, best_dist, len(best_routes))

        if is_fleet_ok and (current_routes is None or d_val < current_dist):
            current_routes = [r[:] for r in cw_routes]
            current_loads = cw_loads[:]
            current_dist = d_val
        elif current_routes is None:
            current_routes = [r[:] for r in cw_routes]
            current_loads = cw_loads[:]
            current_dist = d_val

    # Phase 2: AMNRO (Adaptive ALNS + SISR-inspired string removal + VNS + SA acceptance)
    iterations = 0
    destroy_weights = [1.0, 1.0, 1.0]  # radial, sisr_string, worst_edge
    destroy_scores = [0.0, 0.0, 0.0]
    destroy_counts = [0, 0, 0]
    repair_weights = [1.0, 1.0]  # regret2, greedy
    repair_scores = [0.0, 0.0]
    repair_counts = [0, 0]

    if current_routes is not None and current_loads is not None:
        t_start = max(1.0, (best_dist or current_dist) * 0.004)
        t_end = 0.5
        total_budget = max(0.1, hard_deadline - start_time)

        while time.monotonic() < hard_deadline:
            iterations += 1
            d_op = _select_operator(destroy_weights, rng)
            r_op = _select_operator(repair_weights, rng)
            destroy_counts[d_op] += 1
            repair_counts[r_op] += 1

            cand_routes, cand_loads = _ruin_and_recreate(
                current_routes,
                current_loads,
                demands,
                capacity,
                dist,
                neighbors,
                n_cust,
                max_vehicles,
                d_op,
                r_op,
                rng,
                hard_deadline,
            )
            if time.monotonic() >= hard_deadline:
                break

            cand_routes, cand_loads = _vnd_polish(
                cand_routes,
                cand_loads,
                demands,
                capacity,
                dist,
                neighbors,
                n_cust,
                hard_deadline,
            )
            if max_vehicles is not None and len(cand_routes) > max_vehicles:
                cand_routes, cand_loads = _try_reduce_routes(
                    cand_routes,
                    cand_loads,
                    demands,
                    capacity,
                    dist,
                    max_vehicles,
                    hard_deadline,
                )

            cand_dist = _total_distance(cand_routes, dist)
            is_fleet_ok = max_vehicles is None or len(cand_routes) <= max_vehicles

            reward = 0.0
            if is_fleet_ok and (best_dist is None or cand_dist < best_dist):
                best_dist = cand_dist
                best_routes = [r[:] for r in cand_routes]
                best_found_time = time.monotonic() - start_time
                history.append((best_found_time, best_dist))
                reward = 5.0
                if progress_callback is not None:
                    progress_callback(best_found_time, best_dist, len(best_routes))
            elif is_fleet_ok and cand_dist < current_dist:
                reward = 2.0

            # Simulated annealing acceptance
            elapsed_frac = min(1.0, (time.monotonic() - start_time) / total_budget)
            temp = t_start * ((t_end / t_start) ** elapsed_frac)
            if is_fleet_ok and (
                cand_dist <= current_dist
                or rng.random() < math.exp(-(cand_dist - current_dist) / max(temp, 1e-9))
            ):
                current_routes = cand_routes
                current_loads = cand_loads
                current_dist = cand_dist
                if reward == 0.0:
                    reward = 1.0
            elif iterations % 25 == 0 and best_routes is not None:
                # Periodic intensification restart from best known solution
                current_routes = [r[:] for r in best_routes]
                current_loads = [sum(demands[u] for u in r) for r in best_routes]
                current_dist = best_dist if best_dist is not None else current_dist

            destroy_scores[d_op] += reward
            repair_scores[r_op] += reward

            # Update adaptive operator weights every 15 iterations
            if iterations % 15 == 0:
                rho = 0.25
                for i in range(len(destroy_weights)):
                    if destroy_counts[i] > 0:
                        avg_s = destroy_scores[i] / destroy_counts[i]
                        destroy_weights[i] = max(0.1, (1.0 - rho) * destroy_weights[i] + rho * avg_s)
                    destroy_scores[i] = 0.0
                    destroy_counts[i] = 0
                for i in range(len(repair_weights)):
                    if repair_counts[i] > 0:
                        avg_s = repair_scores[i] / repair_counts[i]
                        repair_weights[i] = max(0.1, (1.0 - rho) * repair_weights[i] + rho * avg_s)
                    repair_scores[i] = 0.0
                    repair_counts[i] = 0

    elapsed = time.monotonic() - start_time

    if best_routes is None or best_dist is None:
        return SolveResult(
            routes=(),
            total_distance=None,
            elapsed_time=elapsed,
            best_found_time=None,
            feasible_found=False,
            seed=seed,
            time_limit=effective_limit,
            capacity_used=capacity,
            max_vehicles=max_vehicles,
            iterations_completed=iterations,
            status_message=(
                "No feasible solution satisfying all constraints was found within "
                f"{elapsed:.2f}s (this does not prove infeasibility)."
            ),
            history=tuple(history),
        )

    final_routes = tuple(
        tuple([depot_id] + [idx_to_id[u] for u in r] + [depot_id])
        for r in best_routes
        if r
    )

    return SolveResult(
        routes=final_routes,
        total_distance=best_dist,
        elapsed_time=elapsed,
        best_found_time=best_found_time,
        feasible_found=True,
        seed=seed,
        time_limit=effective_limit,
        capacity_used=capacity,
        max_vehicles=max_vehicles,
        iterations_completed=iterations,
        status_message="Feasible solution found within time limit.",
        history=tuple(history),
    )
