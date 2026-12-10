"""Vehicle Routing Decision-Support System — Streamlit Application."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

from insights import generate_management_insights
from models import CVRPInstance, SolveResult, ValidationResult
from parser import VRPParseError, parse_vrp_file, parse_vrp_text
from solver import solve_cvrp
from validator import validate_solution
from visualization import (
    build_convergence_chart,
    build_demand_histogram,
    build_distance_chart,
    build_instance_preview_map,
    build_route_map,
    build_scenario_comparison_chart,
    build_utilization_chart,
)

st.set_page_config(
    page_title="Vehicle Routing Decision-Support System",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2.5rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0284c7 100%);
        color: #f8fafc;
        padding: 1.6rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.95rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0;
        font-size: 1rem;
        color: #cbd5e1;
    }
    .badge-row {
        margin-top: 0.85rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .pill-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #f8fafc;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .info-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .info-card h4 {
        margin-top: 0;
        color: #0f172a;
        font-weight: 700;
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _clear_instance_state() -> None:
    """Clear session-specific instance, benchmark, and scenario state."""
    for key in (
        "instance",
        "source_label",
        "benchmark_solve",
        "benchmark_val",
        "scenario_solve",
        "scenario_val",
        "scenario_meta",
    ):
        st.session_state.pop(key, None)


def _render_overview() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Vehicle Routing Decision-Support System</h1>
            <p>Interactive Operations Research Platform for the Capacitated Vehicle Routing Problem (CVRP)</p>
            <div class="badge-row">
                <span class="pill-badge">AMNRO Metaheuristic (ALNS + VNS + SISR)</span>
                <span class="pill-badge">Strict 30s Monotonic Limit</span>
                <span class="pill-badge">TSPLIB EUC_2D Integer Distance</span>
                <span class="pill-badge">Independent Solution Validator</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. Upload & Inspect</h4>
                <p>Load any compatible <code>EUC_2D</code> CVRP <code>.vrp</code> file in memory. Explore spatial layout, depot location, and customer demand distribution.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>2. Optimize (≤ 30s)</h4>
                <p>Run the self-developed AMNRO solver from scratch under a strict 30-second wall-clock deadline with adaptive operator selection.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="info-card">
                <h4>3. Validate & Visualize</h4>
                <p>Every route is independently verified for coverage, capacity, and integer distances, then rendered on an interactive Plotly map.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="info-card">
                <h4>4. Insights & Scenarios</h4>
                <p>Review data-driven Management Insights, export schedules, and compare what-if capacity, demand, or fleet scenarios.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Optimization Objective")
        st.markdown(
            """
            Minimize **total integer travel distance** across all active vehicle routes using the
            standard TSPLIB `EUC_2D` convention:

            $$d(i, j) = \\lfloor \\sqrt{(x_i - x_j)^2 + (y_i - y_j)^2} + 0.5 \\rfloor$$

            Every edge distance—including both depot departure and return legs—is rounded to the
            nearest integer and summed across all routes.
            """
        )

    with col2:
        st.subheader("Key Operational Constraints")
        st.markdown(
            """
            - **Single Central Depot:** Every nonempty route begins and ends at the designated depot.
            - **Complete Customer Coverage:** Every customer is visited exactly once (no omissions or split deliveries).
            - **Vehicle Capacity:** Total customer demand on each route never exceeds vehicle capacity.
            - **Session Privacy:** Uploaded `.vrp` files are processed strictly in memory and isolated per user session.
            """
        )


def _render_upload() -> None:
    st.header("1. Upload & Explore CVRP Instance")
    st.write(
        "Upload any standard `CVRP` (`EUC_2D`) `.vrp` file. Uploaded data is processed strictly "
        "in memory for your current session and is never written to disk."
    )

    uploaded = st.file_uploader(
        "Choose a .vrp file",
        type=["vrp"],
        key="vrp_uploader",
        help="Standard TSPLIB/CVRPLIB format with NODE_COORD_SECTION, DEMAND_SECTION, and DEPOT_SECTION.",
    )

    if uploaded is not None:
        upload_sig = f"upload:{uploaded.name}:{uploaded.size}"
        if st.session_state.get("source_label") != upload_sig:
            _clear_instance_state()
            try:
                raw_text = uploaded.getvalue().decode("utf-8", errors="replace")
                inst = parse_vrp_text(raw_text, source_name=uploaded.name)
                st.session_state["instance"] = inst
                st.session_state["source_label"] = upload_sig
                st.success(f"Successfully parsed '{uploaded.name}' ({inst.num_customers} customers).")
            except VRPParseError as exc:
                st.error(f"Invalid .vrp file '{uploaded.name}': {exc}")
    elif st.session_state.get("source_label", "").startswith("upload:"):
        _clear_instance_state()

    local_candidates = [
        p for p in ("Instance_1.vrp", "Instance_2.vrp", "Instance_3.vrp") if Path(p).is_file()
    ]
    if local_candidates:
        with st.expander("Local Testing Helper (available only when local .vrp files exist)"):
            st.caption(
                "These files are present only in the local workspace and are not required "
                "or included in deployment."
            )
            sel_local = st.selectbox("Select local test instance", local_candidates)
            if st.button("Load Selected Local Instance"):
                _clear_instance_state()
                try:
                    inst = parse_vrp_file(sel_local)
                    st.session_state["instance"] = inst
                    st.session_state["source_label"] = f"local:{sel_local}"
                    st.success(f"Loaded local test file '{sel_local}'.")
                except VRPParseError as exc:
                    st.error(f"Failed to parse '{sel_local}': {exc}")

    inst: CVRPInstance | None = st.session_state.get("instance")
    if inst is None:
        st.info("No instance is currently loaded. Upload a compatible `.vrp` file above to begin.")
        return

    st.subheader("Dataset Summary")
    demands = [inst.demands[cid] for cid in inst.customer_ids]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Instance Name", inst.name)
    c2.metric("Total Nodes", inst.dimension)
    c3.metric("Customers", inst.num_customers)
    c4.metric("Depot ID", inst.depot_id)
    c5.metric("Vehicle Capacity", inst.capacity)

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("Total Demand", f"{inst.total_demand:,}")
    c7.metric("Min / Max Demand", f"{min(demands)} / {max(demands)}")
    c8.metric("Avg Demand", f"{sum(demands) / len(demands):.1f}")
    c9.metric("Min Vehicles (Demand/Cap)", math.ceil(inst.total_demand / inst.capacity))

    if max(demands) > inst.capacity:
        st.warning(
            f"Customer demand ({max(demands)}) exceeds vehicle capacity ({inst.capacity}); "
            "no feasible single-visit route can serve that customer under current capacity."
        )

    ch1, ch2 = st.columns([1.3, 1.0])
    ch1.plotly_chart(build_instance_preview_map(inst), use_container_width=True)
    ch2.plotly_chart(build_demand_histogram(inst), use_container_width=True)

    with st.expander("Preview Node Coordinates & Demands (first 15 nodes)"):
        preview_rows = [
            {
                "Node ID": nid,
                "Role": "Depot" if nid == inst.depot_id else "Customer",
                "X": inst.coords[nid][0],
                "Y": inst.coords[nid][1],
                "Demand": inst.demands[nid],
            }
            for nid in inst.node_ids[:15]
        ]
        st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)


def _render_optimization() -> None:
    st.header("2. Optimization & Key Performance Dashboard")
    inst: CVRPInstance | None = st.session_state.get("instance")
    if inst is None:
        st.warning("Please upload a valid `.vrp` instance in **Upload Instance** first.")
        return

    st.subheader("Solver Controls")
    mode = st.radio(
        "Execution Mode",
        ["Default Benchmark Mode (Mandatory Settings)", "Custom Seed / Time Limit"],
        horizontal=True,
    )

    if mode.startswith("Default"):
        seed = 42
        time_limit = 30.0
        st.info(
            f"Default Benchmark Settings: Original Capacity = **{inst.capacity}**, "
            "Unrestricted Fleet, EUC_2D Integer Distance, Time Limit = **30.0s**, Random Seed = **42**."
        )
    else:
        col_s, col_t = st.columns(2)
        seed = int(col_s.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1))
        time_limit = float(
            col_t.slider(
                "Optimization Time Limit (seconds)",
                min_value=1.0,
                max_value=30.0,
                value=30.0,
                step=1.0,
            )
        )
        st.caption("Note: Custom settings are distinct from the mandatory default benchmark mode.")

    if st.button("Run Optimization from Scratch", type="primary"):
        progress_bar = st.progress(0, text="Starting AMNRO optimization...")
        status_box = st.empty()

        def _on_progress(t_sec: float, dist_val: int, n_veh: int) -> None:
            pct = min(99, int((t_sec / time_limit) * 100))
            progress_bar.progress(
                pct,
                text=f"Best distance so far: {dist_val:,} ({n_veh} vehicles) at {t_sec:.2f}s",
            )
            status_box.caption(f"Latest improvement: distance **{dist_val:,}** at **{t_sec:.2f}s**")

        solve_res = solve_cvrp(
            inst,
            time_limit=time_limit,
            seed=seed,
            progress_callback=_on_progress,
        )
        val_res = validate_solution(
            inst,
            solve_res.routes,
            reported_distance=solve_res.total_distance,
        )
        progress_bar.progress(100, text=f"Completed in {solve_res.elapsed_time:.3f}s")
        st.session_state["benchmark_solve"] = solve_res
        st.session_state["benchmark_val"] = val_res

    solve_res: SolveResult | None = st.session_state.get("benchmark_solve")
    val_res: ValidationResult | None = st.session_state.get("benchmark_val")
    if solve_res is None or val_res is None:
        st.info("Click **Run Optimization from Scratch** to compute a routing plan.")
        return

    st.subheader("Key Performance Dashboard")
    if val_res.is_feasible:
        st.success("Independent Validation Status: **FEASIBLE** — All constraints verified.")
    else:
        st.error("Independent Validation Status: **NOT FEASIBLE / INVALID**")
        for err in val_res.errors:
            st.error(f"Validation Error: {err}")

    avg_util = (
        sum(rd.utilization_pct for rd in val_res.route_details) / val_res.num_vehicles
        if val_res.num_vehicles > 0
        else 0.0
    )
    max_util = max((rd.utilization_pct for rd in val_res.route_details), default=0.0)
    best_t_str = f"{solve_res.best_found_time:.3f} s" if solve_res.best_found_time is not None else "N/A"

    r1c1, r1c2, r1c3, r1c4, r1c5 = st.columns(5)
    r1c1.metric("Total Travel Distance", f"{val_res.total_distance:,}")
    r1c2.metric("Vehicles Used", val_res.num_vehicles)
    r1c3.metric("Customers Served", f"{val_res.customers_served} / {inst.num_customers}")
    r1c4.metric("Total Demand Served", f"{val_res.total_demand_served:,}")
    r1c5.metric("Vehicle Capacity", solve_res.capacity_used)

    r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns(5)
    r2c1.metric("Avg Vehicle Utilization", f"{avg_util:.1f}%")
    r2c2.metric("Max Vehicle Utilization", f"{max_util:.1f}%")
    r2c3.metric("Optimization Time", f"{solve_res.elapsed_time:.3f} s")
    r2c4.metric("Best Solution Found At", best_t_str)
    r2c5.metric("Validation Status", "FEASIBLE" if val_res.is_feasible else "INVALID")

    if solve_res.history:
        st.plotly_chart(build_convergence_chart(solve_res.history), use_container_width=True)


def _render_route_map() -> None:
    st.header("3. Interactive Route Visualization")
    inst: CVRPInstance | None = st.session_state.get("instance")
    val_res: ValidationResult | None = st.session_state.get("benchmark_val")
    if inst is None or val_res is None:
        st.warning("Run an optimization first to visualize the routes.")
        return

    col1, col2, col3 = st.columns([2, 1, 1])
    vehicle_options = ["All Vehicles"] + [
        f"Vehicle V{rd.vehicle_number} ({rd.num_customers} stops, dist {rd.distance})"
        for rd in val_res.route_details
    ]
    selected_label = col1.selectbox("Filter / Highlight Route", vehicle_options)
    show_ids = col2.checkbox("Show Customer IDs / Stop #", value=False)
    dim_others = col3.checkbox("Show Other Routes Dimmed", value=True)

    selected_vehicle: int | None = None
    if selected_label != "All Vehicles":
        selected_vehicle = int(selected_label.split()[1][1:])

    fig = build_route_map(
        inst,
        val_res,
        selected_vehicle=selected_vehicle,
        show_customer_ids=show_ids,
        dim_other_routes=dim_others,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_vehicle_analysis() -> None:
    st.header("4. Vehicle-Wise Route Analysis")
    inst: CVRPInstance | None = st.session_state.get("instance")
    solve_res: SolveResult | None = st.session_state.get("benchmark_solve")
    val_res: ValidationResult | None = st.session_state.get("benchmark_val")
    if inst is None or val_res is None or solve_res is None:
        st.warning("Run an optimization first to inspect vehicle-level breakdowns.")
        return

    c1, c2 = st.columns(2)
    c1.plotly_chart(build_utilization_chart(val_res), use_container_width=True)
    c2.plotly_chart(build_distance_chart(val_res), use_container_width=True)

    rows = [
        {
            "Vehicle": f"V{rd.vehicle_number}",
            "Customers Served": rd.num_customers,
            "Total Demand": rd.load,
            "Capacity": rd.capacity,
            "Utilization (%)": round(rd.utilization_pct, 1),
            "Route Distance": rd.distance,
            "Customer Visit Sequence": " -> ".join(map(str, rd.customers)),
            "Complete Route (with Depot)": " -> ".join(map(str, rd.route)),
        }
        for rd in val_res.route_details
    ]
    df_summary = pd.DataFrame(rows)

    st.subheader("All Vehicles Summary")
    dl1, dl2, _ = st.columns([1, 1, 3])
    dl1.download_button(
        "Download Route Schedule (CSV)",
        data=df_summary.to_csv(index=False).encode("utf-8"),
        file_name=f"{inst.name}_routes.csv",
        mime="text/csv",
    )
    export_payload = {
        "instance": inst.name,
        "total_distance": val_res.total_distance,
        "num_vehicles": val_res.num_vehicles,
        "feasible": val_res.is_feasible,
        "elapsed_time_s": solve_res.elapsed_time,
        "routes": [list(rd.route) for rd in val_res.route_details],
    }
    dl2.download_button(
        "Download Solution (JSON)",
        data=json.dumps(export_payload, indent=2).encode("utf-8"),
        file_name=f"{inst.name}_solution.json",
        mime="application/json",
    )

    st.dataframe(df_summary, use_container_width=True, hide_index=True)

    st.subheader("Inspect Individual Vehicle Route")
    v_nums = [rd.vehicle_number for rd in val_res.route_details]
    if v_nums:
        sel_v = st.selectbox("Select Vehicle", v_nums, format_func=lambda v: f"Vehicle V{v}")
        rd = val_res.route_details[sel_v - 1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Stops", rd.num_customers)
        m2.metric("Load / Capacity", f"{rd.load} / {rd.capacity}")
        m3.metric("Utilization", f"{rd.utilization_pct:.1f}%")
        m4.metric("Route Distance", rd.distance)

        stop_rows = []
        cum_load = 0
        for seq_idx, nid in enumerate(rd.route):
            dem = inst.demands[nid]
            cum_load += dem
            role = "Depot (Start)" if seq_idx == 0 else ("Depot (Return)" if seq_idx == len(rd.route) - 1 else "Customer")
            stop_rows.append(
                {
                    "Sequence": seq_idx,
                    "Node ID": nid,
                    "Role": role,
                    "X": inst.coords[nid][0],
                    "Y": inst.coords[nid][1],
                    "Demand": dem,
                    "Cumulative Load": cum_load,
                }
            )
        st.dataframe(pd.DataFrame(stop_rows), use_container_width=True, hide_index=True)


def _render_management_insights() -> None:
    st.header("5. Management Insights")
    inst: CVRPInstance | None = st.session_state.get("instance")
    val_res: ValidationResult | None = st.session_state.get("benchmark_val")
    if inst is None or val_res is None:
        st.warning("Run an optimization first to generate management insights.")
        return

    insights = generate_management_insights(inst, val_res)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="info-card"><h4>Observed Facts (Computed from Results)</h4>', unsafe_allow_html=True)
        for fact in insights["observed_facts"]:
            st.markdown(f"- {fact}")
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="info-card"><h4>Operational Recommendations & Hypotheses</h4>', unsafe_allow_html=True)
        for rec in insights["recommendations"]:
            st.markdown(f"- {rec}")
        st.markdown("</div>", unsafe_allow_html=True)


def _render_scenarios() -> None:
    st.header("6. Scenario Comparison (What-If Analysis)")
    st.caption(
        "Explore operational changes separately from the default benchmark. "
        "Scenario results never overwrite or mix with the default benchmark."
    )

    inst: CVRPInstance | None = st.session_state.get("instance")
    bench_solve: SolveResult | None = st.session_state.get("benchmark_solve")
    bench_val: ValidationResult | None = st.session_state.get("benchmark_val")

    if inst is None or bench_solve is None or bench_val is None:
        st.warning("Run the baseline optimization in **Optimization** first to enable comparison.")
        return

    preset = st.selectbox(
        "Scenario Preset",
        [
            "Custom Scenario",
            "Tighter Vehicle Capacity (-15%)",
            "Larger Vehicle Capacity (+25%)",
            "Peak Demand Surge (+20%)",
            "Restricted Fleet (-2 Vehicles)",
        ],
    )
    default_cap = 85 if "Tighter" in preset else (125 if "Larger" in preset else 100)
    default_dem = 120 if "Surge" in preset else 100
    default_fleet_on = "Restricted Fleet" in preset
    default_fleet_val = max(1, bench_val.num_vehicles - 2) if default_fleet_on else max(1, bench_val.num_vehicles)

    with st.form("scenario_form"):
        c1, c2, c3, c4 = st.columns(4)
        cap_pct = c1.number_input("Vehicle Capacity (% of original)", min_value=10, max_value=300, value=default_cap, step=5)
        dem_pct = c2.number_input("Customer Demand (% of original)", min_value=10, max_value=300, value=default_dem, step=5)
        use_fleet_cap = c3.checkbox("Restrict Fleet Size", value=default_fleet_on)
        max_veh_input = c3.number_input(
            "Max Vehicles Allowed",
            min_value=1,
            max_value=max(1, inst.num_customers),
            value=default_fleet_val,
            step=1,
        )
        scen_time = c4.slider("Time Limit (s)", min_value=2.0, max_value=30.0, value=15.0, step=1.0)
        scen_seed = int(c4.number_input("Scenario Seed", min_value=0, max_value=999999, value=42, step=1))

        submitted = st.form_submit_button("Run Scenario Optimization", type="primary")

    if submitted:
        scen_capacity = max(1, int(round(inst.capacity * (cap_pct / 100.0))))
        scen_demands = {
            nid: (0 if nid == inst.depot_id else max(1, int(round(inst.demands[nid] * (dem_pct / 100.0)))))
            for nid in inst.node_ids
        }
        max_vehicles = int(max_veh_input) if use_fleet_cap else None

        with st.spinner("Running scenario optimization..."):
            s_solve = solve_cvrp(
                inst,
                time_limit=float(scen_time),
                seed=scen_seed,
                capacity_override=scen_capacity,
                max_vehicles=max_vehicles,
                demands_override=scen_demands,
            )
            s_val = validate_solution(
                inst,
                s_solve.routes,
                reported_distance=s_solve.total_distance,
                capacity_override=scen_capacity,
                max_vehicles=max_vehicles,
                demands_override=scen_demands,
            )

        st.session_state["scenario_solve"] = s_solve
        st.session_state["scenario_val"] = s_val
        st.session_state["scenario_meta"] = {
            "capacity": scen_capacity,
            "demand_pct": dem_pct,
            "max_vehicles": max_vehicles,
        }

    s_solve: SolveResult | None = st.session_state.get("scenario_solve")
    s_val: ValidationResult | None = st.session_state.get("scenario_val")
    s_meta: dict | None = st.session_state.get("scenario_meta")
    if s_solve is None or s_val is None or s_meta is None:
        return

    st.subheader("Scenario vs. Baseline Comparison")
    if s_val.is_feasible:
        st.success("Scenario Status: **FEASIBLE** under all specified scenario constraints.")
    else:
        st.error("Scenario Status: **NO FEASIBLE SOLUTION FOUND / CONSTRAINT VIOLATED**")
        if s_solve.status_message:
            st.info(s_solve.status_message)
        for err in s_val.errors:
            st.error(f"Validation Detail: {err}")

    bench_avg_util = (
        sum(rd.utilization_pct for rd in bench_val.route_details) / bench_val.num_vehicles
        if bench_val.num_vehicles > 0
        else 0.0
    )
    scen_avg_util = (
        sum(rd.utilization_pct for rd in s_val.route_details) / s_val.num_vehicles
        if s_val.num_vehicles > 0
        else 0.0
    )

    if s_val.is_feasible and bench_val.is_feasible:
        dist_diff = s_val.total_distance - bench_val.total_distance
        dist_pct = (dist_diff / bench_val.total_distance * 100.0) if bench_val.total_distance else 0.0
        veh_diff = s_val.num_vehicles - bench_val.num_vehicles
        util_diff = scen_avg_util - bench_avg_util

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Scenario Distance", f"{s_val.total_distance:,}", delta=f"{dist_diff:+,} ({dist_pct:+.1f}%)", delta_color="inverse")
        m2.metric("Scenario Vehicles", s_val.num_vehicles, delta=f"{veh_diff:+d}", delta_color="inverse")
        m3.metric("Avg Utilization", f"{scen_avg_util:.1f}%", delta=f"{util_diff:+.1f}%")
        m4.metric("Optimization Time", f"{s_solve.elapsed_time:.3f} s")

        st.plotly_chart(
            build_scenario_comparison_chart(
                bench_val.total_distance,
                s_val.total_distance,
                bench_val.num_vehicles,
                s_val.num_vehicles,
                bench_avg_util,
                scen_avg_util,
            ),
            use_container_width=True,
        )

    comp_df = pd.DataFrame(
        [
            {
                "Plan": "Default Benchmark",
                "Capacity": inst.capacity,
                "Fleet Limit": "Unrestricted",
                "Demand Scale": "100%",
                "Feasible": bench_val.is_feasible,
                "Total Distance": bench_val.total_distance if bench_val.is_feasible else None,
                "Vehicles Used": bench_val.num_vehicles,
                "Avg Utilization (%)": round(bench_avg_util, 1),
                "Elapsed Time (s)": round(bench_solve.elapsed_time, 3),
            },
            {
                "Plan": "Scenario",
                "Capacity": s_meta["capacity"],
                "Fleet Limit": s_meta["max_vehicles"] if s_meta["max_vehicles"] is not None else "Unrestricted",
                "Demand Scale": f"{s_meta['demand_pct']}%",
                "Feasible": s_val.is_feasible,
                "Total Distance": s_val.total_distance if s_val.is_feasible else None,
                "Vehicles Used": s_val.num_vehicles,
                "Avg Utilization (%)": round(scen_avg_util, 1),
                "Elapsed Time (s)": round(s_solve.elapsed_time, 3),
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)


def main() -> None:
    st.sidebar.markdown("### 🚚 CVRP Decision Support")
    sections = [
        "Overview",
        "Upload Instance",
        "Optimization",
        "Route Visualization",
        "Vehicle Analysis",
        "Management Insights",
        "Scenario Comparison",
    ]
    choice = st.sidebar.radio("Navigation", sections)

    inst: CVRPInstance | None = st.session_state.get("instance")
    if inst is not None:
        st.sidebar.markdown("---")
        st.sidebar.markdown(f"**Instance:** `{inst.name}`")
        st.sidebar.markdown(f"**Customers:** {inst.num_customers} | **Cap:** {inst.capacity}")
        val_res: ValidationResult | None = st.session_state.get("benchmark_val")
        if val_res is not None:
            st.sidebar.markdown(
                f"**Distance:** `{val_res.total_distance:,}` ({val_res.num_vehicles} vehicles)"
            )
            st.sidebar.markdown(
                f"**Status:** {'✅ FEASIBLE' if val_res.is_feasible else '❌ INVALID'}"
            )

    if choice == "Overview":
        _render_overview()
    elif choice == "Upload Instance":
        _render_upload()
    elif choice == "Optimization":
        _render_optimization()
    elif choice == "Route Visualization":
        _render_route_map()
    elif choice == "Vehicle Analysis":
        _render_vehicle_analysis()
    elif choice == "Management Insights":
        _render_management_insights()
    elif choice == "Scenario Comparison":
        _render_scenarios()


if __name__ == "__main__":
    main()
