"""Interactive Plotly visualizations for CVRP routes and performance analytics."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

from models import CVRPInstance, ValidationResult


_PALETTE = (
    px.colors.qualitative.Dark24
    + px.colors.qualitative.Set1
    + px.colors.qualitative.Bold
)


def build_route_map(
    instance: CVRPInstance,
    validation: ValidationResult,
    selected_vehicle: int | None = None,
    show_customer_ids: bool = False,
) -> go.Figure:
    """Create an interactive Plotly coordinate map of depot, customers, and routes."""
    fig = go.Figure()
    depot_id = instance.depot_id
    dx, dy = instance.coords[depot_id]

    for rd in validation.route_details:
        v_num = rd.vehicle_number
        if selected_vehicle is not None and v_num != selected_vehicle:
            continue

        color = _PALETTE[(v_num - 1) % len(_PALETTE)]
        xs = [instance.coords[nid][0] for nid in rd.route]
        ys = [instance.coords[nid][1] for nid in rd.route]

        hover_texts = []
        for seq_idx, nid in enumerate(rd.route):
            if nid == depot_id:
                role = "Depot (Start)" if seq_idx == 0 else "Depot (Return)"
                hover_texts.append(
                    f"<b>{role}</b> (ID: {nid})<br>"
                    f"Vehicle: V{v_num}<br>"
                    f"Route Load: {rd.load} / {rd.capacity} ({rd.utilization_pct:.1f}%)<br>"
                    f"Route Distance: {rd.distance}"
                )
            else:
                dem = instance.demands[nid]
                hover_texts.append(
                    f"<b>Customer {nid}</b><br>"
                    f"Vehicle: V{v_num} (Stop #{seq_idx} of {rd.num_customers})<br>"
                    f"Demand: {dem}<br>"
                    f"Route Load: {rd.load} / {rd.capacity} ({rd.utilization_pct:.1f}%)"
                )

        # Route polyline + customer markers
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=f"V{v_num} ({rd.num_customers} stops, {rd.utilization_pct:.0f}%)",
                line=dict(color=color, width=2.2 if selected_vehicle else 1.5),
                marker=dict(
                    color=color,
                    size=8 if selected_vehicle else 6,
                    line=dict(width=0.6, color="#ffffff"),
                ),
                text=hover_texts,
                hoverinfo="text",
            )
        )

        if show_customer_ids:
            cust_xs = [instance.coords[cid][0] for cid in rd.customers]
            cust_ys = [instance.coords[cid][1] for cid in rd.customers]
            fig.add_trace(
                go.Scatter(
                    x=cust_xs,
                    y=cust_ys,
                    mode="text",
                    text=[str(cid) for cid in rd.customers],
                    textposition="top center",
                    textfont=dict(size=9, color="#1f2937"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    # Central Depot on top
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Depot (ID: {depot_id})",
            marker=dict(
                symbol="star",
                size=18,
                color="#dc2626",
                line=dict(width=1.5, color="#111827"),
            ),
            text=[f"<b>Central Depot (ID: {depot_id})</b><br>Coords: ({dx}, {dy})"],
            hoverinfo="text",
        )
    )

    title_suffix = f" — Vehicle V{selected_vehicle}" if selected_vehicle else " — All Vehicles"
    fig.update_layout(
        title=f"Interactive Route Map ({instance.name}){title_suffix}",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        height=620,
        template="plotly_white",
        hovermode="closest",
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.02,
            font=dict(size=11),
        ),
        margin=dict(l=40, r=180, t=50, b=40),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def build_utilization_chart(validation: ValidationResult) -> go.Figure:
    """Create a bar chart of vehicle capacity utilization percentages."""
    vehicles = [f"V{rd.vehicle_number}" for rd in validation.route_details]
    utils = [rd.utilization_pct for rd in validation.route_details]
    loads = [rd.load for rd in validation.route_details]
    caps = [rd.capacity for rd in validation.route_details]

    colors = [
        "#dc2626" if u > 100 else ("#059669" if u >= 85 else ("#2563eb" if u >= 50 else "#d97706"))
        for u in utils
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vehicles,
                y=utils,
                marker_color=colors,
                customdata=list(zip(loads, caps)),
                hovertemplate="<b>%{x}</b><br>Utilization: %{y:.1f}%<br>Load: %{customdata[0]} / %{customdata[1]}<extra></extra>",
            )
        ]
    )
    fig.add_hline(y=100, line_dash="dash", line_color="#dc2626", annotation_text="100% Capacity")
    fig.update_layout(
        title="Vehicle Capacity Utilization (%)",
        xaxis_title="Vehicle",
        yaxis_title="Utilization (%)",
        yaxis_range=[0, max(110, max(utils, default=100) + 5)],
        template="plotly_white",
        height=360,
        margin=dict(l=40, r=20, t=45, b=40),
    )
    return fig


def build_distance_chart(validation: ValidationResult) -> go.Figure:
    """Create a bar chart of route travel distances by vehicle."""
    vehicles = [f"V{rd.vehicle_number}" for rd in validation.route_details]
    dists = [rd.distance for rd in validation.route_details]
    stops = [rd.num_customers for rd in validation.route_details]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vehicles,
                y=dists,
                marker_color="#1d4ed8",
                customdata=stops,
                hovertemplate="<b>%{x}</b><br>Distance: %{y}<br>Customers: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Travel Distance per Vehicle",
        xaxis_title="Vehicle",
        yaxis_title="Distance (EUC_2D integer)",
        template="plotly_white",
        height=360,
        margin=dict(l=40, r=20, t=45, b=40),
    )
    return fig


def build_convergence_chart(history: tuple[tuple[float, int], ...]) -> go.Figure:
    """Create a step plot of best feasible objective over optimization time."""
    if not history:
        return go.Figure()
    times = [pt[0] for pt in history]
    dists = [pt[1] for pt in history]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=times,
                y=dists,
                mode="lines+markers",
                line_shape="hv",
                line=dict(color="#059669", width=2.5),
                marker=dict(size=6),
                hovertemplate="Time: %{x:.2f}s<br>Best Distance: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Optimization Convergence (Best Feasible Distance vs. Time)",
        xaxis_title="Elapsed Time (seconds)",
        yaxis_title="Total Distance",
        template="plotly_white",
        height=320,
        margin=dict(l=40, r=20, t=45, b=40),
    )
    return fig
