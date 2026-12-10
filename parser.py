"""Robust parser and validator for standard TSPLIB/CVRPLIB .vrp files."""

from __future__ import annotations

import math
from pathlib import Path

from models import CVRPInstance


class VRPParseError(ValueError):
    """Raised when a .vrp input file is malformed or unsupported."""


_SUPPORTED_TYPES = {"CVRP"}
_SUPPORTED_EDGE_WEIGHT_TYPES = {"EUC_2D"}
_SECTION_HEADERS = {
    "NODE_COORD_SECTION",
    "DEMAND_SECTION",
    "DEPOT_SECTION",
    "EDGE_WEIGHT_SECTION",
    "DISPLAY_DATA_SECTION",
    "EOF",
}


def parse_vrp_text(text: str, source_name: str = "uploaded.vrp") -> CVRPInstance:
    """Parse and validate a standard single-depot CVRP .vrp text payload."""
    if not text or not text.strip():
        raise VRPParseError("The uploaded file is empty.")

    lines = text.splitlines()
    headers: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    current_section: str | None = None
    saw_eof = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        upper_token = line.split()[0].upper()
        if upper_token == "EOF":
            saw_eof = True
            break

        if upper_token in _SECTION_HEADERS and ":" not in line:
            current_section = upper_token
            if current_section in sections:
                raise VRPParseError(f"Duplicate section '{current_section}' found.")
            sections[current_section] = []
            continue

        if current_section is None:
            if ":" not in line:
                raise VRPParseError(
                    f"Malformed header line outside any section: '{line}'."
                )
            key, val = line.split(":", 1)
            key_clean = key.strip().upper()
            val_clean = val.strip()
            if not key_clean:
                raise VRPParseError(f"Empty header key in line: '{line}'.")
            headers[key_clean] = val_clean
        else:
            sections[current_section].append(line)

    # Validate required headers
    problem_type = headers.get("TYPE", "").upper()
    if not problem_type:
        raise VRPParseError("Missing required header 'TYPE'.")
    if problem_type not in _SUPPORTED_TYPES:
        raise VRPParseError(
            f"Unsupported problem TYPE '{headers.get('TYPE')}'. Only 'CVRP' is supported."
        )

    edge_weight_type = headers.get("EDGE_WEIGHT_TYPE", "").upper()
    if not edge_weight_type:
        raise VRPParseError("Missing required header 'EDGE_WEIGHT_TYPE'.")
    if edge_weight_type not in _SUPPORTED_EDGE_WEIGHT_TYPES:
        raise VRPParseError(
            f"Unsupported EDGE_WEIGHT_TYPE '{headers.get('EDGE_WEIGHT_TYPE')}'. "
            "Only 'EUC_2D' is supported."
        )

    if "DIMENSION" not in headers:
        raise VRPParseError("Missing required header 'DIMENSION'.")
    try:
        dimension = int(headers["DIMENSION"])
    except ValueError as exc:
        raise VRPParseError(
            f"Invalid DIMENSION '{headers['DIMENSION']}': must be an integer."
        ) from exc
    if dimension < 2:
        raise VRPParseError(
            f"Invalid DIMENSION {dimension}: must be at least 2 (1 depot + 1 customer)."
        )

    if "CAPACITY" not in headers:
        raise VRPParseError("Missing required header 'CAPACITY'.")
    try:
        cap_float = float(headers["CAPACITY"])
    except ValueError as exc:
        raise VRPParseError(
            f"Invalid CAPACITY '{headers['CAPACITY']}': must be numeric."
        ) from exc
    if not math.isfinite(cap_float) or cap_float <= 0 or not cap_float.is_integer():
        raise VRPParseError(
            f"Invalid CAPACITY '{headers['CAPACITY']}': must be a positive integer."
        )
    capacity = int(cap_float)

    # Validate required sections
    for req_sec in ("NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"):
        if req_sec not in sections:
            raise VRPParseError(f"Missing required section '{req_sec}'.")

    # Parse NODE_COORD_SECTION
    coords: dict[int, tuple[float, float]] = {}
    node_ids: list[int] = []
    for line in sections["NODE_COORD_SECTION"]:
        parts = line.split()
        if len(parts) < 3:
            raise VRPParseError(
                f"Malformed line in NODE_COORD_SECTION (expected 'id x y'): '{line}'."
            )
        try:
            nid = int(parts[0])
            x = float(parts[1])
            y = float(parts[2])
        except ValueError as exc:
            raise VRPParseError(
                f"Non-numeric node coordinate entry: '{line}'."
            ) from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise VRPParseError(f"Non-finite coordinate values for node {nid}.")
        if nid in coords:
            raise VRPParseError(
                f"Duplicate node ID {nid} found in NODE_COORD_SECTION."
            )
        coords[nid] = (x, y)
        node_ids.append(nid)

    if len(coords) != dimension:
        raise VRPParseError(
            f"NODE_COORD_SECTION has {len(coords)} nodes, but DIMENSION is {dimension}."
        )

    # Parse DEMAND_SECTION
    demands: dict[int, int] = {}
    for line in sections["DEMAND_SECTION"]:
        parts = line.split()
        if len(parts) < 2:
            raise VRPParseError(
                f"Malformed line in DEMAND_SECTION (expected 'id demand'): '{line}'."
            )
        try:
            nid = int(parts[0])
            dem_val = float(parts[1])
        except ValueError as exc:
            raise VRPParseError(f"Non-numeric demand entry: '{line}'.") from exc
        if not math.isfinite(dem_val) or dem_val < 0 or not dem_val.is_integer():
            raise VRPParseError(
                f"Invalid demand '{parts[1]}' for node {nid}: must be a non-negative integer."
            )
        if nid in demands:
            raise VRPParseError(f"Duplicate node ID {nid} found in DEMAND_SECTION.")
        if nid not in coords:
            raise VRPParseError(
                f"Node ID {nid} in DEMAND_SECTION is missing from NODE_COORD_SECTION."
            )
        demands[nid] = int(dem_val)

    if len(demands) != dimension:
        missing = sorted(set(coords.keys()) - set(demands.keys()))
        raise VRPParseError(
            f"DEMAND_SECTION is missing demands for node IDs: {missing[:10]}."
        )

    # Parse DEPOT_SECTION
    depot_ids: list[int] = []
    for line in sections["DEPOT_SECTION"]:
        for token in line.split():
            try:
                val = int(token)
            except ValueError as exc:
                raise VRPParseError(
                    f"Non-integer depot ID '{token}' in DEPOT_SECTION."
                ) from exc
            if val == -1:
                break
            depot_ids.append(val)
        if -1 in [int(t) for t in line.split()]:
            break

    if not depot_ids:
        raise VRPParseError("DEPOT_SECTION does not specify a depot ID.")
    if len(depot_ids) > 1:
        raise VRPParseError(
            f"Multiple depots specified ({depot_ids}); only single-depot CVRP is supported."
        )
    depot_id = depot_ids[0]
    if depot_id not in coords:
        raise VRPParseError(
            f"Depot ID {depot_id} is not defined in NODE_COORD_SECTION."
        )
    if demands[depot_id] != 0:
        raise VRPParseError(
            f"Depot node {depot_id} must have demand 0, found {demands[depot_id]}."
        )

    if not saw_eof and "EOF" in text.upper():
        # Not fatal, just standard TSPLIB files usually end with EOF
        pass

    name = headers.get("NAME", Path(source_name).stem).strip() or Path(source_name).stem
    comment = headers.get("COMMENT", "").strip()

    return CVRPInstance(
        name=name,
        problem_type=problem_type,
        dimension=dimension,
        edge_weight_type=edge_weight_type,
        capacity=capacity,
        depot_id=depot_id,
        node_ids=tuple(node_ids),
        coords=coords,
        demands=demands,
        comment=comment,
    )


def parse_vrp_file(path: str | Path) -> CVRPInstance:
    """Read and parse a .vrp file from disk."""
    p = Path(path)
    if not p.is_file():
        raise VRPParseError(f"File not found: '{p}'.")
    try:
        content = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise VRPParseError(f"Unable to read '{p}': {exc}") from exc
    return parse_vrp_text(content, source_name=p.name)
