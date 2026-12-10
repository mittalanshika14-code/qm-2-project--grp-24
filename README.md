# Vehicle Routing Decision-Support System (CVRP)

An interactive Operations Research decision-support application for the classical single-depot **Capacitated Vehicle Routing Problem (CVRP)**, built with Python and Streamlit.

## Features

- **Standard `.vrp` Parser & Validator (`parser.py`)**: Accepts any compatible `CVRP` (`EUC_2D`) `.vrp` file regardless of filename, validates headers, sections, coordinates, demands, and depot definitions, and rejects malformed or unsupported inputs with clear messages.
- **Self-Implemented CVRP Solver (`solver.py`)**: Combines multi-lambda **Clarke-Wright Parallel Savings**, **Variable Neighborhood Descent (VND)** (intra-route 2-opt, candidate-list Relocate, Swap, and 2-opt*), and **Iterated Local Search (Ruin-and-Recreate with Simulated Annealing acceptance)** under a strict **30-second monotonic wall-clock deadline**.
- **Independent Solution Validator (`validator.py`)**: Verifies customer coverage, single-visit constraints, depot start/end rules, vehicle capacity limits, and exact TSPLIB `EUC_2D` integer edge distances independently of the solver.
- **Reproducible Local CLI (`cli.py`)**: Runs the exact same solver and default benchmark settings (`seed=42`, `time_limit=30.0s`) without a browser.
- **Interactive Streamlit Dashboard (`app.py`)**:
  - Overview & operational constraints
  - In-memory, session-isolated `.vrp` upload
  - Default benchmark & custom optimization controls with KPI dashboard
  - Interactive Plotly route map (supporting ~400+ customers smoothly)
  - Vehicle-wise route breakdown & stop-by-stop inspection
  - Data-driven Management Insights (separating observed facts from recommendations)
  - What-if Scenario Comparison (capacity changes, demand scaling, fleet size limits)

## Requirements & Setup

- **Python**: 3.13 (compatible with 3.11, 3.12, 3.13)
- Create and activate a virtual environment, then install dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the Local CLI Solver

```powershell
.\.venv\Scripts\python.exe cli.py path\to\instance.vrp --time-limit 30 --seed 42
```

Add `--json` to output machine-readable JSON results.

## Running the Streamlit Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest test_cvrp.py -v
```
