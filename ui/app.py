"""
Separate Streamlit UI for the noble-loop gas-exchange simulator.

    streamlit run ui/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    st.set_page_config(page_title="Noble Loop Simulator", layout="wide")
    st.title("Noble Loop — Four-Cylinder Gas-Exchange Simulator")
    st.caption("Transparent reference implementation · Cantera thermodynamics · SI units")

    config_path = ROOT / "config" / "conventional_engine.yaml"
    mode = st.sidebar.selectbox("Mode", ["motored", "fired"])
    out_name = st.sidebar.text_input("Results folder", "results/ui_run")
    out_dir = ROOT / out_name

    st.sidebar.header("Run")
    if st.sidebar.button("Run simulation", type="primary"):
        with st.spinner("Integrating cycles…"):
            from noble_loop.diagnostics import run_and_export

            result = run_and_export(config_path, out_dir, mode=mode)
            st.session_state["last_summary"] = result.summary
            st.session_state["out_dir"] = str(out_dir)
            st.success(
                f"Done — converged={result.converged}, cycles={result.cycles_run}"
            )

    tabs = st.tabs(["Results", "Event diagram", "Configuration", "Status"])

    out_dir_ss = Path(st.session_state.get("out_dir", out_dir))
    with tabs[0]:
        summary_path = out_dir_ss / "cycle_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            st.json(summary)
            for name, label in (
                ("pressure_traces.png", "Cylinder & manifold pressures"),
                ("mass_temperature.png", "Mass and temperature"),
                ("valve_mdot.png", "Valve mass flows"),
                ("pv_diagram.png", "p–V diagram"),
            ):
                p = out_dir_ss / name
                if p.exists():
                    st.subheader(label)
                    st.image(str(p), use_container_width=True)
        else:
            st.info("Run a simulation from the sidebar to populate results.")

    with tabs[1]:
        events = out_dir_ss / "four_cylinder_event_diagram.png"
        fallback = ROOT / "results" / "four_cylinder_event_diagram.png"
        target = events if events.exists() else fallback
        if not target.exists():
            from noble_loop.config import load_config
            from noble_loop.diagnostics import plot_four_cylinder_event_diagram

            plot_four_cylinder_event_diagram(load_config(config_path), fallback)
            target = fallback
        st.image(str(target), use_container_width=True)

    with tabs[2]:
        st.code(config_path.read_text(encoding="utf-8"), language="yaml")

    with tabs[3]:
        st.markdown(
            """
            | Capability | Ready |
            |---|---|
            | Geometry / phasing / Cantera | Yes |
            | Compressible valve flow | Yes |
            | Manifolds + lumped runners | Yes |
            | Motored closed cycle | Yes |
            | Four-cylinder coupling | Yes |
            | Wiebe fired placeholder | Yes (coupling only) |
            | Fortran closed-cycle DLL | Schema stub only |

            Claim: verified against analytical, conservation and numerical tests —
            **not experimentally validated**.
            """
        )


if __name__ == "__main__":
    main()
