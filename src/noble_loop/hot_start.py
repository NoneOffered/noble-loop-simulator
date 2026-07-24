"""Persist and restore converged control-volume state (hot-start).

Compatible with the valve-timing thermo IC snapshot keys
(``intake_pressure_Pa``, compositions, …) used by ``apply_hot_start_to_cfg``.
Full snapshots additionally store mass / U / Y for every CV so a new
``Engine.run`` can skip cold-start warmup.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SNAPSHOT_VERSION = 1
DEFAULT_SNAPSHOT_NAME = "hot_start_state.json"


class HotStartMismatch(ValueError):
    """Snapshot layout is incompatible with the current engine (species / CVs)."""


def _cv_blob(cv: Any) -> dict[str, Any]:
    cv.refresh_state()
    st = cv.state
    return {
        "mass_kg": float(cv.mass_kg),
        "U_J": float(cv.U_J),
        "T_K": float(st.T),
        "P_Pa": float(st.P),
        "volume_m3": float(cv.volume_m3),
        "Y": {k: float(v) for k, v in cv.Y.items() if float(v) > 1e-30},
    }


def _mole_frac_nonzero(backend: Any) -> dict[str, float]:
    X = backend.mole_fractions_dict()
    return {k: float(v) for k, v in X.items() if float(v) > 1e-16}


def capture_engine_snapshot(eng: Any) -> dict[str, Any]:
    """Full CV state plus thermo IC keys for valve-timing / YAML hot-start."""
    im = eng.intake_manifold
    em = eng.exhaust_manifold
    im.refresh_state()
    X_im = _mole_frac_nonzero(eng.backend)
    em.refresh_state()
    X_em = _mole_frac_nonzero(eng.backend)

    cylinders: list[dict[str, Any]] = []
    for cyl in eng.cylinders:
        blob = _cv_blob(cyl.cv)
        blob["cylinder_id"] = int(cyl.cylinder_id)
        cylinders.append(blob)

    out: dict[str, Any] = {
        "version": SNAPSHOT_VERSION,
        "tracked_species": list(eng.tracked_species),
        "n_cylinders": len(eng.cylinders),
        "mode": str(getattr(eng, "mode", "")),
        # Thermo IC subset (same keys as snapshot_hot_start_thermo)
        "intake_pressure_Pa": float(im.state.P),
        "intake_temperature_K": float(im.state.T),
        "intake_composition": X_im,
        "exhaust_pressure_Pa": float(em.state.P),
        "exhaust_temperature_K": float(em.state.T),
        "exhaust_composition": X_em,
        "intake_manifold": _cv_blob(im),
        "exhaust_manifold": _cv_blob(em),
        "cylinders": cylinders,
    }
    if eng.condenser is not None:
        out["condenser"] = _cv_blob(eng.condenser)
        out["condenser_Tw_K"] = float(eng.cfg.condenser.Tw_K)

    mbal = getattr(eng, "_mass_balance_mdot_kg_s", None)
    if mbal is not None:
        out["mass_balance_mdot_kg_s"] = float(mbal)

    inj_mdot: dict[str, float] = {}
    for inj in getattr(eng, "injector_runtime", []) or []:
        inj_mdot[str(inj.id)] = float(inj.mdot_kg_s)
    if inj_mdot:
        out["injector_mdot_kg_s"] = inj_mdot

    return out


def thermo_ic_from_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    """Extract the valve-timing thermo IC dict from a full or thermo-only snap."""
    required = (
        "intake_pressure_Pa",
        "intake_temperature_K",
        "intake_composition",
        "exhaust_pressure_Pa",
        "exhaust_temperature_K",
        "exhaust_composition",
    )
    missing = [k for k in required if k not in snap]
    if missing:
        raise HotStartMismatch(f"snapshot missing thermo keys: {missing}")
    out: dict[str, Any] = {k: snap[k] for k in required}
    if "condenser_Tw_K" in snap:
        out["condenser_Tw_K"] = snap["condenser_Tw_K"]
    return out


def save_snapshot(path: str | Path, snap: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    return path


def load_snapshot(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"hot-start snapshot not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise HotStartMismatch("snapshot root must be a JSON object")
    return data


def resolve_snapshot_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    if p.is_dir():
        return p / DEFAULT_SNAPSHOT_NAME
    return p


def _apply_cv_blob(cv: Any, blob: dict[str, Any], *, name: str) -> None:
    for key in ("mass_kg", "U_J", "Y"):
        if key not in blob:
            raise HotStartMismatch(f"{name}: missing '{key}'")
    mass = float(blob["mass_kg"])
    U = float(blob["U_J"])
    Y_raw = blob["Y"]
    if not isinstance(Y_raw, dict) or not Y_raw:
        raise HotStartMismatch(f"{name}: Y must be a non-empty dict")
    if mass <= 0.0:
        raise HotStartMismatch(f"{name}: non-positive mass_kg={mass}")
    cv.mass_kg = mass
    cv.U_J = U
    cv.Y = {str(k): float(v) for k, v in Y_raw.items()}
    cv.refresh_state()


def validate_snapshot_layout(eng: Any, snap: dict[str, Any]) -> None:
    """Raise HotStartMismatch if species / cylinder layout cannot be applied."""
    ver = int(snap.get("version", 0) or 0)
    if ver not in (0, SNAPSHOT_VERSION):
        raise HotStartMismatch(
            f"unsupported snapshot version {ver} (expected {SNAPSHOT_VERSION})"
        )

    # Full CV snapshots require matching tracked species + cylinder count.
    has_full = "intake_manifold" in snap and "cylinders" in snap
    if not has_full:
        # Thermo-only (valve-timing style) — layout check is soft.
        if "intake_pressure_Pa" not in snap:
            raise HotStartMismatch("snapshot has neither CV state nor thermo ICs")
        return

    n_cyl = int(snap.get("n_cylinders", len(snap.get("cylinders") or [])))
    if n_cyl != len(eng.cylinders):
        raise HotStartMismatch(
            f"n_cylinders mismatch: snapshot={n_cyl}, engine={len(eng.cylinders)}"
        )

    snap_sp = snap.get("tracked_species")
    if snap_sp is not None:
        eng_sp = list(eng.tracked_species)
        if list(snap_sp) != eng_sp:
            raise HotStartMismatch(
                "tracked_species mismatch (ODE stride / composition layout changed): "
                f"snapshot={list(snap_sp)}, engine={eng_sp}"
            )

    if eng.condenser is not None and "condenser" not in snap:
        raise HotStartMismatch("engine has condenser but snapshot has no condenser CV")


def apply_snapshot_to_engine(eng: Any, snap: dict[str, Any]) -> str:
    """Apply snapshot to a constructed Engine.

    Returns ``\"full\"`` or ``\"thermo\"`` describing what was applied.
    Raises ``HotStartMismatch`` on incompatible layout (caller may cold-start).
    """
    validate_snapshot_layout(eng, snap)

    has_full = "intake_manifold" in snap and "cylinders" in snap
    if has_full:
        _apply_cv_blob(eng.intake_manifold, snap["intake_manifold"], name="intake_manifold")
        _apply_cv_blob(eng.exhaust_manifold, snap["exhaust_manifold"], name="exhaust_manifold")
        if eng.condenser is not None:
            _apply_cv_blob(eng.condenser, snap["condenser"], name="condenser")

        by_id = {
            int(c["cylinder_id"]): c
            for c in snap["cylinders"]
            if "cylinder_id" in c
        }
        if len(by_id) != len(eng.cylinders):
            # Fall back to list order if ids missing / incomplete
            if len(snap["cylinders"]) != len(eng.cylinders):
                raise HotStartMismatch("cylinder list length mismatch")
            for cyl, blob in zip(eng.cylinders, snap["cylinders"]):
                _apply_cv_blob(cyl.cv, blob, name=f"cylinder_{cyl.cylinder_id}")
                local0 = float(eng.crank.local_angle(cyl.cylinder_id, 0.0))
                cyl.set_volume(local0)
        else:
            for cyl in eng.cylinders:
                blob = by_id[int(cyl.cylinder_id)]
                _apply_cv_blob(cyl.cv, blob, name=f"cylinder_{cyl.cylinder_id}")
                local0 = float(eng.crank.local_angle(cyl.cylinder_id, 0.0))
                cyl.set_volume(local0)

        if "mass_balance_mdot_kg_s" in snap:
            eng._mass_balance_mdot_kg_s = float(snap["mass_balance_mdot_kg_s"])

        inj_mdot = snap.get("injector_mdot_kg_s") or {}
        if inj_mdot:
            from dataclasses import replace

            for i, inj in enumerate(eng.injector_runtime):
                if inj.id in inj_mdot:
                    eng.injector_runtime[i] = replace(
                        inj, mdot_kg_s=float(inj_mdot[inj.id])
                    )
        return "full"

    # Thermo-only: rebuild IM/EM/CD/cyl from TPX like Engine.__init__
    T_im = float(snap["intake_temperature_K"])
    P_im = float(snap["intake_pressure_Pa"])
    X_im = dict(snap["intake_composition"])
    T_em = float(snap["exhaust_temperature_K"])
    P_em = float(snap["exhaust_pressure_Pa"])
    X_em = dict(snap["exhaust_composition"])

    def _set_tpx(cv: Any, T: float, P: float, X: dict[str, float]) -> None:
        st = eng.backend.set_TPX(T, P, eng._normalize_comp(X), basis="mole")
        cv.mass_kg = float(st.density * cv.volume_m3)
        cv.U_J = float(st.u * cv.mass_kg)
        cv.Y = dict(st.Y)
        cv.refresh_state()

    _set_tpx(eng.intake_manifold, T_im, P_im, X_im)
    _set_tpx(eng.exhaust_manifold, T_em, P_em, X_em)
    if eng.condenser is not None:
        _set_tpx(eng.condenser, T_em, P_em, X_em)
    for cyl in eng.cylinders:
        local0 = float(eng.crank.local_angle(cyl.cylinder_id, 0.0))
        cyl.set_volume(local0)
        _set_tpx(cyl.cv, T_im, P_im, X_im)
    return "thermo"


def try_apply_hot_start(
    eng: Any,
    *,
    initial_state: dict[str, Any] | None = None,
    hot_start_path: str | Path | None = None,
) -> tuple[bool, str]:
    """Load/apply hot-start; return (ok, message). Never raises for mismatch."""
    snap: dict[str, Any] | None = initial_state
    src = "initial_state"
    if snap is None:
        path = resolve_snapshot_path(
            hot_start_path
            if hot_start_path is not None
            else getattr(getattr(eng, "cfg", None), "numerics", None)
            and getattr(eng.cfg.numerics, "hot_start_path", None)
        )
        if path is None:
            return False, "no hot-start requested"
        try:
            snap = load_snapshot(path)
            src = str(path)
        except FileNotFoundError as exc:
            return False, str(exc)
        except (json.JSONDecodeError, OSError, HotStartMismatch) as exc:
            return False, f"failed to load hot-start ({src}): {exc}"

    try:
        kind = apply_snapshot_to_engine(eng, snap)
    except HotStartMismatch as exc:
        return False, f"hot-start rejected ({src}): {exc} — using cold start"
    except Exception as exc:  # noqa: BLE001 — fall back cleanly
        return False, f"hot-start failed ({src}): {exc} — using cold start"

    return True, f"hot-start applied ({kind}) from {src}"


# ---------------------------------------------------------------------------
# Batch hot-start bank: reuse a nearby converged ODE state
# ---------------------------------------------------------------------------

def operating_point_distance(
    *,
    speed_a: float,
    load_a: float,
    speed_b: float,
    load_b: float,
    spark_a: float | None = None,
    spark_b: float | None = None,
) -> float:
    """Normalised distance between operating points (≈1 ⇒ meaningfully different)."""
    dn = (float(speed_a) - float(speed_b)) / 500.0
    dl = (float(load_a) - float(load_b)) / 2.0
    ds = 0.0
    if spark_a is not None and spark_b is not None:
        ds = (float(spark_a) - float(spark_b)) / 5.0
    return float((dn * dn + dl * dl + 0.25 * ds * ds) ** 0.5)


class HotStartBank:
    """On-disk bank of converged CV snapshots for batch / optimisation runs.

    Workers append snapshots as cases finish; later (or parallel) cases pick the
    nearest neighbour within ``max_distance`` as ``Engine`` initial state.
    """

    def __init__(self, root: str | Path, *, max_distance: float = 2.5) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.jsonl"
        self.max_distance = float(max_distance)

    def _entries(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if self.index_path.is_file():
            try:
                for line in self.index_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict) and row.get("path"):
                        entries.append(row)
            except OSError:
                pass
        # Also pick up orphaned snapshot files (index append race / crash).
        known = {str(e.get("path")) for e in entries}
        for path in sorted(self.root.glob("hs_*.json")):
            rel = path.name
            if rel in known:
                continue
            try:
                snap = load_snapshot(path)
            except (OSError, json.JSONDecodeError, HotStartMismatch):
                continue
            meta = snap.get("bank_meta") if isinstance(snap.get("bank_meta"), dict) else {}
            entries.append(
                {
                    "path": rel,
                    "speed_rpm": float(meta.get("speed_rpm", snap.get("speed_rpm", 0.0)) or 0.0),
                    "load": float(meta.get("load", snap.get("load", 0.0)) or 0.0),
                    "spark": meta.get("spark"),
                    "case_id": meta.get("case_id"),
                }
            )
        return entries

    def find_nearest(
        self,
        *,
        speed_rpm: float,
        load: float,
        spark: float | None = None,
        max_distance: float | None = None,
    ) -> Path | None:
        cap = self.max_distance if max_distance is None else float(max_distance)
        best_path: Path | None = None
        best_d = float("inf")
        for e in self._entries():
            path = self.root / str(e["path"])
            if not path.is_file():
                continue
            sp = e.get("spark")
            try:
                sp_f = float(sp) if sp is not None else None
            except (TypeError, ValueError):
                sp_f = None
            d = operating_point_distance(
                speed_a=speed_rpm,
                load_a=load,
                speed_b=float(e.get("speed_rpm") or 0.0),
                load_b=float(e.get("load") or 0.0),
                spark_a=spark,
                spark_b=sp_f,
            )
            if d < best_d and d <= cap:
                best_d = d
                best_path = path
        return best_path

    def store(
        self,
        snap: dict[str, Any],
        *,
        speed_rpm: float,
        load: float,
        spark: float | None = None,
        case_id: str | None = None,
        converged: bool = True,
    ) -> Path | None:
        if not converged or not snap:
            return None
        import hashlib
        import time

        tag = case_id or f"{speed_rpm:.0f}_{load:.3f}_{time.time_ns()}"
        digest = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:12]
        name = f"hs_{digest}.json"
        path = self.root / name
        payload = dict(snap)
        payload["bank_meta"] = {
            "speed_rpm": float(speed_rpm),
            "load": float(load),
            "spark": float(spark) if spark is not None else None,
            "case_id": case_id,
        }
        try:
            save_snapshot(path, payload)
            row = {
                "path": name,
                "speed_rpm": float(speed_rpm),
                "load": float(load),
                "spark": float(spark) if spark is not None else None,
                "case_id": case_id,
            }
            with self.index_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError:
            return None
        return path


def study_hot_start_bank_dir(study_dir: Path) -> Path:
    return Path(study_dir) / "hot_start_bank"
