"""momwire#980 step C, part 1: the below-interface plumbing is a module of
functions over data, and both trunks call it.

`_below_interface` holds what `BSplineSolver` grew for the #553 buried serve
and `RazorSolver` copied for #813: the crossing-junction scope and its #698
exemption audit, the node-mesh advisory's arms, the field-form quadrature
nodes, the grid extents and every named refusal. The solvers keep thin
wrappers that hand in their own state. The bit gate is the existing buried,
crossing, transmitted and razor suites; what this file adds is the SHAPE:

    G-980C-1  the module names no solver attribute (the #801 gate, again).
    G-980C-2  the wrappers are wrappers: bspline's and razor's
              `_crossing_junctions` both route through the shared function,
              and the shared function refuses on the same decks by the same
              sentences the wrappers used to.
    G-980C-3  `bs2` still exports every historical name (`_BURIED_*`,
              `_N_QP_BURIED_FIELD`) as the module's own object — `_couplings`
              and the eznec seam import them there.
    G-980C-4  `pair_extents_below` is `_below_geometry`'s (neither this
              module's nor bspline's) and is looked up at call time — its
              own tests monkeypatch it there, and the plan must see the
              patch.
"""

import ast
import inspect
import sys
from pathlib import Path

import pytest

from momwire import BSplineSolver, RazorSolver
from momwire import _below_geometry as _bg
from momwire import _below_interface as BI
from momwire import bspline as _bs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_crossing_serve_524 import crossing_deck  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:crossing node")


def test_g980c_1_the_module_names_no_solver_attribute():
    tree = ast.parse(inspect.getsource(BI))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for name in (
        "wires_polylines",
        "junctions",
        "ground_z",
        "ground_eps",
        "_radius_per_wire",
        "_wire_media",
        "_find_junctions",
        "_stand_off_floor",
        "_build_geometry",
        "n_qp_sommerfeld",
        "degree",
        # part 2 (#980 step C): the routing moved, so the names it used to
        # reach through `self` must not have followed it. Every one of these
        # is now either a parameter or a member of `BuriedFills`.
        "_below_segments",
        "_buried_medium",
        "_buried_nodes",
        "_buried_serve_plan",
        "_buried_chunked_serves",
        "_refuse_buried_out_of_scope",
        "_crossing_junctions",
        "_crossing_node_members",
        "_crossing_context",
        "_somm_grid",
        "_assemble_Z",
        "_build_J_blocks_subset",
        "_accumulate_Z_subset_chunked",
        "_image_Z_weighted",
        "_image_tangent_dot",
        "_field_galerkin_block",
        "_apply_loading",
        "_checkpoint",
        "_cancel_flag",
        "omega",
        "mu",
        "eps",
    ):
        assert name not in attrs, name
    imported = {
        alias.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module in (None, "bspline", "razor")
        for alias in n.names
    }
    assert not ({"bspline", "razor", "BSplineSolver", "RazorSolver"} & imported)


def test_g980c_2_both_trunks_route_through_the_shared_scope_check(monkeypatch):
    seen = []
    real = BI.crossing_junctions

    def spy(media, groups, grounded, polylines, ground_z, radii, **kw):
        seen.append(
            (tuple(media), len(list(groups)), set(grounded), kw.get("two_radius"))
        )
        return real(media, groups, grounded, polylines, ground_z, radii, **kw)

    monkeypatch.setattr(BI, "crossing_junctions", spy)
    build = crossing_deck(1)
    bs = BSplineSolver(**build)
    got_bs = bs._crossing_junctions()
    assert seen and got_bs == (0,), (seen, got_bs)
    # razor detects its groups rather than reading `junctions=`, and asks the
    # question at CONSTRUCTION (`_refuse_buried_geometry`), which routes the
    # deck to its crossing fill (served since momwire#1149 U2) — so the shared
    # function is reached there, with the same media labels and the same
    # grounded set.
    rz = RazorSolver(**{k: v for k, v in build.items() if k != "degree"})
    assert rz._crossing
    assert len(seen) == 2, seen
    assert seen[0][0] == seen[1][0], "media labels differ between trunks"
    assert seen[0][2] == seen[1][2], "grounded sets differ between trunks"
    # Both trunks opt into the two-radius node: BSpline since antennaknobs
    # plan U5, razor since momwire#1149 U2b (`test_razor_two_radius_1149.py`).
    assert seen[0][3] is True, seen
    assert seen[1][3] is True, seen


def test_g980c_2b_the_scope_refusals_are_the_shared_functions(monkeypatch):
    """Two above members at the node: refused by name through the module."""
    s = BSplineSolver(**crossing_deck(1))
    media = s._wire_media()
    groups = [list(g) for g in s.junctions]
    grounded = s._grounded_junctions()
    above = [w for w, lab in enumerate(media) if lab == "above"]
    assert len(above) == 1, media
    # a second above member at the crossing node: n_above == 2, refused
    two_above = [groups[0] + [(above[0], "start")]] + groups[1:]
    with pytest.raises(NotImplementedError, match="more than one above member"):
        BI.crossing_junctions(
            media,
            two_above,
            grounded,
            s.wires_polylines,
            s.ground_z,
            s._radius_per_wire,
        )
    with pytest.raises(NotImplementedError, match="per-wire radii"):
        BI.crossing_junctions(
            media, groups, grounded, s.wires_polylines, s.ground_z, [0.001, 0.002]
        )


def test_g980c_3_bspline_re_exports_every_historical_name():
    for name in (
        "ENRICHMENT",
        "EXTENDED_KERNEL",
        "DENSE_BUDGET",
        "GRAZING",
        "CROSS_RANGE",
        "DEPTH",
        "CROSS_GRAZING",
    ):
        assert getattr(_bs, f"_BURIED_{name}_REFUSAL") is getattr(
            BI, f"BURIED_{name}_REFUSAL"
        ), name
    # momwire#1053 retired PAST_CAP: past the below/below cap is served, as
    # zero, so neither spelling of the name may linger for a caller to raise.
    assert not hasattr(BI, "BURIED_PAST_CAP_REFUSAL")
    assert not hasattr(_bs, "_BURIED_PAST_CAP_REFUSAL")
    assert _bs._N_QP_BURIED_FIELD is BI.N_QP_BURIED_FIELD == 6
    # momwire#1614: no family refuses the extended kernel below the plane any
    # more; both that serve buried wires declare the one partial sentence.
    from momwire import RazorSolver

    key = "buried+extended_kernel"
    assert RazorSolver.capabilities.partials[key] is (
        BI.BURIED_EXTENDED_KERNEL_ABOVE_ONLY
    )


def test_g980c_4_the_plan_reads_pair_extents_through_below_geometry(monkeypatch):
    seen = {}
    real = _bg.pair_extents_below

    def capture(x, y, d_b, **kw):
        seen["n"] = x.shape[0]
        return real(x, y, d_b, **kw)

    monkeypatch.setattr(_bg, "pair_extents_below", capture)
    s = BSplineSolver(**crossing_deck(1))
    s.compute_impedance()
    assert seen.get("n", 0) > 0, "the buried plan did not call the shared extents"
    assert not hasattr(BI, "pair_extents_below")
    assert not hasattr(_bs, "_pair_extents_below")


def test_g980c_5_the_routing_is_a_function_of_data_and_callables():
    """Part 2's seam, stated as code.

    `compute_Z_operator_buried` may only reach the solver through the
    `BuriedFills` bundle it is handed. If a future edit gives it a solver
    argument, or reaches a fill by import instead of by parameter, the
    routing stops being adoptable by SG and this fails.
    """
    fn = next(
        n
        for n in ast.walk(ast.parse(inspect.getsource(BI)))
        if isinstance(n, ast.FunctionDef) and n.name == "compute_Z_operator_buried"
    )
    args = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
    assert "self" not in args and "solver" not in args, args

    # Every fill it calls must come off the bundle, not off a module global.
    called = {
        n.func.value.id
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
    }
    assert "self" not in called, called

    fills = set(BI.BuriedFills._fields)
    # A member counts as used whether the routing calls it or hands it on:
    # `nodes` goes to `plan_buried`, the pre-fill sequence the fill shares
    # with `BSplineSolver.buried_serve_refusal` (antennaknobs#1464).
    used = {
        n.attr
        for n in ast.walk(fn)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "f"
    }
    assert used <= fills, f"reached a non-bundle name through `f`: {used - fills}"
    # ...and the bundle carries nothing the routing does not use, so it cannot
    # quietly become a grab-bag of solver state.
    assert fills - used == set(), f"unused BuriedFills members: {fills - used}"

    # `plan_buried` is part of the routing, so it holds to the same seam.
    plan = next(
        n
        for n in ast.walk(ast.parse(inspect.getsource(BI)))
        if isinstance(n, ast.FunctionDef) and n.name == "plan_buried"
    )
    plan_args = {a.arg for a in plan.args.args} | {a.arg for a in plan.args.kwonlyargs}
    assert "self" not in plan_args and "solver" not in plan_args, plan_args
    assert "self" not in {
        n.func.value.id
        for n in ast.walk(plan)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
    }


def test_g980c_6_bspline_still_owns_the_moment_shaped_fills():
    """The other half of the seam: the fills did NOT move."""
    for name in (
        "_build_J_blocks_subset",
        "_accumulate_Z_subset_chunked",
        "_image_Z_weighted",
        "_field_galerkin_block",
    ):
        assert callable(getattr(_bs.BSplineSolver, name)), name
        assert not hasattr(BI, name.lstrip("_")), f"{name} should not have moved"
