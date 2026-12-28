from __future__ import annotations

from dataclasses import replace

from rung.factory.delta import compare_deltas, compute_delta
from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    Contract,
    FileFacts,
    Reference,
    Span,
    Symbol,
    Uncertainty,
)


def _graph(commit_sha: str, files: dict[str, FileFacts]) -> CommitGraph:
    return CommitGraph(
        commit_sha=commit_sha,
        env_hash="sha256:env",
        adapter="ts",
        schema_version=SCHEMA_VERSION,
        files=files,
    )


def _span(file: str, line: int = 1) -> Span:
    return Span(file=file, line=line, col=1, end_line=line, end_col=10)


def test_default_change_collides_with_defaulted_caller_only() -> None:
    hook_file = "src/hooks/use-disclosure.ts"
    caller_default_file = "src/components/dialog.tsx"
    caller_explicit_file = "src/components/drawer.tsx"
    sym_id = f"ts:{hook_file}#useDisclosure"

    sym_fork = Symbol(
        id=sym_id,
        kind="fn",
        name="useDisclosure",
        span=_span(hook_file, 5),
        signature="(initial?: boolean, reset?: boolean) => Disclosure",
        defaults=(("initial", "false"), ("reset", "false")),
        body_hash="sha256:body1",
        exports=("useDisclosure",),
    )
    sym_head_default_changed = Symbol(
        id=sym_id,
        kind="fn",
        name="useDisclosure",
        span=_span(hook_file, 5),
        signature="(initial?: boolean, reset?: boolean) => Disclosure",
        defaults=(("initial", "true"), ("reset", "false")),
        body_hash="sha256:body1",
        exports=("useDisclosure",),
    )

    ref_defaulted = Reference(
        source_id=f"ts:{caller_default_file}#Dialog",
        target_id=sym_id,
        kind="call",
        span=_span(caller_default_file, 12),
        explicit_args=(),
        defaulted_args=("initial", "reset"),
        confidence="exact",
        scope=caller_default_file,
        detail="useDisclosure()",
    )
    ref_explicit_initial = Reference(
        source_id=f"ts:{caller_explicit_file}#Drawer",
        target_id=sym_id,
        kind="call",
        span=_span(caller_explicit_file, 20),
        explicit_args=("initial",),
        defaulted_args=("reset",),
        confidence="exact",
        scope=caller_explicit_file,
        detail="useDisclosure(false)",
    )

    fork_graph = _graph(
        "fork0",
        {
            hook_file: FileFacts(hook_file, "blob-h0", (sym_fork,), (), (), ()),
            caller_default_file: FileFacts(caller_default_file, "blob-d0", (), (), (), ()),
            caller_explicit_file: FileFacts(caller_explicit_file, "blob-e0", (), (), (), ()),
        },
    )
    head_a = _graph(
        "head-a",
        {
            hook_file: FileFacts(hook_file, "blob-h1", (sym_head_default_changed,), (), (), ()),
        },
    )
    head_b_defaulted = _graph(
        "head-b",
        {
            caller_default_file: FileFacts(
                caller_default_file, "blob-d1", (), (ref_defaulted,), (), ()
            ),
        },
    )
    head_c_explicit = _graph(
        "head-c",
        {
            caller_explicit_file: FileFacts(
                caller_explicit_file, "blob-e1", (), (ref_explicit_initial,), (), ()
            ),
        },
    )

    delta_a = compute_delta("work/a", fork_graph, head_a, [f".\\{hook_file}", hook_file])
    assert delta_a.changed_files == (hook_file,)
    assert len(delta_a.defaults_changed) == 1
    assert delta_a.defaults_changed[0][2] == ("initial",)
    assert delta_a.body_changed == ()

    delta_b = compute_delta("work/b", fork_graph, head_b_defaulted, [caller_default_file])
    delta_c = compute_delta("work/c", fork_graph, head_c_explicit, [caller_explicit_file])

    collisions = compare_deltas("work/a", delta_a, "work/b", delta_b)
    assert len(collisions) == 1
    assert collisions[0].kind == "default"
    assert collisions[0].target == sym_id
    assert collisions[0].left == "work/a"
    assert collisions[0].right == "work/b"
    assert collisions[0].left_spans == (_span(hook_file, 5),)
    assert collisions[0].right_spans == (_span(caller_default_file, 12),)

    # Symmetric argument order returns identical output
    assert compare_deltas("work/b", delta_b, "work/a", delta_a) == collisions

    # Explicit passing of the changed param (`initial`) produces zero interaction
    assert compare_deltas("work/a", delta_a, "work/c", delta_c) == []


def test_interface_removal_and_behaviour_change() -> None:
    lib_file = "src/lib/math.ts"
    caller_file = "src/app/calc.ts"
    sym_removed_id = f"ts:{lib_file}#legacySum"
    sym_iface_body_id = f"ts:{lib_file}#formatPrice"
    sym_body_only_id = f"ts:{lib_file}#taxRate"

    sym_removed = Symbol(
        id=sym_removed_id,
        kind="fn",
        name="legacySum",
        span=_span(lib_file, 3),
        signature="(a: number, b: number) => number",
        defaults=(),
        body_hash="sha256:rm",
        exports=("legacySum",),
    )
    sym_iface_fork = Symbol(
        id=sym_iface_body_id,
        kind="fn",
        name="formatPrice",
        span=_span(lib_file, 10),
        signature="(cents: number) => string",
        defaults=(),
        body_hash="sha256:fp1",
        exports=("formatPrice",),
    )
    sym_iface_head = Symbol(
        id=sym_iface_body_id,
        kind="fn",
        name="formatPrice",
        span=_span(lib_file, 10),
        signature="(cents: number, currency: string) => string",
        defaults=(),
        body_hash="sha256:fp2",
        exports=("formatPrice",),
    )
    sym_body_fork = Symbol(
        id=sym_body_only_id,
        kind="fn",
        name="taxRate",
        span=_span(lib_file, 20),
        signature="(region: string) => number",
        defaults=(),
        body_hash="sha256:tr1",
        exports=("taxRate",),
    )
    sym_body_head = Symbol(
        id=sym_body_only_id,
        kind="fn",
        name="taxRate",
        span=_span(lib_file, 20),
        signature="(region: string) => number",
        defaults=(),
        body_hash="sha256:tr2",
        exports=("taxRate",),
    )

    caller_sym_fork = Symbol(
        id=f"ts:{caller_file}#compute",
        kind="fn",
        name="compute",
        span=_span(caller_file, 1),
        signature="() => void",
        defaults=(),
        body_hash="sha256:c1",
        exports=("compute",),
    )
    caller_sym_head = Symbol(
        id=f"ts:{caller_file}#compute",
        kind="fn",
        name="compute",
        span=_span(caller_file, 1),
        signature="() => void",
        defaults=(),
        body_hash="sha256:c2",
        exports=("compute",),
    )

    # Touch an existing reference to sym_removed, add refs to sym_iface_body_id and sym_body_only_id,
    # and include an unknown-confidence reference that must NOT match interface.
    ref_removed_existing = Reference(
        source_id=f"ts:{caller_file}#compute",
        target_id=sym_removed_id,
        kind="type_ref",
        span=_span(caller_file, 4),
        explicit_args=(),
        defaulted_args=(),
        confidence="candidate_set",
        scope=caller_file,
        detail="typeof legacySum",
    )
    ref_removed_shifted = Reference(
        source_id=f"ts:{caller_file}#compute",
        target_id=sym_removed_id,
        kind="type_ref",
        span=_span(caller_file, 6),
        explicit_args=(),
        defaulted_args=(),
        confidence="candidate_set",
        scope=caller_file,
        detail="typeof legacySum",
    )
    ref_iface_body = Reference(
        source_id=f"ts:{caller_file}#compute",
        target_id=sym_iface_body_id,
        kind="call",
        span=_span(caller_file, 8),
        explicit_args=("cents",),
        defaulted_args=(),
        confidence="exact",
        scope=caller_file,
        detail="formatPrice(100)",
    )
    ref_body_only = Reference(
        source_id=f"ts:{caller_file}#compute",
        target_id=sym_body_only_id,
        kind="call",
        span=_span(caller_file, 9),
        explicit_args=("region",),
        defaulted_args=(),
        confidence="exact",
        scope=caller_file,
        detail="taxRate('US')",
    )
    ref_unknown_conf = Reference(
        source_id=f"ts:{caller_file}#compute",
        target_id=sym_removed_id,
        kind="call",
        span=_span(caller_file, 10),
        explicit_args=(),
        defaulted_args=(),
        confidence="unknown",
        scope=caller_file,
        detail="unknown",
    )

    fork_graph = _graph(
        "fork0",
        {
            lib_file: FileFacts(
                lib_file, "l0", (sym_removed, sym_iface_fork, sym_body_fork), (), (), ()
            ),
            caller_file: FileFacts(
                caller_file, "c0", (caller_sym_fork,), (ref_removed_existing,), (), ()
            ),
        },
    )
    head_a = _graph(
        "head-a",
        {
            lib_file: FileFacts(
                lib_file, "l1", (sym_iface_head, sym_body_head), (), (), ()
            ),
        },
    )
    head_b = _graph(
        "head-b",
        {
            caller_file: FileFacts(
                caller_file,
                "c1",
                (caller_sym_head,),
                (ref_removed_shifted, ref_iface_body, ref_body_only, ref_unknown_conf),
                (),
                (),
            ),
        },
    )

    delta_a = compute_delta("mr-1", fork_graph, head_a, [lib_file])
    delta_b = compute_delta("mr-2", fork_graph, head_b, [caller_file])

    assert len(delta_b.refs_touched) == 1
    assert delta_b.refs_touched[0] == ref_removed_shifted

    interactions = compare_deltas("mr-1", delta_a, "mr-2", delta_b)
    by_pair = {(i.kind, i.target): i for i in interactions}

    # `ref_removed_shifted` is B's unchanged call (only its line moved) inside `compute`, which B edited: not proof
    # of a hold, so the removed symbol meets as uncertain (serialized verification). B's added calls still hold.
    assert set(by_pair.keys()) == {
        ("uncertain", sym_removed_id),
        ("interface", sym_iface_body_id),
        ("behaviour", sym_body_only_id),
    }
    # Canonical suppression: formatPrice had both interface and body change; only interface is emitted.
    assert ("behaviour", sym_iface_body_id) not in by_pair


def test_tanstack_prefix_collision_despite_surviving_detail_key() -> None:
    query_file = "src/features/discussions/api.ts"
    mut_file = "src/features/discussions/create.ts"
    read_fallback_file = "src/features/discussions/sidebar.tsx"
    read_no_fallback_file = "src/features/discussions/banner.tsx"
    qc_owner = "ts:src/lib/react-query.ts#queryClient"

    def_list_old = Contract(
        id="c1",
        kind="query_key",
        owner_id=qc_owner,
        key_parts=("discussions",),
        mode="define",
        span=_span(query_file, 10),
        has_fallback=False,
    )
    def_detail_surviving = Contract(
        id="c2",
        kind="query_key",
        owner_id=qc_owner,
        key_parts=("discussions", "*"),
        mode="define",
        span=_span(query_file, 20),
        has_fallback=False,
    )
    def_list_renamed = Contract(
        id="c3",
        kind="query_key",
        owner_id=qc_owner,
        key_parts=("discussion-list-v2",),
        mode="define",
        span=_span(query_file, 10),
        has_fallback=False,
    )

    inv_prefix = Contract(
        id="c4",
        kind="query_key",
        owner_id=qc_owner,
        key_parts=("discussions",),
        mode="invalidate_prefix",
        span=_span(mut_file, 15),
        has_fallback=False,
    )
    inv_exact_longer = Contract(
        id="c5",
        kind="query_key",
        owner_id=qc_owner,
        key_parts=("discussions", "123"),
        mode="invalidate_exact",
        span=_span(mut_file, 18),
        has_fallback=False,
    )
    inv_prefix_other_owner = Contract(
        id="c6",
        kind="query_key",
        owner_id="ts:src/lib/other-query.ts#otherClient",
        key_parts=("discussions",),
        mode="invalidate_prefix",
        span=_span(mut_file, 22),
        has_fallback=False,
    )
    read_with_fallback = Contract(
        id="c7",
        kind="query_key",
        owner_id="*",
        key_parts=("discussions",),
        mode="read",
        span=_span(read_fallback_file, 8),
        has_fallback=True,
    )
    read_without_fallback = Contract(
        id="c8",
        kind="query_key",
        owner_id="*",
        key_parts=("discussions",),
        mode="read",
        span=_span(read_no_fallback_file, 8),
        has_fallback=False,
    )

    fork_graph = _graph(
        "fork0",
        {
            query_file: FileFacts(
                query_file, "q0", (), (), (def_list_old, def_detail_surviving), ()
            ),
            mut_file: FileFacts(mut_file, "m0", (), (), (), ()),
            read_fallback_file: FileFacts(read_fallback_file, "rf0", (), (), (), ()),
            read_no_fallback_file: FileFacts(read_no_fallback_file, "rnf0", (), (), (), ()),
        },
    )
    head_e = _graph(
        "head-e",
        {
            query_file: FileFacts(
                query_file, "q1", (), (), (def_list_renamed, def_detail_surviving), ()
            ),
        },
    )
    head_f_prefix = _graph(
        "head-f",
        {
            mut_file: FileFacts(mut_file, "m1", (), (), (inv_prefix,), ()),
        },
    )
    head_f_exact_mismatch = _graph(
        "head-f-exact",
        {
            mut_file: FileFacts(mut_file, "m2", (), (), (inv_exact_longer,), ()),
        },
    )
    head_f_other_owner = _graph(
        "head-f-owner",
        {
            mut_file: FileFacts(mut_file, "m3", (), (), (inv_prefix_other_owner,), ()),
        },
    )
    head_fallback = _graph(
        "head-fb",
        {
            read_fallback_file: FileFacts(
                read_fallback_file, "rf1", (), (), (read_with_fallback,), ()
            ),
        },
    )
    head_no_fallback = _graph(
        "head-nfb",
        {
            read_no_fallback_file: FileFacts(
                read_no_fallback_file, "rnf1", (), (), (read_without_fallback,), ()
            ),
        },
    )

    delta_e = compute_delta("work/e", fork_graph, head_e, [query_file])
    delta_f = compute_delta("work/f", fork_graph, head_f_prefix, [mut_file])
    delta_f_exact = compute_delta("work/f-exact", fork_graph, head_f_exact_mismatch, [mut_file])
    delta_f_owner = compute_delta("work/f-owner", fork_graph, head_f_other_owner, [mut_file])
    delta_fb = compute_delta("work/fb", fork_graph, head_fallback, [read_fallback_file])
    delta_nfb = compute_delta("work/nfb", fork_graph, head_no_fallback, [read_no_fallback_file])

    # Surviving ('discussions', '*') does NOT cancel removed ('discussions',)
    hits = compare_deltas("work/e", delta_e, "work/f", delta_f)
    assert len(hits) == 1
    assert hits[0].kind == "contract"
    assert "discussions" in hits[0].target

    # invalidate_exact with longer key ('discussions', '123') does NOT match ('discussions',)
    assert compare_deltas("work/e", delta_e, "work/f-exact", delta_f_exact) == []

    # Different concrete owner_id stays clear
    assert compare_deltas("work/e", delta_e, "work/f-owner", delta_f_owner) == []

    # read with has_fallback=True stays clear; has_fallback=False collides via wildcard owner '*'
    assert compare_deltas("work/e", delta_e, "work/fb", delta_fb) == []
    nfb_hits = compare_deltas("work/e", delta_e, "work/nfb", delta_nfb)
    assert len(nfb_hits) == 1
    assert nfb_hits[0].kind == "contract"


def test_baseline_uncertainty_subtracted_and_new_uncertainty_strictly_scoped() -> None:
    disclosure_file = "src/hooks/use-disclosure.ts"
    caller_file = "src/components/menu.tsx"
    unrelated_file = "src/components/seo.tsx"

    pre_existing_unc = Uncertainty(
        id="u-old",
        scope_file=disclosure_file,
        scope_symbol=f"ts:{disclosure_file}#*",
        kind="any_access",
        detail="anyVal.frobnicate()",
        span=_span(disclosure_file, 3),
    )
    pre_existing_shifted = Uncertainty(
        id="u-old-moved",
        scope_file=disclosure_file,
        scope_symbol=f"ts:{disclosure_file}#*",
        kind="any_access",
        detail="anyVal.frobnicate()",
        span=_span(disclosure_file, 14),
    )
    new_unc = Uncertainty(
        id="u-new",
        scope_file=disclosure_file,
        scope_symbol=f"ts:{disclosure_file}#*",
        kind="computed_access",
        detail="disclosure[name]",
        span=_span(caller_file, 25),
    )

    sym_disclosure_fork = Symbol(
        id=f"ts:{disclosure_file}#useDisclosure",
        kind="fn",
        name="useDisclosure",
        span=_span(disclosure_file, 10),
        signature="() => void",
        defaults=(),
        body_hash="sha256:d0",
        exports=("useDisclosure",),
    )
    sym_disclosure_head = Symbol(
        id=f"ts:{disclosure_file}#useDisclosure",
        kind="fn",
        name="useDisclosure",
        span=_span(disclosure_file, 10),
        signature="() => void",
        defaults=(),
        body_hash="sha256:d1",
        exports=("useDisclosure",),
    )
    sym_seo_fork = Symbol(
        id=f"ts:{unrelated_file}#Seo",
        kind="fn",
        name="Seo",
        span=_span(unrelated_file, 1),
        signature="() => null",
        defaults=(),
        body_hash="sha256:s0",
        exports=("Seo",),
    )
    sym_seo_head = Symbol(
        id=f"ts:{unrelated_file}#Seo",
        kind="fn",
        name="Seo",
        span=_span(unrelated_file, 1),
        signature="() => null",
        defaults=(),
        body_hash="sha256:s1",
        exports=("Seo",),
    )

    fork_graph = _graph(
        "fork0",
        {
            disclosure_file: FileFacts(
                disclosure_file, "df0", (sym_disclosure_fork,), (), (), (pre_existing_unc,)
            ),
            caller_file: FileFacts(caller_file, "cf0", (), (), (), ()),
            unrelated_file: FileFacts(unrelated_file, "sf0", (sym_seo_fork,), (), (), ()),
        },
    )
    head_a = _graph(
        "head-a",
        {
            disclosure_file: FileFacts(
                disclosure_file, "df1", (sym_disclosure_head,), (), (), (pre_existing_shifted,)
            ),
        },
    )
    head_d = _graph(
        "head-d",
        {
            caller_file: FileFacts(caller_file, "cf1", (), (), (), (new_unc,)),
        },
    )
    head_g = _graph(
        "head-g",
        {
            unrelated_file: FileFacts(unrelated_file, "sf1", (sym_seo_head,), (), (), ()),
        },
    )

    delta_a = compute_delta("work/a", fork_graph, head_a, [disclosure_file])
    # Pre-existing uncertainty at fork must NEVER appear in new_uncertainties
    assert delta_a.new_uncertainties == ()

    delta_d = compute_delta("work/d", fork_graph, head_d, [caller_file])
    assert delta_d.new_uncertainties == (new_unc,)

    delta_g = compute_delta("work/g", fork_graph, head_g, [unrelated_file])

    # A (edited use-disclosure.ts) + G (edited seo.tsx) -> clear (no pre-existing uncertainty leak)
    assert compare_deltas("work/a", delta_a, "work/g", delta_g) == []

    # D (new uncertainty scoped to use-disclosure.ts) + G (seo.tsx) -> clear (strictly scoped)
    assert compare_deltas("work/d", delta_d, "work/g", delta_g) == []

    # D + A (edited use-disclosure.ts) -> scoped uncertain interaction
    hits = compare_deltas("work/a", delta_a, "work/d", delta_d)
    assert len(hits) == 1
    assert hits[0].kind == "uncertain"
    assert "disclosure[name]" in hits[0].detail


def test_cross_language_route_and_wire_field_contract_collision() -> None:
    py_routes = "backend/app/api/routes/items.py"
    ts_client = "frontend/src/api/items.ts"
    route_owner = "route:GET:/api/v1/items"

    py_field_def = Contract(
        id="py-wf-1",
        kind="wire_field",
        owner_id=route_owner,
        key_parts=("description",),
        mode="define",
        span=_span(py_routes, 18),
        has_fallback=False,
    )
    py_route_def = Contract(
        id="py-rt-1",
        kind="route",
        owner_id="http:app",
        key_parts=("GET", "api", "v1", "items"),
        mode="define",
        span=_span(py_routes, 12),
        has_fallback=False,
    )

    ts_field_read = Contract(
        id="ts-wf-1",
        kind="wire_field",
        owner_id=route_owner,
        key_parts=("description",),
        mode="read",
        span=_span(ts_client, 22),
        has_fallback=False,
    )
    ts_field_read_safe = Contract(
        id="ts-wf-2",
        kind="wire_field",
        owner_id=route_owner,
        key_parts=("description",),
        mode="read",
        span=_span(ts_client, 25),
        has_fallback=True,
    )
    ts_route_read = Contract(
        id="ts-rt-1",
        kind="route",
        owner_id="http:app",
        key_parts=("GET", "api", "v1", "items"),
        mode="read",
        span=_span(ts_client, 10),
        has_fallback=False,
    )

    fork_graph = _graph(
        "fork0",
        {
            py_routes: FileFacts(py_routes, "py0", (), (), (py_field_def, py_route_def), ()),
            ts_client: FileFacts(ts_client, "ts0", (), (), (), ()),
        },
    )
    head_py_remove_field = _graph(
        "head-py1",
        {
            py_routes: FileFacts(py_routes, "py1", (), (), (py_route_def,), ()),
        },
    )
    head_py_remove_route = _graph(
        "head-py2",
        {
            py_routes: FileFacts(py_routes, "py2", (), (), (), ()),
        },
    )
    head_ts_unsafe = _graph(
        "head-ts1",
        {
            ts_client: FileFacts(ts_client, "ts1", (), (), (ts_field_read, ts_route_read), ()),
        },
    )
    head_ts_safe = _graph(
        "head-ts2",
        {
            ts_client: FileFacts(ts_client, "ts2", (), (), (ts_field_read_safe,), ()),
        },
    )

    delta_py_field = compute_delta("py/rm-field", fork_graph, head_py_remove_field, [py_routes])
    delta_py_route = compute_delta("py/rm-route", fork_graph, head_py_remove_route, [py_routes])
    delta_ts_unsafe = compute_delta("ts/use-field", fork_graph, head_ts_unsafe, [ts_client])
    delta_ts_safe = compute_delta("ts/safe-field", fork_graph, head_ts_safe, [ts_client])

    field_hits = compare_deltas("py/rm-field", delta_py_field, "ts/use-field", delta_ts_unsafe)
    assert len(field_hits) == 1
    assert field_hits[0].kind == "contract"
    assert "description" in field_hits[0].target

    # Fallback read stays clear
    assert compare_deltas("py/rm-field", delta_py_field, "ts/safe-field", delta_ts_safe) == []

    # Removing both route and wire_field collides on both contracts
    route_and_field_hits = compare_deltas(
        "py/rm-route", delta_py_route, "ts/use-field", delta_ts_unsafe
    )
    assert len(route_and_field_hits) == 2
    assert all(h.kind == "contract" for h in route_and_field_hits)


def test_symmetric_uncertain_dedup_and_wildcard_exact_contract() -> None:
    shared_file = "src/shared.ts"
    query_file = "src/q.ts"
    mut_file = "src/m.ts"
    qc_owner = "ts:src/qc.ts#client"

    unc_1 = Uncertainty(
        id="u1",
        scope_file=shared_file,
        scope_symbol=f"ts:{shared_file}#*",
        kind="computed_access",
        detail="a[k]",
        span=_span(shared_file, 10),
    )
    unc_2 = Uncertainty(
        id="u2",
        scope_file=shared_file,
        scope_symbol=f"ts:{shared_file}#*",
        kind="any_access",
        detail="b.dyn()",
        span=_span(shared_file, 20),
    )

    def_detail = Contract(
        id="c-def",
        kind="query_key",
        owner_id=qc_owner,
        key_parts=("discussions", "42"),
        mode="define",
        span=_span(query_file, 5),
        has_fallback=False,
    )
    inv_exact_wild = Contract(
        id="c-inv",
        kind="query_key",
        owner_id=qc_owner,
        key_parts=("discussions", "*"),
        mode="invalidate_exact",
        span=_span(mut_file, 9),
        has_fallback=False,
    )

    fork_graph = _graph(
        "fork0",
        {
            shared_file: FileFacts(shared_file, "s0", (), (), (), ()),
            query_file: FileFacts(query_file, "q0", (), (), (def_detail,), ()),
            mut_file: FileFacts(mut_file, "m0", (), (), (), ()),
        },
    )
    head_1 = _graph("h1", {shared_file: FileFacts(shared_file, "s1", (), (), (), (unc_1,))})
    head_2 = _graph("h2", {shared_file: FileFacts(shared_file, "s2", (), (), (), (unc_2,))})
    head_q = _graph("hq", {query_file: FileFacts(query_file, "q1", (), (), (), ())})
    head_m = _graph("hm", {mut_file: FileFacts(mut_file, "m1", (), (), (inv_exact_wild,), ())})

    d1 = compute_delta("mr-1", fork_graph, head_1, [shared_file])
    d2 = compute_delta("mr-2", fork_graph, head_2, [shared_file])
    forward = compare_deltas("mr-1", d1, "mr-2", d2)
    reverse = compare_deltas("mr-2", d2, "mr-1", d1)
    assert forward == reverse
    assert len(forward) == 1
    assert forward[0].kind == "uncertain"
    assert forward[0].left == "mr-1"
    assert forward[0].right == "mr-2"
    assert forward[0].left_spans == (_span(shared_file, 10),)
    assert forward[0].right_spans == (_span(shared_file, 20),)

    dq = compute_delta("mr-q", fork_graph, head_q, [query_file])
    dm = compute_delta("mr-m", fork_graph, head_m, [mut_file])
    hits = compare_deltas("mr-q", dq, "mr-m", dm)
    assert len(hits) == 1
    assert hits[0].kind == "contract"


def _http_route(key_parts: tuple[str, ...], mode: str, file: str, line: int) -> Contract:
    return Contract(
        id=f"rt-{mode}-{'-'.join(key_parts)}-{line}",
        kind="route",
        owner_id="http:app",
        key_parts=key_parts,
        mode=mode,  # type: ignore[arg-type]
        span=_span(file, line),
        has_fallback=False,
    )


def test_route_define_collides_with_segmentwise_wildcard_reads_only() -> None:
    server = "backend/app/api/routes/items.py"
    client = "frontend/src/shop.py"
    define = _http_route(("GET", "items", "*"), "define", server, 5)
    fork = _graph(
        "fork",
        {
            server: FileFacts(server, "s0", (), (), (define,), ()),
            client: FileFacts(client, "c0", (), (), (), ()),
        },
    )
    head_removed = _graph("rm", {server: FileFacts(server, "s1", (), (), (), ())})
    delta_removed = compute_delta("server/rm", fork, head_removed, [server])

    def hits_for(read: Contract) -> list:  # type: ignore[type-arg]
        head_client = _graph("cl", {client: FileFacts(client, "c1", (), (), (read,), ())})
        delta_client = compute_delta("client/read", fork, head_client, [client])
        return compare_deltas("client/read", delta_client, "server/rm", delta_removed)

    # Positive: a literal segment and a dynamic segment both match the `*` path parameter.
    hits = hits_for(_http_route(("GET", "items", "9"), "read", client, 3))
    assert [h.kind for h in hits] == ["contract"]
    assert hits_for(_http_route(("GET", "items", "*"), "read", client, 4))
    # Negative controls: a different method, a different path, or a different segment count stay clear.
    assert hits_for(_http_route(("POST", "items", "9"), "read", client, 5)) == []
    assert hits_for(_http_route(("GET", "users", "9"), "read", client, 6)) == []
    assert hits_for(_http_route(("GET", "items", "9", "extra"), "read", client, 7)) == []


def test_dynamic_route_read_uncertainty_meets_only_route_changes() -> None:
    server = "backend/app/api/routes/items.py"
    client = "frontend/src/shop.py"
    define = _http_route(("GET", "items", "*"), "define", server, 5)
    unc = Uncertainty(
        id="unc-route",
        scope_file=client,
        scope_symbol=None,
        kind="dynamic_route_read",
        detail="httpx.get(base + url)",
        span=_span(client, 3),
    )
    fork = _graph(
        "fork",
        {
            server: FileFacts(server, "s0", (), (), (define,), ()),
            client: FileFacts(client, "c0", (), (), (), ()),
        },
    )
    head_unc = _graph("unc", {client: FileFacts(client, "c1", (), (), (), (unc,))})
    head_route_removed = _graph("route", {server: FileFacts(server, "s1", (), (), (), ())})
    helper = Symbol(
        id=f"py:{client}#helper",
        kind="fn",
        name="helper",
        span=_span(client, 9),
        signature="() -> None",
        defaults=(),
        body_hash="sha256:helper-new",
        exports=(),
    )
    helper_old = Symbol(
        id=helper.id,
        kind="fn",
        name="helper",
        span=_span(client, 9),
        signature="() -> None",
        defaults=(),
        body_hash="sha256:helper-old",
        exports=(),
    )
    fork_helper = _graph(
        "fork",
        {
            server: FileFacts(server, "s0", (), (), (define,), ()),
            client: FileFacts(client, "c0", (helper_old,), (), (), ()),
        },
    )
    head_helper = _graph("helper", {client: FileFacts(client, "c2", (helper,), (), (), ())})

    d_unc = compute_delta("client/unc", fork, head_unc, [client])
    d_route = compute_delta("server/route", fork, head_route_removed, [server])
    d_helper = compute_delta("client/helper", fork_helper, head_helper, [client])

    # Positive: a branch that removes the route meets the uncertain read.
    meets = compare_deltas("client/unc", d_unc, "server/route", d_route)
    assert [h.kind for h in meets] == ["uncertain"]
    # Negative control: a change to the very file the uncertainty is scoped to, but no route change, stays clear.
    assert compare_deltas("client/unc", d_unc, "client/helper", d_helper) == []


def test_pre_existing_references_count_only_inside_symbols_b_changed() -> None:
    # A changes `fmt`'s body and `parse`'s interface. B edits one function of a caller file. Pre-existing calls in
    # B's untouched code (and at module level) were in the base, so A's own verification covers them: no
    # collision. A call B added collides (a hold). A pre-existing call B left unchanged inside a function it edited
    # is not proof (2026-12-17, policy: a hold must be certain; 3 of the replays' 9 false holds): it is an
    # `uncertain` meeting, so the pair goes to serialized verification instead of a hold.
    lib, app = "src/lib.ts", "src/app.ts"
    fmt_id, parse_id = f"ts:{lib}#fmt", f"ts:{lib}#parse"

    def sym(sym_id: str, file: str, sig: str, body: str) -> Symbol:
        name = sym_id.split("#", 1)[1]
        return Symbol(id=sym_id, kind="fn", name=name, span=_span(file), signature=sig, defaults=(),
                      body_hash=body, exports=(name,))

    def call(source: str, target: str, line: int) -> Reference:
        return Reference(source_id=f"ts:{app}#{source}", target_id=target, kind="call", span=_span(app, line),
                         explicit_args=(), defaulted_args=(), confidence="exact", scope=app, detail=f"{target}()")

    lib0 = (sym(fmt_id, lib, "() => string", "b0"), sym(parse_id, lib, "(s: string) => number", "p0"))
    lib1 = (sym(fmt_id, lib, "() => string", "b1"), sym(parse_id, lib, "(s: string, r: number) => number", "p0"))
    untouched = sym(f"ts:{app}#untouched", app, "() => void", "u0")
    app_syms0 = (untouched, sym(f"ts:{app}#edited", app, "() => void", "e0"))
    app_syms1 = (untouched, sym(f"ts:{app}#edited", app, "() => void", "e1"))
    old_refs = (call("untouched", fmt_id, 3), call("untouched", parse_id, 4), call("<module>", parse_id, 9))
    fork = _graph("f0", {lib: FileFacts(lib, "l0", lib0, (), (), ()),
                         app: FileFacts(app, "a0", app_syms0, old_refs, (), ())})
    head_a = _graph("ha", {lib: FileFacts(lib, "l1", lib1, (), (), ())})
    delta_a = compute_delta("work/a", fork, head_a, [lib])

    def b_with(extra: tuple[Reference, ...]) -> list[str]:
        head_b = _graph("hb", {app: FileFacts(app, "a1", app_syms1, old_refs + extra, (), ())})
        delta_b = compute_delta("work/b", fork, head_b, [app])
        return sorted(f"{h.kind}:{h.target}" for h in compare_deltas("work/a", delta_a, "work/b", delta_b))

    # Only untouched pre-existing calls: clear (these were false holds before).
    assert b_with(()) == []
    # B changed `edited`, which (pre-existing in head too) calls both, unchanged: uncertain, not a hold.
    edited_old = (call("edited", fmt_id, 6), call("edited", parse_id, 7))
    fork_e = _graph("f0", {lib: FileFacts(lib, "l0", lib0, (), (), ()),
                           app: FileFacts(app, "a0", app_syms0, old_refs + edited_old, (), ())})
    delta_a_e = compute_delta("work/a", fork_e, head_a, [lib])
    head_b_e = _graph("hb", {app: FileFacts(app, "a1", app_syms1, old_refs + edited_old, (), ())})
    hits = compare_deltas("work/a", delta_a_e, "work/b", compute_delta("work/b", fork_e, head_b_e, [app]))
    assert sorted(f"{h.kind}:{h.target}" for h in hits) == [f"uncertain:{fmt_id}", f"uncertain:{parse_id}"]
    assert all("unchanged reference" in h.detail for h in hits), [h.detail for h in hits]
    # A call B added collides wherever it is.
    assert b_with((call("<module>", parse_id, 12),)) == [f"interface:{parse_id}"]
    # A pre-existing call in an object-literal method (`api.get`, not itself a symbol) belongs to `api`: when B
    # changed `api`, it meets A's change, unchanged, so uncertain.
    api_old = sym(f"ts:{app}#api", app, "{ get(): void }", "g0")
    api_new = sym(f"ts:{app}#api", app, "{ get(): void }", "g1")
    in_method = (call("api.get", parse_id, 14),)
    fork_m = _graph("f0", {lib: FileFacts(lib, "l0", lib0, (), (), ()),
                           app: FileFacts(app, "a0", (*app_syms0, api_old), in_method, (), ())})
    head_b_m = _graph("hb", {app: FileFacts(app, "a1", (*app_syms0, api_new), in_method, (), ())})
    hits = compare_deltas("work/a", compute_delta("work/a", fork_m, head_a, [lib]), "work/b",
                          compute_delta("work/b", fork_m, head_b_m, [app]))
    assert [f"{h.kind}:{h.target}" for h in hits] == [f"uncertain:{parse_id}"]


def test_a_default_change_holds_only_on_a_call_b_added_and_is_uncertain_on_one_b_left_unchanged() -> None:
    # The replays' false hold (TS Run A2 seq 11): main gave `formatDate` a new default; T12 edited other lines of a
    # component whose `formatDate(x)` call it left alone. Proof needs a call B added or changed.
    lib, app = "src/format.ts", "src/view.tsx"
    fmt_id = f"ts:{lib}#formatDate"

    def fmt(defaults: tuple[tuple[str, str], ...], sig: str) -> Symbol:
        return Symbol(id=fmt_id, kind="fn", name="formatDate", span=_span(lib), signature=sig, defaults=defaults,
                      body_hash="sha256:f", exports=("formatDate",))

    def view(body: str) -> Symbol:
        return Symbol(id=f"ts:{app}#View", kind="fn", name="View", span=_span(app), signature="() => Element",
                      defaults=(), body_hash=body, exports=("View",))

    def call(line: int, source: str = "View") -> Reference:
        return Reference(source_id=f"ts:{app}#{source}", target_id=fmt_id, kind="call", span=_span(app, line),
                         explicit_args=("date",), defaulted_args=("withTime",), confidence="exact", scope=app,
                         detail="formatDate(d)", arity=1)

    lib0 = FileFacts(lib, "l0", (fmt((("withTime", "true"),), "(date, o?) => string"),), (), (), ())
    lib1 = FileFacts(lib, "l1", (fmt((("withTime", "false"),), "(date, o?) => string"),), (), (), ())
    fork = _graph("f0", {lib: lib0, app: FileFacts(app, "a0", (view("v0"),), (call(28),), (), ())})
    delta_a = compute_delta("main", fork, _graph("ha", {lib: lib1}), [lib])

    def hits(head_app: FileFacts) -> list[str]:
        delta_b = compute_delta("work/b", fork, _graph("hb", {app: head_app}), [app])
        return sorted(f"{h.kind}:{h.target}" for h in compare_deltas("main", delta_a, "work/b", delta_b))

    # B edits View but leaves the call alone: uncertain (serialized verification), not a default hold.
    assert hits(FileFacts(app, "a1", (view("v1"),), (call(28),), (), ())) == [f"uncertain:{fmt_id}"]
    # B adds a second call relying on the default: a default hold.
    assert hits(FileFacts(app, "a1", (view("v1"),), (call(28), call(40)), (), ())) == [f"default:{fmt_id}"]
    # B leaves View alone: clear.
    assert hits(FileFacts(app, "a1", (view("v0"),), (call(28),), (), ())) == []


def test_an_identical_call_on_a_line_b_changed_is_proof_and_off_it_is_uncertain() -> None:
    # `var Y = svc.Score(2)` -> `var Y = svc.Score(2) + 1`: the call is identical, but B edited its line, so it is B's
    # change (a hold); with the call's line untouched, only Y's other lines edited, it meets as uncertain.
    lib, app = "svc/svc.go", "app/use.go"
    score_id = f"go:{lib}#Score"
    score0 = Symbol(id=score_id, kind="fn", name="Score", span=_span(lib), signature="func(int) int", defaults=(),
                    body_hash="sha256:s0", exports=("Score",))
    score1 = replace(score0, body_hash="sha256:s1")
    y0 = Symbol(id=f"go:{app}#Y", kind="var", name="Y", span=_span(app, 5), signature="int", defaults=(),
                body_hash="sha256:y0", exports=("Y",))
    y1 = replace(y0, body_hash="sha256:y1")
    call = Reference(source_id=y0.id, target_id=score_id, kind="call", span=_span(app, 5), explicit_args=(),
                     defaulted_args=(), confidence="exact", scope=app, detail="svc.Score(2)", arity=1)
    fork = _graph("f0", {lib: FileFacts(lib, "l0", (score0,), (), (), ()),
                         app: FileFacts(app, "a0", (y0,), (call,), (), ())})
    delta_a = compute_delta("work/a", fork, _graph("ha", {lib: FileFacts(lib, "l1", (score1,), (), (), ())}), [lib])
    head_b = _graph("hb", {app: FileFacts(app, "a1", (y1,), (call,), (), ())})

    def kinds(lines: dict[str, frozenset[int]] | None) -> list[str]:
        delta_b = compute_delta("work/b", fork, head_b, [app], changed_lines=lines)
        return sorted(f"{h.kind}:{h.target}" for h in compare_deltas("work/a", delta_a, "work/b", delta_b))

    assert kinds({app: frozenset({5})}) == [f"behaviour:{score_id}"]
    assert kinds({app: frozenset({6})}) == [f"uncertain:{score_id}"]
    assert kinds(None) == [f"uncertain:{score_id}"]  # no line facts: the call is unchanged, so not proof


def _t_fixture() -> tuple[str, str, str, Symbol, Symbol]:
    lib, app = "src/lib.py", "src/app.py"
    t_id = f"py:{lib}#T"
    t0 = Symbol(id=t_id, kind="fn", name="T", span=_span(lib), signature="(p=1, q=1)",
                defaults=(("p", "1"), ("q", "1")),
                body_hash="sha256:t0", exports=("T",), positional=("p", "q"))
    return lib, app, t_id, t0, replace(t0, defaults=(("p", "2"), ("q", "2")), body_hash="sha256:t1")


def _call_t(app: str, t_id: str, line: int, explicit: tuple[str, ...], source: str = "helper") -> Reference:
    defaulted = tuple(p for p in ("p", "q") if p not in explicit)
    return Reference(source_id=f"py:{app}#{source}", target_id=t_id, kind="call", span=_span(app, line),
                     explicit_args=explicit, defaulted_args=defaulted, confidence="exact", scope=app,
                     detail=f"T({', '.join(explicit)})", arity=None)  # keyword arguments only


def _helper(app: str, body: str) -> Symbol:
    return Symbol(id=f"py:{app}#helper", kind="fn", name="helper", span=_span(app), signature="()", defaults=(),
                  body_hash=body, exports=("helper",))


def test_an_edited_line_is_proof_only_inside_a_symbol_the_branch_changed() -> None:
    # Review B1: B appends a comment to `x = T()` (or moves `helper`), so the line is in its diff, but `helper`'s
    # body hash ignores comments and position: `helper` is unchanged, so its call is not B's change.
    lib, app, t_id, t0, t1 = _t_fixture()
    call = _call_t(app, t_id, 5, ())
    fork = _graph("f0", {lib: FileFacts(lib, "l0", (t0,), (), (), ()),
                         app: FileFacts(app, "a0", (_helper(app, "h0"),), (call,), (), ())})
    delta_a = compute_delta("work/a", fork, _graph("ha", {lib: FileFacts(lib, "l1", (t1,), (), (), ())}), [lib])
    head_b = _graph("hb", {app: FileFacts(app, "a1", (_helper(app, "h0"),), (call,), (), ())})
    delta_b = compute_delta("work/b", fork, head_b, [app], changed_lines={app: frozenset({5})})
    assert compare_deltas("work/a", delta_a, "work/b", delta_b) == []


def test_an_uncertain_default_meeting_does_not_hide_a_behaviour_meeting() -> None:
    # Review N1: A changes T's defaults and body. B adds `T(p, q)` (passes both: relies on no default) and keeps an
    # unchanged `T()` in the function it edited. The default meeting is only uncertain; B's added call to a function
    # whose body A changed still meets as behaviour (serialized, not proof since policy (b) 2026-12-17).
    lib, app, t_id, t0, t1 = _t_fixture()
    old = _call_t(app, t_id, 5, ())
    fork = _graph("f0", {lib: FileFacts(lib, "l0", (t0,), (), (), ()),
                         app: FileFacts(app, "a0", (_helper(app, "h0"),), (old,), (), ())})
    delta_a = compute_delta("work/a", fork, _graph("ha", {lib: FileFacts(lib, "l1", (t1,), (), (), ())}), [lib])
    head_b = _graph("hb", {app: FileFacts(app, "a1", (_helper(app, "h1"),), (old, _call_t(app, t_id, 9, ("p", "q"))),
                                          (), ())})
    hits = compare_deltas("work/a", delta_a, "work/b", compute_delta("work/b", fork, head_b, [app]))
    assert sorted(f"{h.kind}:{h.target}" for h in hits) == [f"behaviour:{t_id}", f"uncertain:{t_id}"]


def test_a_proven_default_hold_names_only_what_the_branch_s_own_calls_rely_on() -> None:
    # Review N2: B's added `T(q)` relies on p; B's unchanged `T(p)` relies on q. The hold (and its ticket) names p only.
    lib, app, t_id, t0, t1 = _t_fixture()
    old = _call_t(app, t_id, 5, ("p",))
    fork = _graph("f0", {lib: FileFacts(lib, "l0", (t0,), (), (), ()),
                         app: FileFacts(app, "a0", (_helper(app, "h0"),), (old,), (), ())})
    delta_a = compute_delta("work/a", fork, _graph("ha", {lib: FileFacts(lib, "l1", (t1,), (), (), ())}), [lib])
    head_b = _graph("hb", {app: FileFacts(app, "a1", (_helper(app, "h1"),), (old, _call_t(app, t_id, 9, ("q",))),
                                          (), ())})
    hits = [h for h in compare_deltas("work/a", delta_a, "work/b", compute_delta("work/b", fork, head_b, [app]))
            if h.kind == "default"]
    assert [h.detail for h in hits] == [f"default changed for p on {t_id}"]
    assert [s.line for s in hits[0].right_spans] == [9]


def test_a_required_field_meets_an_unchanged_construction_as_uncertain() -> None:
    # Rule 2b's uncertain path: A adds a required field to a model; B's unchanged `Item()` construction sits in a
    # function B edited: uncertain, not a hold; an added construction lacking it holds.
    lib, app = "src/models.py", "src/app.py"
    item_id = f"py:{lib}#Item"
    item0 = Symbol(id=item_id, kind="class", name="Item", span=_span(lib), signature="class Item", defaults=(),
                   body_hash="sha256:i0", exports=("Item",))
    item1 = replace(item0, defaults=(("sku", ""),), body_hash="sha256:i1")

    def build(line: int) -> Reference:
        return Reference(source_id=f"py:{app}#helper", target_id=item_id, kind="call", span=_span(app, line),
                         explicit_args=("name",), defaulted_args=(), confidence="exact", scope=app,
                         detail="Item(name=n)", arity=0)

    fork = _graph("f0", {lib: FileFacts(lib, "l0", (item0,), (), (), ()),
                         app: FileFacts(app, "a0", (_helper(app, "h0"),), (build(5),), (), ())})
    delta_a = compute_delta("work/a", fork, _graph("ha", {lib: FileFacts(lib, "l1", (item1,), (), (), ())}), [lib])

    def kinds(refs: tuple[Reference, ...]) -> list[str]:
        head_b = _graph("hb", {app: FileFacts(app, "a1", (_helper(app, "h1"),), refs, (), ())})
        hits = compare_deltas("work/a", delta_a, "work/b", compute_delta("work/b", fork, head_b, [app]))
        return sorted(f"{h.kind}:{h.target}" for h in hits)

    assert kinds((build(5),)) == [f"uncertain:{item_id}"]
    # (A also changed the class body: B's added construction meets that as behaviour too, as before this rule)
    assert kinds((build(5), replace(build(9), detail="Item(name=m)"))) == [
        f"behaviour:{item_id}", f"interface:{item_id}"]


def test_a_define_that_vanishes_from_a_file_the_branch_made_unreadable_is_uncertain_not_a_hold() -> None:
    """R6/R13b (2026-12-18): when A's own change makes a file's defines of one kind unreadable (a new scoped uncertainty
    there that says so: an unread route path or router, an unread serde flatten, a file that no longer parses), the
    defines of that kind that vanish from it may still exist, so a matching consumer B added meets as `uncertain`
    (serialized verification), never a certain `contract` hold. A removal from a file A left readable still holds."""
    server = "src/routes.rs"
    other = "src/admin.rs"
    client = "web/src/items.ts"
    define = _http_route(("GET", "items", "*"), "define", server, 5)
    admin_define = _http_route(("GET", "admin"), "define", other, 2)
    fork = _graph(
        "fork",
        {
            server: FileFacts(server, "s0", (), (), (define,), ()),
            other: FileFacts(other, "o0", (), (), (admin_define,), ()),
            client: FileFacts(client, "c0", (), (), (), ()),
        },
    )
    opaque = Uncertainty(
        id="unc-path",
        scope_file=server,
        scope_symbol=None,
        kind="unresolved_route_path",
        detail="route path built at runtime",
        span=_span(server, 5),
    )
    read = _http_route(("GET", "items", "9"), "read", client, 3)
    admin_read = _http_route(("GET", "admin"), "read", client, 4)
    head_client = _graph("cl", {client: FileFacts(client, "c1", (), (), (read, admin_read), ())})
    d_client = compute_delta("client/read", fork, head_client, [client])

    # The path became non-literal: the old define vanishes, and A's head says the file no longer reads.
    head_opaque = _graph("op", {server: FileFacts(server, "s1", (), (), (), (opaque,))})
    d_opaque = compute_delta("server/opaque", fork, head_opaque, [server])
    hits = compare_deltas("client/read", d_client, "server/opaque", d_opaque)
    assert [h.kind for h in hits] == ["uncertain"]
    assert "unreadable" in hits[0].detail and "unresolved_route_path" in hits[0].detail

    # Positive control: the route really removed, file still readable -> a certain contract hold.
    head_removed = _graph("rm", {server: FileFacts(server, "s2", (), (), (), ())})
    d_removed = compute_delta("server/rm", fork, head_removed, [server])
    assert [h.kind for h in compare_deltas("client/read", d_client, "server/rm", d_removed)] == ["contract"]

    # Scoped: A made routes.rs unreadable but removed the admin route from admin.rs, which still reads -> that holds.
    head_both = _graph(
        "both",
        {server: FileFacts(server, "s1", (), (), (), (opaque,)), other: FileFacts(other, "o1", (), (), (), ())},
    )
    d_both = compute_delta("server/both", fork, head_both, [server, other])
    kinds = sorted(h.kind for h in compare_deltas("client/read", d_client, "server/both", d_both))
    assert kinds == ["contract", "uncertain"]

    # Scoped by kind: an uncertainty that says nothing about reading routes (a value read through `any`), or one about
    # another contract kind (an unread serde flatten is about wire fields), leaves the route removal a certain hold.
    for unrelated_kind in ("any_access", "unresolved_serde_flatten"):
        unrelated = replace(opaque, id=f"unc-{unrelated_kind}", kind=unrelated_kind)
        head_unrelated = _graph("un", {server: FileFacts(server, "s3", (), (), (), (unrelated,))})
        d_unrelated = compute_delta("server/unrelated", fork, head_unrelated, [server])
        assert [h.kind for h in compare_deltas("client/read", d_client, "server/unrelated", d_unrelated)] == [
            "contract"
        ], unrelated_kind
    # A file that no longer parses (Python `syntax_error`, Go `go_unloaded_file`) hides every define in it. TS/Go
    # `unresolved_syntax` is one unresolved call in a file that still reads: the removal stays a hold.
    for kind, expected in (("syntax_error", "uncertain"), ("go_unloaded_file", "uncertain"),
                           ("unresolved_syntax", "contract")):
        broken = replace(opaque, id=f"unc-{kind}", kind=kind)
        head_broken = _graph("br", {server: FileFacts(server, "s4", (), (), (), (broken,))})
        d_broken = compute_delta("server/broken", fork, head_broken, [server])
        assert [h.kind for h in compare_deltas("client/read", d_client, "server/broken", d_broken)] == [expected], kind

    # Baseline: an uncertainty already in routes.rs at the fork is not A's doing, so A's removal still holds.
    fork_opaque = _graph(
        "fork2",
        {
            server: FileFacts(server, "s0", (), (), (define,), (opaque,)),
            client: FileFacts(client, "c0", (), (), (), ()),
        },
    )
    d_client2 = compute_delta("client/read", fork_opaque, head_client, [client])
    d_rm2 = compute_delta("server/rm", fork_opaque, head_opaque, [server])
    assert [h.kind for h in compare_deltas("client/read", d_client2, "server/rm", d_rm2)] == ["contract"]


def test_a_dark_mount_in_another_file_hides_the_mounted_route_defines() -> None:
    """Review B2 (2026-12-18): a route define copied along a mount chain keeps the route file's span, but the copy in
    the mounting file vanishes when A makes the mount path unreadable there (the uncertainty is in the mounting file).
    The rule keys on the facts file the define vanished from, not on its span. Same target, two removals, one of them
    hidden: the target is uncertain, never a certain hold (review N3)."""
    app, items, client = "src/app.ts", "src/routes/items.ts", "web/src/items.ts"
    in_items = _http_route(("GET", "items", "*"), "define", items, 5)
    fork = _graph(
        "fork",
        {
            app: FileFacts(app, "a0", (), (), (in_items,), ()),  # the mount-chain copy: span in items.ts
            items: FileFacts(items, "i0", (), (), (in_items,), ()),
            client: FileFacts(client, "c0", (), (), (), ()),
        },
    )
    read = _http_route(("GET", "items", "9"), "read", client, 3)
    d_client = compute_delta("client/read", fork, _graph("cl", {client: FileFacts(client, "c1", (), (), (read,), ())}),
                             [client])
    dark = Uncertainty(id="unc-mount", scope_file=app, scope_symbol=None, kind="unresolved_mount_path",
                       detail="app.use(prefix(), router)", span=_span(app, 9))
    head_dark = _graph("dk", {app: FileFacts(app, "a1", (), (), (), (dark,))})
    d_dark = compute_delta("server/dark", fork, head_dark, [app])
    assert [h.kind for h in compare_deltas("client/read", d_client, "server/dark", d_dark)] == ["uncertain"]

    # Control: the mount stays readable and the route file drops the route -> both copies vanish -> a certain hold.
    head_gone = _graph(
        "gone", {app: FileFacts(app, "a2", (), (), (), ()), items: FileFacts(items, "i2", (), (), (), ())}
    )
    d_gone = compute_delta("server/gone", fork, head_gone, [app, items])
    assert [h.kind for h in compare_deltas("client/read", d_client, "server/gone", d_gone)] == ["contract"]

    # Mixed: the route file drops it too, but the mount file went dark, so the copy there may still serve it.
    head_mixed = _graph(
        "mx", {app: FileFacts(app, "a1", (), (), (), (dark,)), items: FileFacts(items, "i2", (), (), (), ())}
    )
    d_mixed = compute_delta("server/mixed", fork, head_mixed, [app, items])
    assert [h.kind for h in compare_deltas("client/read", d_client, "server/mixed", d_mixed)] == ["uncertain"]
