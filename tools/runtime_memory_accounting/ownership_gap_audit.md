# Runtime GPU Memory Commitment and Ownership Audit

Date: 2026-12-08

## Decision

Do not implement the broad item 5 proposal as written. Current `main` and
active upstream work already cover most of its safety mechanism and lifecycle
ownership. A materially distinct follow-up would be a report-only view over
existing mechanisms, not a new ledger or allocator.

Non-duplicate confidence: **0.82**. Confidence that a broad implementation
would be rejected as duplicate or over-broad: **0.78**.

## Assumptions

1. A commitment is useful for KV sizing only when it is known before KV
   capacity is finalized, or when it can reduce an extensible KV allocation
   before the committed allocation occurs.
2. Shared scratch is committed at the maximum simultaneous byte requirement,
   not the sum of every caller's request.
3. Allocator observations cannot perfectly identify owners because CUDA driver
   allocations, external libraries, caching, and fragmentation are not all
   attributable to a Python subsystem.
4. Report-only diagnostics may tolerate an explicit `unreconciled` category;
   capacity enforcement may not silently treat an unexplained delta as safe.
5. The initial scope is CUDA/ROCm worker device memory. Host memory, TPU, and
   remote connector storage are separate budgets.
6. No GPU result is claimed in this audit. GPU execution remains prohibited
   until the user gives explicit authorization.

## First-principles model

For a worker at lifecycle boundary `t`:

```text
observed_process_bytes(t)
  = declared_resident_commitments(t)
  + allocator_or_driver_overhead(t)
  + unreconciled_bytes(t)
```

A safe capacity decision needs a bound on allocations that occur after the
decision:

```text
safe_kv_bytes
  <= physical_free_bytes
   - post_decision_persistent_commitments
   - transient_headroom
   - safety_margin
```

Naming an allocation without bounding its bytes does not make capacity safe.
Measuring the process without naming subsystems fixes co-tenant attribution but
does not explain growth. The useful design is therefore the composition of:

- pre-allocation commitments for capacity;
- existing workspace and allocator-pool ownership for attribution;
- process/device observations for reconciliation.

## What current `main` already provides

### Bounded workspace allocation

`vllm/v1/worker/workspace.py` has one `WorkspaceManager` for shared scratch and
keyed persistent resources. It allocates per `(ubatch, lane)`, records fixed
persistent resources by key, and locks after warmup. Once locked, a larger
scratch request or a new persistent resource raises instead of growing device
memory. This is stronger than report-only enforcement for participating
consumers.

The byte commitment for shared scratch is already implicit in the allocated
slot sizes. It is a maximum per slot, not a sum by caller. Persistent resources
have stable keys and manager lifetime, but the manager has no public report of
their byte sizes or semantic owners.

### Profiling-time reservation

Attention implementations expose `reserve_workspace()`, called during the
memory profile path. Other model and kernel paths call
`WorkspaceManager.get_simultaneous()` or `get_persistent*()` during warmup.
This makes their allocations visible before KV sizing and compatible with the
workspace lock.

### Lifecycle ownership tags

The sleep-mode allocator already groups allocations with tags including
`weights`, `runtime`, `workspace`, and `kv_cache`. Worker construction occurs
inside the `runtime` pool, model loading inside `weights`, and shared scratch
inside `workspace`. Sleep/wake logic applies different lifecycle policy to the
tags.

This is real ownership and lifecycle handling, although it is allocator-pool
level rather than a general commitment report.

### Existing memory observations

`MemorySnapshot` and `memory_profiling()` observe device free memory, PyTorch
allocation state, peak activation memory, and non-PyTorch growth. PR #55828
adds current-process device memory and uses it for profiling, CUDA graph, and
extensible-KV calculations when NVML can supply it.

### Existing work directly covering omissions

- Issue #59055 and merged PRs #59156, #59158, and #59160 attribute and manage
  workspace, runtime, and CUDA graph memory over sleep/wake.
- PR #59367 bounds and profiles sparse-indexer DCP merge scratch through the
  workspace manager.
- PR #71982 moves a persistent QSA workspace into the manager and ensures it
  is allocated during profiling.
- PR #48179 pre-sizes shared MoE scratch before workspace lock.
- PR #55828 supplies process-scoped observation rather than device-wide
  co-tenant attribution.

These artifacts use different terminology from "commitment" and "ownership",
so exact-title searches are insufficient for the mandatory duplicate audit.

## Residual gaps

### Proven by code inspection

1. There is no public, structured report of workspace scratch capacity by
   ubatch/lane.
2. There is no structured report of persistent workspace keys, sizes, or
   resource types.
3. Workspace calls do not carry explicit semantic category, owner, or intended
   lifecycle metadata. Call-site provenance appears only in debug/error stack
   inspection.
4. Allocator pool tags are lifecycle controls, but there is no stable API that
   reports observed resident bytes by tag alongside process/device totals.
5. There is no generic reconciliation object that reports
   `observed - declared - known_overhead` at lifecycle boundaries.

### Capacity gaps already documented on `main`

The optimization guide identifies allocations that can occur after KV sizing,
including weight-transfer communicators/receive buffers and some KV connector
buffers. These are more important to capacity safety than adding labels to
already-locked workspace allocations.

They cannot be solved by a workspace-only report. A future commitment contract
must let those owners declare a bounded post-sizing reservation or allocate
from a budget that can reclaim extensible KV memory.

### Not yet proven

1. That a generic report would have prevented a production failure better than
   the existing workspace lock and targeted pre-reservation fixes.
2. That allocator-tag resident bytes can be measured portably on every
   supported platform.
3. That process observations have a stable error bound across NVML, MIG,
   containers, ROCm, unified memory, external libraries, and graph pools.
4. That first-request, cancellation, and reconfiguration snapshots justify
   always-on runtime overhead.

## Recommended scope

### Phase 0: coordinate before runtime changes

Post a concise design question to the owners of #59055 and #55828. Explain
that the proposed follow-up is a read-only report over existing workspace and
allocator-tag mechanisms, and ask whether it belongs in either active effort.
Do not open a placeholder issue or PR.

### Phase 1: workspace snapshot, CPU-testable

Add a read-only snapshot API to `WorkspaceManager` that reports only facts it
already owns:

- locked state;
- scratch bytes per ubatch/lane;
- total scratch bytes;
- persistent resource key, type, and tensor storage bytes when measurable;
- an explicit count of resources whose size is not measurable.

The snapshot must not inspect CUDA tensors on the host, synchronize the device,
or alter allocation. It should use stored shapes/sizes or ordinary Python
metadata. Avoid semantic owner fields until two real consumers demonstrate a
stable vocabulary.

### Phase 2: two real consumers

Use two existing omission fixes only if their owners agree:

1. one shared scratch reservation, such as sparse-indexer merge scratch;
2. one keyed persistent resource, such as the QSA PrimTS workspace.

The report should show that shared scratch is a maximum commitment while the
persistent resource is additive. Do not sum every scratch caller.

### Phase 3: boundary reconciliation

At explicit diagnostic boundaries, combine:

- workspace snapshot;
- allocator-tag resident bytes where the allocator supports it;
- process memory from #55828 when available;
- device-wide memory as a physical-cap check.

Emit `unreconciled_bytes` with observation source and known limitations. Start
at startup boundaries only: after profiling, after real graph capture, and
after backend initialization. First-request, cancellation, sleep/wake, and
reconfiguration probes should be opt-in until their diagnostic value and cost
are measured.

### Phase 4: post-sizing commitments

Only after the report identifies a real post-sizing owner should a capacity
contract be added. The owner must declare maximum bytes and allocation phase.
For extensible KV, the reservation should reduce or lend from KV capacity
before allocation. For fixed KV, an undeclared late commitment must not be
presented as safe merely because it is reported.

## Strategy scores

<!-- markdownlint-disable MD013 -->

| Strategy | Score | Reason |
| --- | ---: | --- |
| Implement the original broad ledger now | 3/10 | Duplicates current manager, allocator tags, #59055, and targeted reservation PRs |
| Add semantic metadata to every workspace call | 4/10 | Large churn; shared scratch ownership is not additive and value is unproven |
| Add a read-only workspace snapshot after coordination | 8/10 | Reuses existing truth, CPU-testable, no execution-path synchronization |
| Reconcile workspace, pool tags, and process observations | 7/10 | Valuable diagnostics, but portability and error bounds require evidence |
| Start with late weight-transfer/connector commitments | 8/10 | Directly addresses documented post-KV capacity risk; needs owner-specific design |
| Open a placeholder issue or draft PR now | 1/10 | Violates no-busywork and human-accountability expectations |
| Comment on #59055 and #55828 with this narrowed delta | 9/10 | Coordinates with active owners and exposes overlap before code |

<!-- markdownlint-enable MD013 -->

## Validation status

- Static inspection: complete against current branch `main` lineage and PR
  #55828 fetched at `11b33b0ad6f8263c6a7ad24ff9148815d412b615`.
- Live duplicate audit: complete on 2026-12-08 for open issues and PRs using
  terminology and code-path searches.
- Existing CPU unit test attempt: blocked because the dedicated worktree has no
  test environment and the repository `.venv` lacks required packages
  (`huggingface_hub`, then `pydantic`). No passing test is claimed.
- Checkpointed GitHub image build: still compiling CUDA extensions; build
  dependencies completed successfully. This is a CPU-hosted build and has not
  allocated a Modal GPU.
- GPU validation: not run; explicit authorization is still required.

## Stop condition

Do not implement or publish a PR until an active owner confirms the narrowed
scope is not part of #59055, #55828, or one of the targeted workspace PRs. If
the maintainers prefer targeted reservation fixes, close this line of work and
use the existing harness only for validating a specific, demonstrated gap.
