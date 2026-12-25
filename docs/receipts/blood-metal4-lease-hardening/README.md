# Blood-Inspired Metal 4 Lease Hardening (Separate Branch)

- **Branch:** `sync/upstream-blood-hardening` on `bahira/TensorFold`
- **Upstream Base:** `ashhart/TensorFold:main` at `ac3dbd9b2` (2026-12-25)
- **Preserved Branches:** `bahira/TensorFold:main` (`28e5c707`) and `backup-pre-resync` (`cde8ac29`) are untouched.

## Added Verification Suites (Integrated into TensorFold Native Frameworks)

1. **`zig/src/core/model_check/metal4_lease_model_test.zig`** (wired into `zig/src/core/model_check/root.zig`)
   - Exhaustive BFS model check over generational out-of-order GPU leases `(epoch, gen, serial)` + Metal 4 `stage_error` latch / epoch recovery (inspired by Blood `pkg/gpu/lease.blood`).
   - Verifies `.guarded` is sound (`depth_cut == 0`, deadlock-free).
   - Verifies mutant `.match_serial_only` is caught with shortest replayable witness (`stale_callback_corrupted_live_lease`).
   - Verifies mutant `.reclaim_while_poisoned` is caught with shortest replayable witness (`reclaimed_while_stage_poisoned`).
   - Verifies `LeaseTracker` hot path performs **0 heap allocations** under `std.testing.failing_allocator` (inspired by Blood `@budget(max_heap_allocs: 0)`).

2. **`zig/src/core/prop/metal4_lease_prop_test.zig`** (wired into `zig/src/core/prop/root.zig`)
   - 256 seeded SplitMix64 out-of-order campaigns × 64 random events under `std.testing.failing_allocator` (zero heap allocations, exact slot conservation, prior-epoch/prior-gen stale fence rejection, stage-error reclaim refusal).
   - Deterministic `prop.shrinkSlice` proof reducing a 40-action trace with a planted serial-only stale-epoch bug to the exact 4-step minimal replayable witness `{ 1, 2, 3, 4 }`.
