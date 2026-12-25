//! Generational out-of-order GPU lease tracker model check and zero-alloc hot-path proof.
const std = @import("std");
const mc = @import("root.zig");

const SlotPhase = enum { free, active, retired_pending, reclaimable };
const num_slots = 2;
const max_epoch: u2 = 2;
const max_serial: u2 = 2;

const Fence = struct {
    epoch: u2 = 0,
    gen: u2 = 0,
    serial: u2 = 0,

    fn eql(a: Fence, b: Fence) bool {
        return a.epoch == b.epoch and a.gen == b.gen and a.serial == b.serial;
    }
};

const Slot = struct {
    phase: SlotPhase = .free,
    gen: u2 = 0,
    fence: Fence = .{},
    live_owner: bool = false,
};

const Variant = enum {
    guarded,
    /// Stale completion checks only serial, ignoring epoch and generation.
    match_serial_only,
    /// Reclaims a slot while a stage error latch is active.
    reclaim_while_poisoned,
};

const Kind = enum {
    acquire,
    retire,
    complete_fence,
    stale_callback,
    stage_fail,
    recover_epoch,
    reclaim,
};

const Move = struct {
    kind: Kind,
    slot: u1,

    pub fn format(a: Move, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{s} slot={d}", .{ @tagName(a.kind), a.slot });
    }
};

const LeaseState = struct {
    epoch: u2 = 0,
    epoch_serial: u2 = 0,
    stage_error: bool = false,
    slots: [num_slots]Slot = @splat(.{}),
    stale_fence: ?Fence = null,
    stale_corrupted: bool = false,
    early_reclaim: bool = false,
};

fn allFree(s: LeaseState) bool {
    for (s.slots) |slot| {
        if (slot.phase != .free) return false;
    }
    return true;
}

fn anyActive(s: LeaseState) bool {
    for (s.slots) |slot| {
        if (slot.phase == .active) return true;
    }
    return false;
}

fn LeaseModel(comptime variant: Variant) type {
    return struct {
        pub const State = LeaseState;
        pub const Action = Move;

        pub fn next(s: State, out: *mc.Successors(State, Move)) !void {
            for (std.enums.values(Kind)) |kind| {
                switch (kind) {
                    .stage_fail, .recover_epoch => {
                        if (step(s, kind, 0)) |t| try out.emit(.{ .kind = kind, .slot = 0 }, t);
                    },
                    else => for (0..num_slots) |i| {
                        const idx: u1 = @intCast(i);
                        if (step(s, kind, idx)) |t| try out.emit(.{ .kind = kind, .slot = idx }, t);
                    },
                }
            }
        }

        fn step(s: State, kind: Kind, idx: u1) ?State {
            var next_s = s;
            const slot = &next_s.slots[idx];
            switch (kind) {
                .acquire => {
                    if (slot.phase != .free or next_s.stage_error or next_s.epoch_serial >= max_serial) return null;
                    next_s.epoch_serial += 1;
                    slot.phase = .active;
                    slot.live_owner = true;
                    slot.fence = .{
                        .epoch = next_s.epoch,
                        .gen = slot.gen,
                        .serial = next_s.epoch_serial,
                    };
                },
                .retire => {
                    if (slot.phase != .active) return null;
                    slot.phase = .retired_pending;
                    slot.live_owner = false;
                },
                .complete_fence => {
                    if (slot.phase != .retired_pending) return null;
                    if (slot.fence.epoch != next_s.epoch) return null;
                    slot.phase = .reclaimable;
                },
                .stale_callback => {
                    const sf = next_s.stale_fence orelse return null;
                    if (slot.phase != .active and slot.phase != .retired_pending) return null;
                    if (variant == .match_serial_only) {
                        if (sf.serial != slot.fence.serial) return null;
                        if (!sf.eql(slot.fence)) next_s.stale_corrupted = true;
                        slot.phase = .reclaimable;
                        slot.live_owner = false;
                    } else {
                        if (!sf.eql(slot.fence)) return null;
                        slot.phase = .reclaimable;
                        slot.live_owner = false;
                    }
                },
                .stage_fail => {
                    if (next_s.stage_error or next_s.epoch >= max_epoch) return null;
                    next_s.stage_error = true;
                },
                .recover_epoch => {
                    if (!next_s.stage_error or next_s.epoch >= max_epoch or anyActive(next_s)) return null;
                    for (&next_s.slots) |*sl| {
                        if (sl.phase == .retired_pending) {
                            next_s.stale_fence = sl.fence;
                            sl.phase = .reclaimable;
                        }
                    }
                    next_s.epoch += 1;
                    next_s.epoch_serial = 0;
                    next_s.stage_error = false;
                },
                .reclaim => {
                    if (slot.phase != .reclaimable) return null;
                    if (next_s.stage_error) {
                        if (variant != .reclaim_while_poisoned) return null;
                        next_s.early_reclaim = true;
                    }
                    next_s.stale_fence = slot.fence;
                    slot.gen +%= 1;
                    slot.fence = .{};
                    slot.phase = .free;
                    slot.live_owner = false;
                },
            }
            return next_s;
        }

        pub fn isTerminalAllowed(s: State) bool {
            return s.epoch == max_epoch and !s.stage_error and allFree(s);
        }

        pub fn invariant(s: State) ?[]const u8 {
            if (s.stale_corrupted) return "stale_callback_corrupted_live_lease";
            if (s.early_reclaim) return "reclaimed_while_stage_poisoned";
            for (s.slots) |slot| {
                if ((slot.phase == .active) != slot.live_owner) return "owner_flag_mismatch";
                if (slot.phase == .free and slot.live_owner) return "free_slot_has_owner";
            }
            return null;
        }
    };
}

const TrackerSlot = struct {
    phase: SlotPhase = .free,
    gen: u64 = 0,
    epoch: u64 = 0,
    serial: u64 = 0,
};

/// Zero-allocation generational lease tracker for Metal 4 hot paths.
pub const LeaseTracker = struct {
    epoch: u64 = 0,
    epoch_serial: u64 = 0,
    stage_error: bool = false,
    slots: [4]TrackerSlot = @splat(.{}),

    pub const Ticket = struct {
        slot: usize,
        epoch: u64,
        gen: u64,
        serial: u64,
    };

    pub fn acquire(self: *LeaseTracker, _: std.mem.Allocator, idx: usize) std.mem.Allocator.Error!?Ticket {
        if (self.stage_error or idx >= self.slots.len or self.slots[idx].phase != .free) return null;
        self.epoch_serial += 1;
        self.slots[idx].phase = .active;
        self.slots[idx].epoch = self.epoch;
        self.slots[idx].serial = self.epoch_serial;
        return .{
            .slot = idx,
            .epoch = self.epoch,
            .gen = self.slots[idx].gen,
            .serial = self.epoch_serial,
        };
    }

    pub fn retire(self: *LeaseTracker, idx: usize) bool {
        if (idx >= self.slots.len or self.slots[idx].phase != .active) return false;
        self.slots[idx].phase = .retired_pending;
        return true;
    }

    pub fn complete(self: *LeaseTracker, ticket: Ticket) bool {
        if (ticket.slot >= self.slots.len) return false;
        const sl = &self.slots[ticket.slot];
        if (sl.phase != .retired_pending) return false;
        if (sl.epoch != ticket.epoch or sl.gen != ticket.gen or sl.serial != ticket.serial) return false;
        sl.phase = .reclaimable;
        return true;
    }

    pub fn reclaim(self: *LeaseTracker, idx: usize) bool {
        if (self.stage_error or idx >= self.slots.len or self.slots[idx].phase != .reclaimable) return false;
        self.slots[idx].gen += 1;
        self.slots[idx].phase = .free;
        return true;
    }

    pub fn latchStageError(self: *LeaseTracker) void {
        self.stage_error = true;
    }

    pub fn recoverEpoch(self: *LeaseTracker) bool {
        for (self.slots) |sl| {
            if (sl.phase == .active) return false;
        }
        for (&self.slots) |*sl| {
            if (sl.phase == .retired_pending) sl.phase = .reclaimable;
        }
        self.epoch += 1;
        self.epoch_serial = 0;
        self.stage_error = false;
        return true;
    }
};

test "metal4 generational lease tracker stays sound across all out-of-order completions and epoch resets" {
    const gpa = std.testing.allocator;
    const result = try mc.explore(LeaseModel(.guarded), gpa, .{}, .{ .max_states = 16_384, .max_depth = 64 });
    defer result.deinit(gpa);
    try std.testing.expect(result == .ok);
    try std.testing.expectEqual(@as(usize, 0), result.ok.depth_cut);
    try std.testing.expect(result.ok.states_visited > 20);
}

test "metal4 lease mutant ignoring epoch and generation is caught with shortest trace" {
    const gpa = std.testing.allocator;
    const Model = LeaseModel(.match_serial_only);
    const result = try mc.explore(Model, gpa, .{}, .{ .max_states = 16_384, .max_depth = 64 });
    defer result.deinit(gpa);
    try std.testing.expect(result == .invariant_failed);
    const failure = result.invariant_failed;
    try std.testing.expectEqualStrings("stale_callback_corrupted_live_lease", failure.reason);
    const final_state = try mc.replay(Model, gpa, .{}, failure.trace.actions);
    try std.testing.expect(final_state.stale_corrupted);
}

test "metal4 lease mutant reclaiming during latched stage error is caught with shortest trace" {
    const gpa = std.testing.allocator;
    const Model = LeaseModel(.reclaim_while_poisoned);
    const result = try mc.explore(Model, gpa, .{}, .{ .max_states = 16_384, .max_depth = 64 });
    defer result.deinit(gpa);
    try std.testing.expect(result == .invariant_failed);
    const failure = result.invariant_failed;
    try std.testing.expectEqualStrings("reclaimed_while_stage_poisoned", failure.reason);
    const final_state = try mc.replay(Model, gpa, .{}, failure.trace.actions);
    try std.testing.expect(final_state.early_reclaim);
}

test "metal4 lease tracker hot path performs zero heap allocations" {
    var tracker: LeaseTracker = .{};
    const alloc = std.testing.failing_allocator;
    var stale: ?LeaseTracker.Ticket = null;
    for (0..64) |round| {
        const s0 = round % 4;
        const s1 = (round + 1) % 4;
        const t0 = (try tracker.acquire(alloc, s0)).?;
        const t1 = (try tracker.acquire(alloc, s1)).?;
        try std.testing.expect(tracker.retire(s0));
        try std.testing.expect(tracker.retire(s1));
        if (stale) |old| try std.testing.expect(!tracker.complete(old));
        // Complete out of order: t1 before t0.
        try std.testing.expect(tracker.complete(t1));
        try std.testing.expect(tracker.complete(t0));
        try std.testing.expect(!tracker.complete(t0));
        if (round % 8 == 7) {
            tracker.latchStageError();
            try std.testing.expect(!tracker.reclaim(s0));
            try std.testing.expect(tracker.recoverEpoch());
        }
        try std.testing.expect(tracker.reclaim(s0));
        try std.testing.expect(tracker.reclaim(s1));
        stale = t0;
    }
}
