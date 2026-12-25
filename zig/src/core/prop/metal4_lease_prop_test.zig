//! Seeded property tests and trace shrinking for generational Metal 4 GPU leases.
const std = @import("std");
const prop = @import("root.zig");
const t = std.testing;

const Phase = enum { free, active, retired_pending, reclaimable };

const Ticket = struct {
    slot: usize,
    epoch: u64,
    gen: u64,
    serial: u64,
};

const Slot = struct {
    phase: Phase = .free,
    gen: u64 = 0,
    epoch: u64 = 0,
    serial: u64 = 0,
};

const Tracker = struct {
    epoch: u64 = 0,
    epoch_serial: u64 = 0,
    stage_error: bool = false,
    slots: [4]Slot = @splat(.{}),

    fn acquire(self: *Tracker, _: std.mem.Allocator, idx: usize) std.mem.Allocator.Error!?Ticket {
        if (self.stage_error or idx >= self.slots.len or self.slots[idx].phase != .free) return null;
        self.epoch_serial += 1;
        const sl = &self.slots[idx];
        sl.phase = .active;
        sl.epoch = self.epoch;
        sl.serial = self.epoch_serial;
        return .{ .slot = idx, .epoch = self.epoch, .gen = sl.gen, .serial = sl.serial };
    }

    fn retire(self: *Tracker, idx: usize) bool {
        if (idx >= self.slots.len or self.slots[idx].phase != .active) return false;
        self.slots[idx].phase = .retired_pending;
        return true;
    }

    fn complete(self: *Tracker, ticket: Ticket) bool {
        if (ticket.slot >= self.slots.len) return false;
        const sl = &self.slots[ticket.slot];
        if (sl.phase != .retired_pending) return false;
        if (sl.epoch != ticket.epoch or sl.gen != ticket.gen or sl.serial != ticket.serial) return false;
        sl.phase = .reclaimable;
        return true;
    }

    fn reclaim(self: *Tracker, idx: usize) bool {
        if (self.stage_error or idx >= self.slots.len or self.slots[idx].phase != .reclaimable) return false;
        self.slots[idx].gen += 1;
        self.slots[idx].phase = .free;
        return true;
    }

    fn recoverEpoch(self: *Tracker) bool {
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

    fn totalSlots(self: *const Tracker) usize {
        var counts = [4]usize{ 0, 0, 0, 0 };
        for (self.slots) |sl| counts[@intFromEnum(sl.phase)] += 1;
        return counts[0] + counts[1] + counts[2] + counts[3];
    }
};

const Campaign = struct {
    pub fn run(_: Campaign, rng: *prop.Rng, _: usize) !void {
        var tr: Tracker = .{};
        var live: [4]?Ticket = @splat(null);
        var stale: [4]?Ticket = @splat(null);
        const alloc = t.failing_allocator;
        for (0..64) |_| {
            const idx = rng.range(usize, 0, 3);
            switch (rng.range(u8, 0, 6)) {
                0 => if (try tr.acquire(alloc, idx)) |tk| {
                    live[idx] = tk;
                },
                1 => {
                    _ = tr.retire(idx);
                },
                2 => if (live[idx]) |tk| {
                    const sl = tr.slots[idx];
                    const expected_ok = sl.phase == .retired_pending and sl.epoch == tk.epoch and sl.gen == tk.gen and sl.serial == tk.serial;
                    try t.expectEqual(expected_ok, tr.complete(tk));
                },
                3 => if (stale[idx]) |old| {
                    // A prior-epoch or prior-generation ticket must never complete a newer lease.
                    try t.expect(!tr.complete(old));
                },
                4 => {
                    tr.stage_error = true;
                },
                5 => {
                    _ = tr.recoverEpoch();
                },
                else => {
                    const was_poisoned = tr.stage_error;
                    const reclaimed = tr.reclaim(idx);
                    if (was_poisoned) try t.expect(!reclaimed);
                    if (reclaimed) {
                        stale[idx] = live[idx];
                        live[idx] = null;
                    }
                },
            }
            try t.expectEqual(@as(usize, 4), tr.totalSlots());
        }
    }
};

const StaleBugPred = struct {
    pub fn fails(_: StaleBugPred, ops: []const u8) bool {
        var epoch: u64 = 0;
        var serial: u64 = 0;
        var live_active = false;
        var live_serial: u64 = 0;
        var stale_serial: ?u64 = null;
        var stale_epoch: u64 = 0;
        for (ops) |op| {
            switch (op) {
                0 => {},
                1 => {
                    // Acquire, retire, complete and reclaim slot 0; saves stale ticket.
                    serial += 1;
                    stale_serial = serial;
                    stale_epoch = epoch;
                    live_active = false;
                },
                2 => {
                    // Reset epoch and per-epoch serial counter.
                    epoch += 1;
                    serial = 0;
                },
                3 => {
                    // Acquire live slot 0 in the new epoch.
                    serial += 1;
                    live_active = true;
                    live_serial = serial;
                },
                4 => {
                    // Buggy callback checks only serial, ignoring epoch.
                    if (stale_serial) |ss| {
                        if (live_active and ss == live_serial and stale_epoch != epoch) return true;
                    }
                },
                else => {},
            }
        }
        return false;
    }
};

test "prop: metal4 generational leases hold invariants across 256 seeded out-of-order campaigns with zero allocs" {
    try prop.check(.{ .seed = 0x4d34_4c45_4153_0001, .cases = 256 }, Campaign{});
}

test "prop: planted serial-only lease bug shrinks from 40 actions to minimal replayable witness" {
    var rng = prop.Rng.init(0x5348_5249_4e4b_0001);
    var trace: [40]u8 = @splat(0);
    // Insert noisy no-ops around the 4-action stale-epoch failure sequence {1, 2, 3, 4}.
    const anchors = [_]usize{ 4, 15, 27, 36 };
    const seq = [_]u8{ 1, 2, 3, 4 };
    for (0..trace.len) |i| {
        if (rng.boolChance(1, 3)) trace[i] = 0;
    }
    for (anchors, seq) |pos, op| trace[pos] = op;
    try t.expect(StaleBugPred.fails(.{}, &trace));
    const shrunk = try prop.shrinkSlice(u8, t.allocator, &trace, StaleBugPred{});
    defer shrunk.deinit(t.allocator);
    try t.expect(shrunk.items.len <= 4);
    try t.expect(StaleBugPred.fails(.{}, shrunk.items));
    try t.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, shrunk.items);
}
