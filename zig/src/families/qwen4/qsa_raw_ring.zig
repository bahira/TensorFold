//! Compact QSA raw KV ring geometry, non-wrapping slice proofs, and cross-ring restore copy plans.
const std = @import("std");
const sss = @import("ssd_sparse_state.zig");

pub const compact_raw_env_name = sss.compact_raw_env_name;
pub const flag_compact_tail_only = sss.flag_compact_tail_only;
pub const min_compact_ring_rows: u32 = 4096;
pub const max_copy_segments: usize = 3;

pub const Error = error{
    ZeroIndexRatio,
    UnalignedRingRows,
    RingTooSmall,
    IncompatibleIndexRatio,
    InsufficientSourceCapacity,
    InsufficientDestinationCapacity,
    RingWrapViolation,
    OverlappingBuffers,
    InvalidGeometry,
    DimensionOverflow,
    LengthMismatch,
};

/// Contiguous half-open slot range [start_slot, start_slot + len) inside a raw ring buffer.
pub const RingSlice = struct {
    start_slot: u32,
    len: u32,

    pub fn endSlot(self: RingSlice) Error!u32 {
        return std.math.add(u32, self.start_slot, self.len) catch error.DimensionOverflow;
    }

    pub fn isContiguousIn(self: RingSlice, ring_rows: u32) bool {
        return @as(u64, self.start_slot) + @as(u64, self.len) <= @as(u64, ring_rows);
    }
};

/// Validated compact raw ring parameters aligned so pooled blocks and live tails never wrap.
pub const RingGeometry = struct {
    ring_rows: u32,
    index_ratio: u32,
    chunk_rows: u32,
    rewind_rows: u32,

    pub fn validate(self: RingGeometry) Error!void {
        _ = try validateGeometry(self.ring_rows, self.index_ratio, self.chunk_rows, self.rewind_rows);
    }

    pub fn blockCount(self: RingGeometry) Error!u32 {
        try self.validate();
        return self.ring_rows / self.index_ratio;
    }

    pub fn slotOf(self: RingGeometry, logical_pos: u32) Error!u32 {
        try self.validate();
        return logical_pos % self.ring_rows;
    }

    pub fn minRequiredRows(self: RingGeometry) Error!u32 {
        return requiredRingRows(self.chunk_rows, self.rewind_rows, self.index_ratio);
    }
};

/// Single non-wrapping segment copying logical rows [logical_start, logical_start + len) between rings.
pub const CopySegment = struct {
    logical_start: u32,
    src_start: u32,
    dst_start: u32,
    len: u32,
};

/// Bounded snapshot-to-destination restore copy plan splitting only on exact block boundaries.
pub const CopyPlan = struct {
    logical_start: u32,
    logical_end: u32,
    tail_start: u32,
    tail_len: u32,
    total_rows: u32,
    count: u8,
    segments: [max_copy_segments]CopySegment = undefined,

    pub fn slice(self: *const CopyPlan) []const CopySegment {
        return self.segments[0..self.count];
    }

    pub fn hasTail(self: *const CopyPlan) bool {
        return self.tail_len != 0;
    }
};

fn mapSssError(err: sss.Error) Error {
    return switch (err) {
        error.InvalidGeometry => error.InvalidGeometry,
        error.DimensionOverflow => error.DimensionOverflow,
        else => error.InvalidGeometry,
    };
}

/// Computes ceil((chunk_rows + rewind_rows + (index_ratio - 1)) / index_ratio) * index_ratio in u64.
pub fn requiredRingRowsU64(chunk_rows: u64, rewind_rows: u64, index_ratio: u64) Error!u64 {
    if (index_ratio == 0) return error.ZeroIndexRatio;
    const tail_max = index_ratio - 1;
    const chunk_and_rewind = std.math.add(u64, chunk_rows, rewind_rows) catch return error.DimensionOverflow;
    const raw_need = std.math.add(u64, chunk_and_rewind, tail_max) catch return error.DimensionOverflow;
    const blocks = if (raw_need == 0) 1 else blk: {
        const q = raw_need / index_ratio;
        const rem = raw_need % index_ratio;
        break :blk if (rem == 0) q else (std.math.add(u64, q, 1) catch return error.DimensionOverflow);
    };
    return std.math.mul(u64, blocks, index_ratio) catch return error.DimensionOverflow;
}

/// Computes the minimum aligned u32 ring row count covering chunk, rewind, and max partial tail.
pub fn requiredRingRows(chunk_rows: u32, rewind_rows: u32, index_ratio: u32) Error!u32 {
    const rows = try requiredRingRowsU64(chunk_rows, rewind_rows, index_ratio);
    return std.math.cast(u32, rows) orelse error.DimensionOverflow;
}

/// Rounds rows up to the smallest positive multiple of index_ratio using checked arithmetic.
pub fn alignRingRows(rows: u32, index_ratio: u32) Error!u32 {
    if (index_ratio == 0) return error.ZeroIndexRatio;
    const base: u64 = if (rows == 0) 1 else rows;
    const q = base / index_ratio;
    const rem = base % index_ratio;
    const blocks = if (rem == 0) q else (std.math.add(u64, q, 1) catch return error.DimensionOverflow);
    const aligned = std.math.mul(u64, blocks, index_ratio) catch return error.DimensionOverflow;
    return std.math.cast(u32, aligned) orelse error.DimensionOverflow;
}

/// Validates ring_rows >= index_ratio, exact divisibility by index_ratio, and chunk/rewind/tail capacity.
pub fn validateGeometry(ring_rows: u32, index_ratio: u32, chunk_rows: u32, rewind_rows: u32) Error!RingGeometry {
    if (index_ratio == 0) return error.ZeroIndexRatio;
    if (ring_rows < index_ratio) return error.RingTooSmall;
    if (ring_rows % index_ratio != 0) return error.UnalignedRingRows;
    const min_rows = try requiredRingRows(chunk_rows, rewind_rows, index_ratio);
    if (ring_rows < min_rows) return error.RingTooSmall;
    return .{
        .ring_rows = ring_rows,
        .index_ratio = index_ratio,
        .chunk_rows = chunk_rows,
        .rewind_rows = rewind_rows,
    };
}

/// Returns the single contiguous ring slice for complete pooled block [b * ratio, (b + 1) * ratio).
pub fn blockSlice(geom: RingGeometry, block_index: u32) Error!RingSlice {
    try geom.validate();
    const end_u64 = std.math.mul(u64, @as(u64, block_index) + 1, geom.index_ratio) catch return error.DimensionOverflow;
    if (end_u64 > @as(u64, std.math.maxInt(u32)) + 1) return error.DimensionOverflow;
    const blocks_in_ring = geom.ring_rows / geom.index_ratio;
    const start_slot = (block_index % blocks_in_ring) * geom.index_ratio;
    const out: RingSlice = .{ .start_slot = start_slot, .len = geom.index_ratio };
    if (!out.isContiguousIn(geom.ring_rows)) return error.RingWrapViolation;
    return out;
}

/// Returns the single contiguous ring slice for the unpooled tail [at - (at % ratio), at).
pub fn tailSlice(geom: RingGeometry, token_pos: u32) Error!RingSlice {
    try geom.validate();
    const tail_len = token_pos % geom.index_ratio;
    const tail_start = token_pos - tail_len;
    const start_slot = tail_start % geom.ring_rows;
    const out: RingSlice = .{ .start_slot = start_slot, .len = tail_len };
    if (!out.isContiguousIn(geom.ring_rows)) return error.RingWrapViolation;
    return out;
}

/// Plans bounded non-wrapping copies restoring aligned rewind blocks and live tail across ring sizes.
pub fn restoreCopyPlan(
    src_geom: RingGeometry,
    dst_geom: RingGeometry,
    token_pos: u32,
    rewind_rows: u32,
) Error!CopyPlan {
    try src_geom.validate();
    try dst_geom.validate();
    if (src_geom.index_ratio != dst_geom.index_ratio) return error.IncompatibleIndexRatio;
    const ratio = src_geom.index_ratio;
    const tail_len = token_pos % ratio;
    const tail_start = token_pos - tail_len;
    const effective_rewind = @min(rewind_rows, token_pos);
    const rewind_start = token_pos - effective_rewind;
    const aligned_start = rewind_start - (rewind_start % ratio);
    const span = token_pos - aligned_start;
    if (span > src_geom.ring_rows) return error.InsufficientSourceCapacity;
    const dst_min = try requiredRingRows(dst_geom.chunk_rows, rewind_rows, ratio);
    if (span > dst_geom.ring_rows or dst_min > dst_geom.ring_rows) return error.InsufficientDestinationCapacity;

    var plan: CopyPlan = .{
        .logical_start = aligned_start,
        .logical_end = token_pos,
        .tail_start = tail_start,
        .tail_len = tail_len,
        .total_rows = span,
        .count = 0,
    };
    var cur = aligned_start;
    while (cur < token_pos) {
        if (plan.count >= max_copy_segments) return error.RingWrapViolation;
        const src_off = cur % src_geom.ring_rows;
        const dst_off = cur % dst_geom.ring_rows;
        const rem = token_pos - cur;
        const src_room = src_geom.ring_rows - src_off;
        const dst_room = dst_geom.ring_rows - dst_off;
        const seg_len = @min(rem, @min(src_room, dst_room));
        if (seg_len == 0) return error.RingWrapViolation;
        const src_s: RingSlice = .{ .start_slot = src_off, .len = seg_len };
        const dst_s: RingSlice = .{ .start_slot = dst_off, .len = seg_len };
        if (!src_s.isContiguousIn(src_geom.ring_rows) or !dst_s.isContiguousIn(dst_geom.ring_rows)) {
            return error.RingWrapViolation;
        }
        plan.segments[plan.count] = .{
            .logical_start = cur,
            .src_start = src_off,
            .dst_start = dst_off,
            .len = seg_len,
        };
        plan.count += 1;
        cur += seg_len;
    }
    return plan;
}

/// Returns the BF16 byte width of a single QSA index row for spec.
pub fn rowBytes(spec: sss.LayerSpec) Error!u64 {
    spec.validate() catch |err| return mapSssError(err);
    return std.math.mul(u64, spec.index_dim, 2) catch error.DimensionOverflow;
}

/// Returns exact BF16 byte capacity for an aligned ring_rows buffer matching spec.index_ratio.
pub fn ringBytes(spec: sss.LayerSpec, ring_rows: u32) Error!u64 {
    _ = try validateGeometry(ring_rows, spec.index_ratio, 0, 0);
    const row_w = try rowBytes(spec);
    return std.math.mul(u64, ring_rows, row_w) catch error.DimensionOverflow;
}

/// Delegates to ssd_sparse_state.LayerSpec.compactRawRingBytes so sizing stays single-sourced.
pub fn compactRawRingBytes(spec: sss.LayerSpec, active_window_rows: u32) Error!u64 {
    return spec.compactRawRingBytes(active_window_rows) catch |err| return mapSssError(err);
}

/// Builds an aligned compact raw ring geometry floored at min_compact_ring_rows.
pub fn compactRingGeometry(spec: sss.LayerSpec, chunk_rows: u32, rewind_rows: u32) Error!RingGeometry {
    spec.validate() catch |err| return mapSssError(err);
    const min_rows = try requiredRingRows(chunk_rows, rewind_rows, spec.index_ratio);
    const floored = @max(min_rows, min_compact_ring_rows);
    const ring_rows = try alignRingRows(floored, spec.index_ratio);
    return validateGeometry(ring_rows, spec.index_ratio, chunk_rows, rewind_rows);
}

fn slicesOverlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const a_start = @intFromPtr(a.ptr);
    const b_start = @intFromPtr(b.ptr);
    const a_end = std.math.add(usize, a_start, a.len) catch std.math.maxInt(usize);
    const b_end = std.math.add(usize, b_start, b.len) catch std.math.maxInt(usize);
    return a_start < b_end and b_start < a_end;
}

/// Validates and executes a restore CopyPlan into dst_ring without touching dst_ring on any error.
pub fn applyCopyPlan(
    plan: *const CopyPlan,
    src_geom: RingGeometry,
    dst_geom: RingGeometry,
    src_ring: []const u8,
    dst_ring: []u8,
    row_bytes: usize,
) Error!void {
    try src_geom.validate();
    try dst_geom.validate();
    if (src_geom.index_ratio != dst_geom.index_ratio) return error.IncompatibleIndexRatio;
    if (row_bytes == 0) return error.InvalidGeometry;
    const src_need = std.math.mul(usize, src_geom.ring_rows, row_bytes) catch return error.DimensionOverflow;
    const dst_need = std.math.mul(usize, dst_geom.ring_rows, row_bytes) catch return error.DimensionOverflow;
    if (src_ring.len != src_need or dst_ring.len != dst_need) return error.LengthMismatch;
    if (plan.count > max_copy_segments) return error.RingWrapViolation;

    var sum: u64 = 0;
    for (plan.slice()) |seg| {
        if (seg.len == 0) return error.RingWrapViolation;
        if (seg.logical_start % src_geom.ring_rows != seg.src_start) return error.RingWrapViolation;
        if (seg.logical_start % dst_geom.ring_rows != seg.dst_start) return error.RingWrapViolation;
        const src_s: RingSlice = .{ .start_slot = seg.src_start, .len = seg.len };
        const dst_s: RingSlice = .{ .start_slot = seg.dst_start, .len = seg.len };
        if (!src_s.isContiguousIn(src_geom.ring_rows) or !dst_s.isContiguousIn(dst_geom.ring_rows)) {
            return error.RingWrapViolation;
        }
        sum += seg.len;
    }
    if (sum != plan.total_rows) return error.LengthMismatch;

    if (slicesOverlap(src_ring, dst_ring)) {
        const same_ring = src_ring.ptr == dst_ring.ptr and
            src_ring.len == dst_ring.len and
            src_geom.ring_rows == dst_geom.ring_rows;
        if (!same_ring) return error.OverlappingBuffers;
        return;
    }
    for (plan.slice()) |seg| {
        const len_bytes = @as(usize, seg.len) * row_bytes;
        const src_off = @as(usize, seg.src_start) * row_bytes;
        const dst_off = @as(usize, seg.dst_start) * row_bytes;
        @memcpy(dst_ring[dst_off..][0..len_bytes], src_ring[src_off..][0..len_bytes]);
    }
}
