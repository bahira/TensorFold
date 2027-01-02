//! Host-runnable compact raw-ring runtime state wiring qsa_raw_ring, pooled BF16 blocks, and SSD snapshots.
const std = @import("std");
const sss = @import("ssd_sparse_state.zig");
const ring = @import("qsa_raw_ring.zig");

pub const compact_flags: u32 = sss.flag_has_pooled | sss.flag_chunked_assembly | sss.flag_compact_tail_only;
pub const required_snapshot_flags: u32 = sss.flag_has_pooled | sss.flag_compact_tail_only;

pub const Error = sss.Error || ring.Error || error{
    CompactSnapshotFlagRequired,
};

/// Bounded circular BF16 raw-index ring storing fixed ring_rows plus incremental exact pooled blocks.
pub const CompactRawRingState = struct {
    spec: sss.LayerSpec,
    geom: ring.RingGeometry,
    row_bytes: usize,
    raw_ring: []u8,
    pooled_rows: std.ArrayList(u8) = .empty,
    tokens: u32 = 0,
    pooled_blocks: u32 = 0,

    /// Validates spec and geom, allocating only geom.ring_rows * row_bytes for the fixed raw ring.
    pub fn init(a: std.mem.Allocator, spec: sss.LayerSpec, geom: ring.RingGeometry) Error!CompactRawRingState {
        try spec.validate();
        try geom.validate();
        if (geom.index_ratio != spec.index_ratio) return error.IncompatibleIndexRatio;
        const row_w_u64 = try ring.rowBytes(spec);
        const row_w = std.math.cast(usize, row_w_u64) orelse return error.DimensionOverflow;
        const ring_bytes_u64 = try ring.ringBytes(spec, geom.ring_rows);
        const ring_bytes_len = std.math.cast(usize, ring_bytes_u64) orelse return error.DimensionOverflow;
        const raw_ring = a.alloc(u8, ring_bytes_len) catch return error.OutOfMemory;
        @memset(raw_ring, 0);
        return .{
            .spec = spec,
            .geom = geom,
            .row_bytes = row_w,
            .raw_ring = raw_ring,
        };
    }

    pub fn deinit(self: *CompactRawRingState, a: std.mem.Allocator) void {
        a.free(self.raw_ring);
        self.pooled_rows.deinit(a);
        self.* = undefined;
    }

    /// Returns the fixed raw ring allocation size in bytes regardless of total tokens processed.
    pub fn rawRingBytes(self: *const CompactRawRingState) usize {
        return self.raw_ring.len;
    }

    /// Appends BF16 rows into the fixed circular ring and pools every completed block before overwriting.
    pub fn appendChunk(
        self: *CompactRawRingState,
        a: std.mem.Allocator,
        chunk_index_bf16: []const u8,
        chunk_tokens: u32,
    ) Error!void {
        try validateState(self);
        const next_tokens = std.math.add(u32, self.tokens, chunk_tokens) catch return error.DimensionOverflow;
        const need_bytes = std.math.mul(usize, chunk_tokens, self.row_bytes) catch return error.DimensionOverflow;
        if (chunk_index_bf16.len != need_bytes) return error.LengthMismatch;
        if (chunk_tokens == 0) return;

        const target_blocks = next_tokens / self.spec.index_ratio;
        const add_blocks = target_blocks - self.pooled_blocks;
        const add_pooled_bytes = std.math.mul(usize, add_blocks, self.row_bytes) catch return error.DimensionOverflow;
        const total_pooled_bytes = std.math.add(usize, self.pooled_rows.items.len, add_pooled_bytes) catch {
            return error.DimensionOverflow;
        };
        self.pooled_rows.ensureTotalCapacity(a, total_pooled_bytes) catch return error.OutOfMemory;

        var consumed_rows: u32 = 0;
        var cur_pos = self.tokens;
        var next_pooled = self.pooled_blocks;
        while (consumed_rows < chunk_tokens) {
            const rem_rows = chunk_tokens - consumed_rows;
            const to_block_end = self.spec.index_ratio - (cur_pos % self.spec.index_ratio);
            const step = @min(rem_rows, to_block_end);
            const slot = cur_pos % self.geom.ring_rows;
            const seg: ring.RingSlice = .{ .start_slot = slot, .len = step };
            if (!seg.isContiguousIn(self.geom.ring_rows)) return error.RingWrapViolation;

            const copy_len = @as(usize, step) * self.row_bytes;
            const src_off = @as(usize, consumed_rows) * self.row_bytes;
            const dst_off = @as(usize, slot) * self.row_bytes;
            @memcpy(self.raw_ring[dst_off..][0..copy_len], chunk_index_bf16[src_off..][0..copy_len]);

            consumed_rows += step;
            cur_pos += step;
            if (cur_pos % self.spec.index_ratio == 0) {
                const bs = try ring.blockSlice(self.geom, next_pooled);
                const blk_len = @as(usize, bs.len) * self.row_bytes;
                const blk_off = @as(usize, bs.start_slot) * self.row_bytes;
                const out_start = self.pooled_rows.items.len;
                self.pooled_rows.resize(a, out_start + self.row_bytes) catch return error.OutOfMemory;
                poolBlockBf16(
                    self.raw_ring[blk_off..][0..blk_len],
                    self.spec.index_ratio,
                    self.spec.index_dim,
                    self.pooled_rows.items[out_start..][0..self.row_bytes],
                );
                next_pooled += 1;
            }
        }
        self.tokens = next_tokens;
        self.pooled_blocks = next_pooled;
    }

    /// Returns a zero-copy non-wrapping view of the live unpooled tail via ring.tailSlice.
    pub fn tailView(self: *const CompactRawRingState) Error![]const u8 {
        try validateState(self);
        const ts = try ring.tailSlice(self.geom, self.tokens);
        const start = @as(usize, ts.start_slot) * self.row_bytes;
        const len = @as(usize, ts.len) * self.row_bytes;
        const end = std.math.add(usize, start, len) catch return error.DimensionOverflow;
        if (end > self.raw_ring.len) return error.LengthMismatch;
        return self.raw_ring[start..][0..len];
    }

    /// Copies the contiguous non-wrapping live tail into a newly allocated buffer.
    pub fn extractTail(self: *const CompactRawRingState, a: std.mem.Allocator) Error![]u8 {
        const tail = try self.tailView();
        return a.dupe(u8, tail) catch return error.OutOfMemory;
    }

    /// Returns the compact LayerState view referencing the live tail slice and accumulated pooled rows.
    pub fn viewTailAndPooled(self: *const CompactRawRingState) Error!sss.LayerState {
        const tail = try self.tailView();
        return .{
            .spec = self.spec,
            .index_bytes = tail,
            .pooled_bytes = self.pooled_rows.items,
        };
    }

    /// Encodes a checksummed compact SSD prompt image with flag_compact_tail_only | flag_has_pooled.
    pub fn snapshotSection(
        self: *const CompactRawRingState,
        a: std.mem.Allocator,
        base_image: []const u8,
        id: sss.Identity,
    ) Error![]u8 {
        if (id.token_pos != self.tokens) return error.TokenPositionMismatch;
        const layer_view = try self.viewTailAndPooled();
        const layers = [_]sss.LayerState{layer_view};
        return sss.encodeImage(a, true, base_image, id, &layers, compact_flags);
    }

    /// Restores a verified compact SSD snapshot into self using restoreCopyPlan, leaving self untouched on error.
    pub fn restoreFromSnapshot(
        self: *CompactRawRingState,
        a: std.mem.Allocator,
        image: []const u8,
        expected_id: sss.Identity,
    ) Error![]u8 {
        try validateState(self);
        const want_specs = [_]sss.LayerSpec{self.spec};
        var restored = try sss.decodeImage(a, true, image, expected_id, &want_specs);
        defer restored.deinit(a);
        if (!restored.sparse_present) return error.MissingSparseSection;
        if ((restored.flags & required_snapshot_flags) != required_snapshot_flags) {
            return error.CompactSnapshotFlagRequired;
        }
        if (restored.layers.len != 1) return error.LayerCountMismatch;

        const layer = restored.layers[0];
        const want_tail = try self.spec.expectedCompactIndexTailBytes(expected_id.token_pos);
        const want_pool = try self.spec.expectedPooledBytes(expected_id.token_pos);
        if (layer.index_bytes.len != want_tail or layer.pooled_bytes.len != want_pool) {
            return error.LengthMismatch;
        }

        const src_geom = try ring.validateGeometry(self.spec.index_ratio, self.spec.index_ratio, 0, 0);
        const plan = try ring.restoreCopyPlan(src_geom, self.geom, expected_id.token_pos, 0);
        const stage_len = std.math.mul(usize, src_geom.ring_rows, self.row_bytes) catch return error.DimensionOverflow;
        const stage = a.alloc(u8, stage_len) catch return error.OutOfMemory;
        defer a.free(stage);
        @memset(stage, 0);
        @memcpy(stage[0..layer.index_bytes.len], layer.index_bytes);

        self.pooled_rows.ensureTotalCapacity(a, layer.pooled_bytes.len) catch return error.OutOfMemory;
        const base_copy = a.dupe(u8, restored.base_image) catch return error.OutOfMemory;
        errdefer a.free(base_copy);

        try ring.applyCopyPlan(&plan, src_geom, self.geom, stage, self.raw_ring, self.row_bytes);
        clearOutsideRestoredTail(self.raw_ring, &plan, self.row_bytes);
        self.pooled_rows.resize(a, layer.pooled_bytes.len) catch return error.OutOfMemory;
        @memcpy(self.pooled_rows.items, layer.pooled_bytes);
        self.tokens = expected_id.token_pos;
        self.pooled_blocks = expected_id.token_pos / self.spec.index_ratio;
        return base_copy;
    }

    /// Transfers live rewind window, tail, and pooled rows between rings using restoreCopyPlan and applyCopyPlan.
    pub fn transferRing(
        self: *const CompactRawRingState,
        a: std.mem.Allocator,
        dst: *CompactRawRingState,
        rewind_rows: u32,
    ) Error!ring.CopyPlan {
        try validateState(self);
        try validateState(dst);
        if (self.spec.index_ratio != dst.spec.index_ratio) return error.IncompatibleIndexRatio;
        if (!sameLayerSpec(self.spec, dst.spec)) return error.LayerGeometryMismatch;

        const plan = try ring.restoreCopyPlan(self.geom, dst.geom, self.tokens, rewind_rows);
        if (self != dst) {
            dst.pooled_rows.ensureTotalCapacity(a, self.pooled_rows.items.len) catch return error.OutOfMemory;
        }
        try ring.applyCopyPlan(&plan, self.geom, dst.geom, self.raw_ring, dst.raw_ring, self.row_bytes);
        if (self != dst) {
            dst.pooled_rows.resize(a, self.pooled_rows.items.len) catch return error.OutOfMemory;
            @memcpy(dst.pooled_rows.items, self.pooled_rows.items);
            dst.tokens = self.tokens;
            dst.pooled_blocks = self.pooled_blocks;
        }
        return plan;
    }
};

fn validateState(self: *const CompactRawRingState) Error!void {
    try self.spec.validate();
    try self.geom.validate();
    if (self.geom.index_ratio != self.spec.index_ratio) return error.IncompatibleIndexRatio;
    const row_w_u64 = try ring.rowBytes(self.spec);
    if (self.row_bytes != row_w_u64) return error.InvalidGeometry;
    const ring_need_u64 = try ring.ringBytes(self.spec, self.geom.ring_rows);
    if (self.raw_ring.len != ring_need_u64) return error.LengthMismatch;
    if (self.pooled_blocks != self.tokens / self.spec.index_ratio) return error.InvalidGeometry;
    const pooled_need = std.math.mul(usize, self.pooled_blocks, self.row_bytes) catch return error.DimensionOverflow;
    if (self.pooled_rows.items.len != pooled_need) return error.LengthMismatch;
}

fn sameLayerSpec(a: sss.LayerSpec, b: sss.LayerSpec) bool {
    return a.layer_index == b.layer_index and
        a.index_heads == b.index_heads and
        a.index_dim == b.index_dim and
        a.index_budget == b.index_budget and
        a.index_ratio == b.index_ratio;
}

fn clearOutsideRestoredTail(dst_ring: []u8, plan: *const ring.CopyPlan, row_bytes: usize) void {
    if (plan.count == 0) {
        @memset(dst_ring, 0);
        return;
    }
    const seg = plan.segments[0];
    const s0 = @as(usize, seg.dst_start) * row_bytes;
    const s1 = s0 + @as(usize, seg.len) * row_bytes;
    @memset(dst_ring[0..s0], 0);
    @memset(dst_ring[s1..], 0);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

fn poolBlockBf16(block: []const u8, ratio: u32, dim: u32, out_row: []u8) void {
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(ratio));
    for (0..dim) |d| {
        var acc: f32 = 0.0;
        for (0..ratio) |r| {
            const off = (r * dim + d) * 2;
            const bits = std.mem.readInt(u16, block[off..][0..2], .little);
            acc += bf16ToF32(bits);
        }
        const pooled = f32ToBf16Rne(acc * inv);
        std.mem.writeInt(u16, out_row[d * 2 ..][0..2], pooled, .little);
    }
}
