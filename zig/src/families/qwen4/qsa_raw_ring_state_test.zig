//! Host tests for CompactRawRingState byte parity, wraparound, cross-ring restore, and SSD snapshots.
const std = @import("std");
const t = std.testing;
const sss = @import("ssd_sparse_state.zig");
const ring = @import("qsa_raw_ring.zig");
const rs = @import("qsa_raw_ring_state.zig");

const rev_a: [32]u8 = @splat(0x5a);

fn makeBaseImage(a: std.mem.Allocator, len: usize) ![]u8 {
    const buf = try a.alloc(u8, len);
    for (buf, 0..) |*b, i| b.* = @truncate((i *% 131 +% 17) ^ (i >> 3));
    return buf;
}

fn makeBf16Rows(a: std.mem.Allocator, seed: u32, tokens: u32, dim: u32) ![]u8 {
    const buf = try a.alloc(u8, @as(usize, tokens) * @as(usize, dim) * 2);
    for (0..tokens) |pos| {
        for (0..dim) |d| {
            const sign: u16 = if (((pos + d + seed) & 7) == 0) 0x8000 else 0;
            const exp: u16 = @as(u16, @intCast(124 + ((pos * 3 + d + seed) % 5))) << 7;
            const mant: u16 = @intCast((pos * 17 + d * 11 + seed * 29) & 0x7f);
            const bf16: u16 = sign | exp | mant;
            std.mem.writeInt(u16, buf[(pos * dim + d) * 2 ..][0..2], bf16, .little);
        }
    }
    return buf;
}

fn makeIdentity(spec: sss.LayerSpec, tokens: u32, chunk_size: u32) sss.Identity {
    const specs = [_]sss.LayerSpec{spec};
    return .{
        .layout_tag = sss.Identity.computeLayoutTag(&specs, 4, 128, chunk_size),
        .quant_pack = .exl3,
        .rank = 0,
        .world_size = 1,
        .checkpoint_revision = rev_a,
        .token_pos = tokens,
        .chunk_size = chunk_size,
    };
}

fn feedRepeatingChunks(
    a: std.mem.Allocator,
    state: *rs.CompactRawRingState,
    acc: *sss.ChunkedAccumulator,
    raw: []const u8,
    tokens: u32,
    chunk_size: u32,
) !void {
    const row_bytes = state.row_bytes;
    var pos: u32 = 0;
    while (pos < tokens) {
        const take = @min(chunk_size, tokens - pos);
        const start = @as(usize, pos) * row_bytes;
        const slice = raw[start..][0 .. @as(usize, take) * row_bytes];
        try state.appendChunk(a, slice, take);
        try acc.appendChunk(a, slice, take);
        pos += take;
    }
}

fn expectMatchesAccum(state: *const rs.CompactRawRingState, acc: *const sss.ChunkedAccumulator) !void {
    const got = try state.viewTailAndPooled();
    const want = acc.view();
    try t.expectEqual(acc.tokens, state.tokens);
    try t.expectEqual(acc.tokens / state.spec.index_ratio, state.pooled_blocks);
    try t.expectEqualSlices(u8, want.index_bytes, got.index_bytes);
    try t.expectEqualSlices(u8, want.pooled_bytes, got.pooled_bytes);
}

fn expectWindowMatchesHistory(
    state: *const rs.CompactRawRingState,
    history: []const u8,
    start_pos: u32,
    end_pos: u32,
) !void {
    const row_bytes = state.row_bytes;
    for (start_pos..end_pos) |pos| {
        const p: u32 = @intCast(pos);
        const slot = p % state.geom.ring_rows;
        const got = state.raw_ring[@as(usize, slot) * row_bytes ..][0..row_bytes];
        const want = history[@as(usize, p) * row_bytes ..][0..row_bytes];
        try t.expectEqualSlices(u8, want, got);
    }
}

test "CompactRawRingState: prime chunk splits match ChunkedAccumulator byte-for-byte" {
    const a = t.allocator;
    const specs = [_]sss.LayerSpec{
        .{ .layer_index = 3, .index_heads = 4, .index_dim = 16, .index_budget = 64, .index_ratio = 4 },
        .{ .layer_index = 7, .index_heads = 2, .index_dim = 12, .index_budget = 48, .index_ratio = 8 },
        .{ .layer_index = 11, .index_heads = 1, .index_dim = 8, .index_budget = 25, .index_ratio = 5 },
    };
    const primes = [_]u32{ 1, 7, 13, 37, 127 };
    const token_counts = [_]u32{ 0, 1, 16, 333, 400 };

    for (specs) |spec| {
        const geom = try ring.validateGeometry(128 - (128 % spec.index_ratio), spec.index_ratio, 16, 16);
        for (token_counts) |tokens| {
            const raw = try makeBf16Rows(a, spec.layer_index + tokens, tokens, spec.index_dim);
            defer a.free(raw);

            var full_acc: sss.ChunkedAccumulator = .{ .spec = spec, .compact_tail_only = false };
            defer full_acc.deinit(a);
            if (tokens > 0) try full_acc.appendChunk(a, raw, tokens);
            const full_view = full_acc.view();
            const want_tail_len: usize = @intCast(try spec.expectedCompactIndexTailBytes(tokens));

            for (primes) |step| {
                var state = try rs.CompactRawRingState.init(a, spec, geom);
                defer state.deinit(a);
                var compact_acc: sss.ChunkedAccumulator = .{ .spec = spec, .compact_tail_only = true };
                defer compact_acc.deinit(a);

                const init_ptr = state.raw_ring.ptr;
                const init_len = state.raw_ring.len;
                try state.appendChunk(a, &.{}, 0);
                try feedRepeatingChunks(a, &state, &compact_acc, raw, tokens, step);

                try t.expectEqual(init_ptr, state.raw_ring.ptr);
                try t.expectEqual(init_len, state.rawRingBytes());
                try expectMatchesAccum(&state, &compact_acc);
                try t.expectEqualSlices(u8, full_view.pooled_bytes, state.pooled_rows.items);

                const tail = try state.extractTail(a);
                defer a.free(tail);
                try t.expectEqual(want_tail_len, tail.len);
                try t.expectEqualSlices(u8, full_view.index_bytes[full_view.index_bytes.len - want_tail_len ..], tail);
                if (tokens % spec.index_ratio == 0) try t.expectEqual(@as(usize, 0), (try state.tailView()).len);
            }
        }
    }
}

test "CompactRawRingState: >2.5x ring wraparound and oversized chunks keep raw_ring fixed" {
    const a = t.allocator;
    const cases = [_]struct { ratio: u32, dim: u32, ring_rows: u32, tokens: u32, chunk: u32 }{
        .{ .ratio = 8, .dim = 16, .ring_rows = 128, .tokens = 407, .chunk = 37 },
        .{ .ratio = 4, .dim = 8, .ring_rows = 12, .tokens = 113, .chunk = 53 },
        .{ .ratio = 4, .dim = 8, .ring_rows = 16, .tokens = 65, .chunk = 65 },
        .{ .ratio = 1, .dim = 8, .ring_rows = 8, .tokens = 29, .chunk = 13 },
    };

    for (cases, 0..) |cfg, idx| {
        const spec: sss.LayerSpec = .{
            .layer_index = @intCast(idx),
            .index_heads = 2,
            .index_dim = cfg.dim,
            .index_budget = cfg.ratio * 4,
            .index_ratio = cfg.ratio,
        };
        const geom = try ring.validateGeometry(cfg.ring_rows, cfg.ratio, cfg.ratio, 0);
        const raw = try makeBf16Rows(a, 19 + @as(u32, @intCast(idx)), cfg.tokens, cfg.dim);
        defer a.free(raw);

        var state = try rs.CompactRawRingState.init(a, spec, geom);
        defer state.deinit(a);
        var acc: sss.ChunkedAccumulator = .{ .spec = spec, .compact_tail_only = true };
        defer acc.deinit(a);

        const want_len = @as(usize, cfg.ring_rows) * @as(usize, cfg.dim) * 2;
        const init_ptr = state.raw_ring.ptr;
        try t.expectEqual(want_len, state.rawRingBytes());
        try feedRepeatingChunks(a, &state, &acc, raw, cfg.tokens, cfg.chunk);

        try t.expectEqual(init_ptr, state.raw_ring.ptr);
        try t.expectEqual(want_len, state.rawRingBytes());
        try expectMatchesAccum(&state, &acc);
        const win_start = if (cfg.tokens > cfg.ring_rows) cfg.tokens - cfg.ring_rows else 0;
        try expectWindowMatchesHistory(&state, raw, win_start, cfg.tokens);
    }
}

test "CompactRawRingState: cross-ring transfers 128->256->128 and 4096->8192->4096 preserve rewind" {
    const a = t.allocator;
    const configs = [_]struct {
        small_rows: u32,
        large_rows: u32,
        tokens_a: u32,
        tokens_b: u32,
        tokens_c: u32,
        chunk: u32,
        rewind: u32,
        ratio: u32,
        dim: u32,
    }{
        .{
            .small_rows = 128,
            .large_rows = 256,
            .tokens_a = 331,
            .tokens_b = 71,
            .tokens_c = 29,
            .chunk = 19,
            .rewind = 64,
            .ratio = 8,
            .dim = 16,
        },
        .{
            .small_rows = 4096,
            .large_rows = 8192,
            .tokens_a = 10_243,
            .tokens_b = 263,
            .tokens_c = 131,
            .chunk = 127,
            .rewind = 256,
            .ratio = 8,
            .dim = 8,
        },
    };

    for (configs) |cfg| {
        const total = cfg.tokens_a + cfg.tokens_b + cfg.tokens_c;
        const spec: sss.LayerSpec = .{
            .layer_index = 5,
            .index_heads = 2,
            .index_dim = cfg.dim,
            .index_budget = 64,
            .index_ratio = cfg.ratio,
        };
        const g_small = try ring.validateGeometry(cfg.small_rows, cfg.ratio, 32, cfg.rewind);
        const g_large = try ring.validateGeometry(cfg.large_rows, cfg.ratio, 32, cfg.rewind);
        const raw = try makeBf16Rows(a, 77, total, cfg.dim);
        defer a.free(raw);

        var s1 = try rs.CompactRawRingState.init(a, spec, g_small);
        defer s1.deinit(a);
        var s_big = try rs.CompactRawRingState.init(a, spec, g_large);
        defer s_big.deinit(a);
        var s2 = try rs.CompactRawRingState.init(a, spec, g_small);
        defer s2.deinit(a);
        var acc: sss.ChunkedAccumulator = .{ .spec = spec, .compact_tail_only = true };
        defer acc.deinit(a);

        try feedRepeatingChunks(a, &s1, &acc, raw[0 .. @as(usize, cfg.tokens_a) * s1.row_bytes], cfg.tokens_a, cfg.chunk);
        const p1 = try s1.transferRing(a, &s_big, cfg.rewind);
        try t.expect(p1.logical_start <= cfg.tokens_a - cfg.rewind);
        try expectMatchesAccum(&s_big, &acc);
        try expectWindowMatchesHistory(&s_big, raw, p1.logical_start, cfg.tokens_a);

        // Self-transfer must remain a safe no-op.
        const p_self = try s_big.transferRing(a, &s_big, cfg.rewind);
        try t.expectEqual(cfg.tokens_a, p_self.logical_end);
        try expectMatchesAccum(&s_big, &acc);

        const seg_b_off = @as(usize, cfg.tokens_a) * s1.row_bytes;
        const seg_b_len = @as(usize, cfg.tokens_b) * s1.row_bytes;
        try feedRepeatingChunks(a, &s_big, &acc, raw[seg_b_off..][0..seg_b_len], cfg.tokens_b, 37);

        const pos_b = cfg.tokens_a + cfg.tokens_b;
        const p2 = try s_big.transferRing(a, &s2, cfg.rewind);
        try t.expect(p2.logical_start <= pos_b - cfg.rewind);
        try expectMatchesAccum(&s2, &acc);
        try expectWindowMatchesHistory(&s2, raw, p2.logical_start, pos_b);

        const seg_c_off = @as(usize, pos_b) * s1.row_bytes;
        const seg_c_len = @as(usize, cfg.tokens_c) * s1.row_bytes;
        try feedRepeatingChunks(a, &s2, &acc, raw[seg_c_off..][0..seg_c_len], cfg.tokens_c, 13);
        try expectMatchesAccum(&s2, &acc);
        const win_start = @max(p2.logical_start, total - cfg.small_rows);
        try expectWindowMatchesHistory(&s2, raw, win_start, total);
    }
}

test "CompactRawRingState: SSD snapshot roundtrip matches accumulator and rejects 1-byte corruption" {
    const a = t.allocator;
    const spec: sss.LayerSpec = .{
        .layer_index = 9,
        .index_heads = 4,
        .index_dim = 16,
        .index_budget = 64,
        .index_ratio = 8,
    };
    const g_src = try ring.validateGeometry(128, 8, 16, 16);
    const g_dst = try ring.validateGeometry(256, 8, 32, 16);
    const base = try makeBaseImage(a, 512);
    defer a.free(base);

    for ([_]u32{ 333, 256, 0 }) |tokens| {
        const extra: u32 = 21;
        const raw = try makeBf16Rows(a, 101 + tokens, tokens + extra, spec.index_dim);
        defer a.free(raw);

        var src = try rs.CompactRawRingState.init(a, spec, g_src);
        defer src.deinit(a);
        var acc: sss.ChunkedAccumulator = .{ .spec = spec, .compact_tail_only = true };
        defer acc.deinit(a);
        if (tokens > 0) try feedRepeatingChunks(a, &src, &acc, raw[0 .. @as(usize, tokens) * src.row_bytes], tokens, 13);

        const id = makeIdentity(spec, tokens, 16);
        const snap = try src.snapshotSection(a, base, id);
        defer a.free(snap);

        const acc_layers = [_]sss.LayerState{acc.view()};
        const ref_snap = try sss.encodeImage(a, true, base, id, &acc_layers, rs.compact_flags);
        defer a.free(ref_snap);
        try t.expectEqualSlices(u8, ref_snap, snap);

        var dec = try sss.decodeImage(a, true, snap, id, &.{spec});
        defer dec.deinit(a);
        try t.expectEqual(rs.compact_flags, dec.flags);
        try t.expect((dec.flags & sss.flag_compact_tail_only) != 0);
        try t.expect((dec.flags & sss.flag_has_pooled) != 0);

        var dst = try rs.CompactRawRingState.init(a, spec, g_dst);
        defer dst.deinit(a);
        const got_base = try dst.restoreFromSnapshot(a, snap, id);
        defer a.free(got_base);
        try t.expectEqualSlices(u8, base, got_base);
        try expectMatchesAccum(&dst, &acc);

        const extra_off = @as(usize, tokens) * dst.row_bytes;
        try feedRepeatingChunks(a, &dst, &acc, raw[extra_off..][0 .. @as(usize, extra) * dst.row_bytes], extra, 7);
        try expectMatchesAccum(&dst, &acc);
    }

    // 1-byte corruption sweep and non-compact flag refusal must leave destination state untouched.
    const tokens: u32 = 333;
    const raw = try makeBf16Rows(a, 211, tokens, spec.index_dim);
    defer a.free(raw);
    var src = try rs.CompactRawRingState.init(a, spec, g_src);
    defer src.deinit(a);
    try src.appendChunk(a, raw, tokens);
    const id = makeIdentity(spec, tokens, 16);
    const snap = try src.snapshotSection(a, base, id);
    defer a.free(snap);

    var sentinel = try rs.CompactRawRingState.init(a, spec, g_dst);
    defer sentinel.deinit(a);
    const init_raw = try makeBf16Rows(a, 9, 11, spec.index_dim);
    defer a.free(init_raw);
    try sentinel.appendChunk(a, init_raw, 11);
    const saved_ring = try a.dupe(u8, sentinel.raw_ring);
    defer a.free(saved_ring);
    const saved_pool = try a.dupe(u8, sentinel.pooled_rows.items);
    defer a.free(saved_pool);

    const probes = [_]usize{
        0,
        base.len - 1,
        base.len + 12,
        base.len + sss.header_bytes + 4,
        base.len + sss.header_bytes + sss.layer_desc_bytes,
        snap.len - sss.trailer_bytes - 1,
        snap.len - 1,
    };
    for (probes) |off| {
        const bad = try a.dupe(u8, snap);
        defer a.free(bad);
        bad[off] ^= 0x01;
        if (sentinel.restoreFromSnapshot(a, bad, id)) |unexpected_base| {
            a.free(unexpected_base);
            return error.TestUnexpectedResult;
        } else |_| {}
        try t.expectEqual(@as(u32, 11), sentinel.tokens);
        try t.expectEqual(@as(u32, 1), sentinel.pooled_blocks);
        try t.expectEqualSlices(u8, saved_ring, sentinel.raw_ring);
        try t.expectEqualSlices(u8, saved_pool, sentinel.pooled_rows.items);
    }

    var full_acc: sss.ChunkedAccumulator = .{ .spec = spec, .compact_tail_only = false };
    defer full_acc.deinit(a);
    try full_acc.appendChunk(a, raw, tokens);
    const full_layers = [_]sss.LayerState{full_acc.view()};
    const full_snap = try sss.encodeImage(a, true, base, id, &full_layers, sss.flag_has_pooled);
    defer a.free(full_snap);
    try t.expectError(error.CompactSnapshotFlagRequired, sentinel.restoreFromSnapshot(a, full_snap, id));
    try t.expectEqualSlices(u8, saved_ring, sentinel.raw_ring);
    try t.expectEqualSlices(u8, saved_pool, sentinel.pooled_rows.items);
}

test "CompactRawRingState: error paths fail closed without mutating state" {
    const a = t.allocator;
    const spec: sss.LayerSpec = .{
        .layer_index = 2,
        .index_heads = 2,
        .index_dim = 8,
        .index_budget = 32,
        .index_ratio = 8,
    };
    const bad_spec: sss.LayerSpec = .{
        .layer_index = 2,
        .index_heads = 0,
        .index_dim = 8,
        .index_budget = 32,
        .index_ratio = 8,
    };
    const g_ok = try ring.validateGeometry(32, 8, 8, 8);
    const g_r4 = try ring.validateGeometry(32, 4, 8, 8);

    try t.expectError(error.InvalidGeometry, rs.CompactRawRingState.init(a, bad_spec, g_ok));
    try t.expectError(error.IncompatibleIndexRatio, rs.CompactRawRingState.init(a, spec, g_r4));
    try t.expectError(error.UnalignedRingRows, ring.validateGeometry(30, 8, 0, 0));
    try t.expectError(error.ZeroIndexRatio, ring.validateGeometry(32, 0, 0, 0));
    try t.expectError(error.RingTooSmall, ring.validateGeometry(8, 8, 8, 0));

    var s = try rs.CompactRawRingState.init(a, spec, g_ok);
    defer s.deinit(a);
    const row = try makeBf16Rows(a, 1, 3, spec.index_dim);
    defer a.free(row);
    try s.appendChunk(a, row, 3);
    try t.expectError(error.LengthMismatch, s.appendChunk(a, row[0 .. row.len - 1], 3));
    try t.expectError(error.LengthMismatch, s.appendChunk(a, &.{0}, 0));
    try t.expectError(error.DimensionOverflow, s.appendChunk(a, &.{}, std.math.maxInt(u32)));
    try t.expectEqual(@as(u32, 3), s.tokens);

    const base = try makeBaseImage(a, 64);
    defer a.free(base);
    const wrong_id = makeIdentity(spec, 4, 8);
    try t.expectError(error.TokenPositionMismatch, s.snapshotSection(a, base, wrong_id));

    const spec_r4: sss.LayerSpec = .{
        .layer_index = 2,
        .index_heads = 2,
        .index_dim = 8,
        .index_budget = 32,
        .index_ratio = 4,
    };
    const spec_l9: sss.LayerSpec = .{
        .layer_index = 9,
        .index_heads = 2,
        .index_dim = 8,
        .index_budget = 32,
        .index_ratio = 8,
    };
    var dst_r4 = try rs.CompactRawRingState.init(a, spec_r4, g_r4);
    defer dst_r4.deinit(a);
    var dst_l9 = try rs.CompactRawRingState.init(a, spec_l9, g_ok);
    defer dst_l9.deinit(a);
    try t.expectError(error.IncompatibleIndexRatio, s.transferRing(a, &dst_r4, 0));
    try t.expectError(error.LayerGeometryMismatch, s.transferRing(a, &dst_l9, 0));

    const g_src = try ring.validateGeometry(40, 8, 8, 16);
    const g_tiny = try ring.validateGeometry(16, 8, 8, 0);
    var big = try rs.CompactRawRingState.init(a, spec, g_src);
    defer big.deinit(a);
    var tiny = try rs.CompactRawRingState.init(a, spec, g_tiny);
    defer tiny.deinit(a);
    const raw40 = try makeBf16Rows(a, 3, 40, spec.index_dim);
    defer a.free(raw40);
    try big.appendChunk(a, raw40, 40);
    @memset(tiny.raw_ring, 0xcd);
    try t.expectError(error.InsufficientDestinationCapacity, big.transferRing(a, &tiny, 16));
    for (tiny.raw_ring) |b| try t.expectEqual(@as(u8, 0xcd), b);

    try tiny.appendChunk(a, raw40[0 .. 20 * tiny.row_bytes], 20);
    const saved_big = try a.dupe(u8, big.raw_ring);
    defer a.free(saved_big);
    try t.expectError(error.InsufficientSourceCapacity, tiny.transferRing(a, &big, 20));
    try t.expectEqualSlices(u8, saved_big, big.raw_ring);

    // Partial buffer alias must fail with OverlappingBuffers without mutating destination bytes.
    var alias_dst: rs.CompactRawRingState = .{
        .spec = spec,
        .geom = g_tiny,
        .row_bytes = big.row_bytes,
        .raw_ring = big.raw_ring[0..tiny.raw_ring.len],
    };
    defer alias_dst.pooled_rows.deinit(a);
    try t.expectError(error.OverlappingBuffers, big.transferRing(a, &alias_dst, 0));
    try t.expectEqual(@as(u32, 0), alias_dst.tokens);
    try t.expectEqualSlices(u8, saved_big, big.raw_ring);
}
