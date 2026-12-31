//! Host tests for compact QSA raw KV ring geometry, non-wrapping slices, and cross-ring restore plans.
const std = @import("std");
const t = std.testing;
const sss = @import("ssd_sparse_state.zig");
const ring = @import("qsa_raw_ring.zig");

fn fillRow(buf: []u8, row_bytes: usize, slot: u32, logical_pos: u32) void {
    const start = @as(usize, slot) * row_bytes;
    for (0..row_bytes) |i| {
        buf[start + i] = @truncate((logical_pos *% 131 +% @as(u32, @intCast(i)) *% 17) ^ (logical_pos >> 4));
    }
}

fn fillCanonicalHistory(a: std.mem.Allocator, tokens: u32, row_bytes: usize) ![]u8 {
    const buf = try a.alloc(u8, @as(usize, tokens) * row_bytes);
    for (0..tokens) |pos| fillRow(buf, row_bytes, @intCast(pos), @intCast(pos));
    return buf;
}

fn writeIntoRing(dst: []u8, ring_rows: u32, row_bytes: usize, history: []const u8, start: u32, end: u32) void {
    for (start..end) |pos| {
        const p: u32 = @intCast(pos);
        const slot = p % ring_rows;
        @memcpy(dst[@as(usize, slot) * row_bytes ..][0..row_bytes], history[@as(usize, p) * row_bytes ..][0..row_bytes]);
    }
}

fn expectLogicalRangeMatches(
    ring_buf: []const u8,
    ring_rows: u32,
    row_bytes: usize,
    history: []const u8,
    start: u32,
    end: u32,
) !void {
    for (start..end) |pos| {
        const p: u32 = @intCast(pos);
        const slot = p % ring_rows;
        const got = ring_buf[@as(usize, slot) * row_bytes ..][0..row_bytes];
        const want = history[@as(usize, p) * row_bytes ..][0..row_bytes];
        try t.expectEqualSlices(u8, want, got);
    }
}

fn segmentContainsRange(seg: ring.CopySegment, start: u32, end: u32) bool {
    const seg_end = @as(u64, seg.logical_start) + @as(u64, seg.len);
    return seg.logical_start <= start and @as(u64, end) <= seg_end;
}

test "QSA raw ring: exhaustive small geometries guarantee zero wrap for blocks and tails" {
    const ratios = [_]u32{ 1, 2, 3, 4, 5, 8 };
    const chunks = [_]u32{ 0, 1, 2, 3, 7, 16 };
    const rewinds = [_]u32{ 0, 1, 3, 4, 9 };
    for (ratios) |ratio| {
        for (chunks) |chunk| {
            for (rewinds) |rewind| {
                const min_rows = try ring.requiredRingRows(chunk, rewind, ratio);
                try t.expect(min_rows >= ratio);
                try t.expectEqual(@as(u32, 0), min_rows % ratio);
                const raw_need = @as(u64, chunk) + @as(u64, rewind) + @as(u64, ratio - 1);
                try t.expect(@as(u64, min_rows) >= raw_need);
                if (min_rows > ratio) {
                    try t.expect(@as(u64, min_rows - ratio) < raw_need);
                }

                for ([_]u32{ min_rows, min_rows + ratio }) |rows| {
                    const geom = try ring.validateGeometry(rows, ratio, chunk, rewind);
                    const blocks_in_ring = try geom.blockCount();
                    try t.expectEqual(rows / ratio, blocks_in_ring);
                    const total_blocks: u32 = blocks_in_ring * 3 + 2;
                    for (0..total_blocks) |b| {
                        const bi: u32 = @intCast(b);
                        const bs = try ring.blockSlice(geom, bi);
                        try t.expectEqual(ratio, bs.len);
                        try t.expect(bs.isContiguousIn(geom.ring_rows));
                        try t.expectEqual((bi * ratio) % geom.ring_rows, bs.start_slot);
                        for (0..ratio) |k| {
                            const logical = bi * ratio + @as(u32, @intCast(k));
                            try t.expectEqual(bs.start_slot + @as(u32, @intCast(k)), try geom.slotOf(logical));
                        }
                    }

                    const max_pos: u32 = rows * 3 + ratio + 1;
                    for (0..max_pos) |at| {
                        const pos: u32 = @intCast(at);
                        const ts = try ring.tailSlice(geom, pos);
                        const want_len = pos % ratio;
                        try t.expectEqual(want_len, ts.len);
                        try t.expect(ts.isContiguousIn(geom.ring_rows));
                        const tail_start = pos - want_len;
                        try t.expectEqual(tail_start % geom.ring_rows, ts.start_slot);
                        for (0..want_len) |k| {
                            const logical = tail_start + @as(u32, @intCast(k));
                            try t.expectEqual(ts.start_slot + @as(u32, @intCast(k)), try geom.slotOf(logical));
                        }
                    }
                }
            }
        }
    }
}

test "QSA raw ring: requiredRingRows handles exact edge values and rejects zero or overflow" {
    try t.expectEqual(@as(u32, 1), try ring.requiredRingRows(0, 0, 1));
    try t.expectEqual(@as(u32, 8), try ring.requiredRingRows(0, 0, 8));
    try t.expectEqual(@as(u32, 8), try ring.requiredRingRows(1, 0, 8));
    try t.expectEqual(@as(u32, 16), try ring.requiredRingRows(2, 0, 8));
    try t.expectEqual(@as(u32, 4100), try ring.requiredRingRows(4096, 0, 4));
    try t.expectEqual(@as(u32, 4168), try ring.requiredRingRows(4096, 64, 8));
    try t.expectEqual(@as(u32, 4), try ring.alignRingRows(0, 4));
    try t.expectEqual(@as(u32, 4104), try ring.alignRingRows(4096, 12));

    try t.expectError(error.ZeroIndexRatio, ring.requiredRingRows(16, 4, 0));
    try t.expectError(error.ZeroIndexRatio, ring.requiredRingRowsU64(16, 4, 0));
    try t.expectError(error.ZeroIndexRatio, ring.alignRingRows(16, 0));
    try t.expectError(error.ZeroIndexRatio, ring.validateGeometry(16, 0, 4, 0));

    try t.expectError(error.DimensionOverflow, ring.requiredRingRows(std.math.maxInt(u32), 0, 8));
    try t.expectError(error.DimensionOverflow, ring.requiredRingRows(std.math.maxInt(u32), std.math.maxInt(u32), 4));
    try t.expectError(error.DimensionOverflow, ring.requiredRingRows(0, std.math.maxInt(u32), 16));
    try t.expectError(error.DimensionOverflow, ring.requiredRingRowsU64(std.math.maxInt(u64), 1, 8));
    try t.expectError(error.DimensionOverflow, ring.requiredRingRowsU64(std.math.maxInt(u64) - 2, 0, 8));
    try t.expectEqual(std.math.maxInt(u64), try ring.requiredRingRowsU64(1, 0, std.math.maxInt(u64)));
    try t.expectError(error.DimensionOverflow, ring.requiredRingRowsU64(2, 0, std.math.maxInt(u64)));
    try t.expectError(error.DimensionOverflow, ring.alignRingRows(std.math.maxInt(u32), 8));

    const max_aligned = std.math.maxInt(u32) - (std.math.maxInt(u32) % 8);
    const edge_geom = try ring.validateGeometry(16, 8, 8, 0);
    const last_block = max_aligned / 8 - 1;
    const lbs = try ring.blockSlice(edge_geom, last_block);
    try t.expect(lbs.isContiguousIn(edge_geom.ring_rows));
    const max_full_block = std.math.maxInt(u32) / 8;
    _ = try ring.blockSlice(edge_geom, max_full_block);
    try t.expectError(error.DimensionOverflow, ring.blockSlice(edge_geom, max_full_block + 1));
    try t.expectError(error.DimensionOverflow, ring.blockSlice(edge_geom, std.math.maxInt(u32)));
    const edge3 = try ring.validateGeometry(9, 3, 3, 0);
    try t.expectError(error.DimensionOverflow, ring.blockSlice(edge3, std.math.maxInt(u32) / 3));
}

test "QSA raw ring: validateGeometry and restoreCopyPlan fail closed on invalid or undersized rings" {
    try t.expectError(error.RingTooSmall, ring.validateGeometry(4, 8, 0, 0));
    try t.expectError(error.UnalignedRingRows, ring.validateGeometry(10, 8, 0, 0));
    try t.expectError(error.UnalignedRingRows, ring.validateGeometry(13, 4, 4, 0));
    try t.expectError(error.RingTooSmall, ring.validateGeometry(8, 4, 8, 0));
    try t.expectError(error.RingTooSmall, ring.validateGeometry(12, 4, 8, 4));

    const src_r4 = try ring.validateGeometry(24, 4, 8, 8);
    const dst_r8 = try ring.validateGeometry(24, 8, 8, 8);
    try t.expectError(error.IncompatibleIndexRatio, ring.restoreCopyPlan(src_r4, dst_r8, 40, 4));

    const src_small = try ring.validateGeometry(12, 4, 4, 4);
    const dst_big = try ring.validateGeometry(24, 4, 4, 16);
    try t.expectError(error.InsufficientSourceCapacity, ring.restoreCopyPlan(src_small, dst_big, 40, 13));

    const src_big = try ring.validateGeometry(24, 4, 4, 16);
    const dst_small = try ring.validateGeometry(12, 4, 4, 4);
    try t.expectError(error.InsufficientDestinationCapacity, ring.restoreCopyPlan(src_big, dst_small, 40, 8));
    try t.expectError(error.InsufficientDestinationCapacity, ring.restoreCopyPlan(src_big, dst_small, 40, 6));
    try t.expectError(error.DimensionOverflow, ring.restoreCopyPlan(src_big, dst_small, 10, std.math.maxInt(u32)));
}

test "QSA raw ring: ring_src != ring_dst restore copy plan preserves exact bytes across wraps and flushes" {
    const a = t.allocator;
    const row_bytes: usize = 32;
    const history = try fillCanonicalHistory(a, 180, row_bytes);
    defer a.free(history);

    const pairs = [_]struct { ratio: u32, src_rows: u32, src_chunk: u32, dst_rows: u32, dst_chunk: u32, rewind: u32 }{
        .{ .ratio = 4, .src_rows = 12, .src_chunk = 0, .dst_rows = 16, .dst_chunk = 4, .rewind = 8 },
        .{ .ratio = 4, .src_rows = 12, .src_chunk = 4, .dst_rows = 16, .dst_chunk = 4, .rewind = 4 },
        .{ .ratio = 4, .src_rows = 16, .src_chunk = 4, .dst_rows = 12, .dst_chunk = 4, .rewind = 4 },
        .{ .ratio = 4, .src_rows = 24, .src_chunk = 8, .dst_rows = 16, .dst_chunk = 4, .rewind = 8 },
        .{ .ratio = 8, .src_rows = 24, .src_chunk = 8, .dst_rows = 32, .dst_chunk = 8, .rewind = 8 },
        .{ .ratio = 8, .src_rows = 40, .src_chunk = 8, .dst_rows = 24, .dst_chunk = 8, .rewind = 8 },
        .{ .ratio = 3, .src_rows = 18, .src_chunk = 6, .dst_rows = 15, .dst_chunk = 3, .rewind = 6 },
    };

    var saw_three_seg = false;
    var saw_zero_tail = false;
    for (pairs) |cfg| {
        const src_geom = try ring.validateGeometry(cfg.src_rows, cfg.ratio, cfg.src_chunk, cfg.rewind);
        const dst_geom = try ring.validateGeometry(cfg.dst_rows, cfg.ratio, cfg.dst_chunk, cfg.rewind);
        const src_ring = try a.alloc(u8, @as(usize, src_geom.ring_rows) * row_bytes);
        defer a.free(src_ring);
        const dst_ring = try a.alloc(u8, @as(usize, dst_geom.ring_rows) * row_bytes);
        defer a.free(dst_ring);

        for (0..120) |at| {
            const pos: u32 = @intCast(at);
            @memset(src_ring, 0xaa);
            @memset(dst_ring, 0x55);
            const live_start = if (pos > src_geom.ring_rows) pos - src_geom.ring_rows else 0;
            writeIntoRing(src_ring, src_geom.ring_rows, row_bytes, history, live_start, pos);

            const plan = try ring.restoreCopyPlan(src_geom, dst_geom, pos, cfg.rewind);
            if (plan.count == 3) saw_three_seg = true;
            if (pos > 0 and !plan.hasTail()) saw_zero_tail = true;
            try t.expect(plan.count <= ring.max_copy_segments);
            try t.expectEqual(pos % cfg.ratio, plan.tail_len);
            try t.expectEqual(pos - plan.tail_len, plan.tail_start);
            try t.expectEqual(pos - plan.logical_start, plan.total_rows);

            var cursor = plan.logical_start;
            for (plan.slice()) |seg| {
                try t.expect(seg.len > 0);
                try t.expectEqual(cursor, seg.logical_start);
                const src_s: ring.RingSlice = .{ .start_slot = seg.src_start, .len = seg.len };
                const dst_s: ring.RingSlice = .{ .start_slot = seg.dst_start, .len = seg.len };
                try t.expect(src_s.isContiguousIn(src_geom.ring_rows));
                try t.expect(dst_s.isContiguousIn(dst_geom.ring_rows));
                cursor += seg.len;
            }
            try t.expectEqual(pos, cursor);

            var b_start = plan.logical_start;
            while (b_start + cfg.ratio <= plan.tail_start) : (b_start += cfg.ratio) {
                var hits: usize = 0;
                for (plan.slice()) |seg| {
                    if (segmentContainsRange(seg, b_start, b_start + cfg.ratio)) hits += 1;
                }
                try t.expectEqual(@as(usize, 1), hits);
            }
            if (plan.hasTail()) {
                var tail_hits: usize = 0;
                for (plan.slice()) |seg| {
                    if (segmentContainsRange(seg, plan.tail_start, pos)) tail_hits += 1;
                }
                try t.expectEqual(@as(usize, 1), tail_hits);
            }

            try ring.applyCopyPlan(&plan, src_geom, dst_geom, src_ring, dst_ring, row_bytes);
            try expectLogicalRangeMatches(dst_ring, dst_geom.ring_rows, row_bytes, history, plan.logical_start, pos);

            const ts = try ring.tailSlice(dst_geom, pos);
            if (ts.len > 0) {
                const got_tail = dst_ring[@as(usize, ts.start_slot) * row_bytes ..][0 .. @as(usize, ts.len) * row_bytes];
                const want_tail = history[@as(usize, plan.tail_start) * row_bytes ..][0 .. @as(usize, ts.len) * row_bytes];
                try t.expectEqualSlices(u8, want_tail, got_tail);
            }

            // Append a chunk that crosses wrap boundaries and flushes newly completed pooled blocks.
            const flush_end = pos + cfg.dst_chunk;
            writeIntoRing(dst_ring, dst_geom.ring_rows, row_bytes, history, pos, flush_end);
            try expectLogicalRangeMatches(dst_ring, dst_geom.ring_rows, row_bytes, history, plan.logical_start, flush_end);
            const flushed_end_block = flush_end / cfg.ratio;
            var bi = plan.logical_start / cfg.ratio;
            while (bi < flushed_end_block) : (bi += 1) {
                const block_logical_start = bi * cfg.ratio;
                if (flush_end - block_logical_start <= dst_geom.ring_rows) {
                    const bs = try ring.blockSlice(dst_geom, bi);
                    const got_blk = dst_ring[@as(usize, bs.start_slot) * row_bytes ..][0 .. @as(usize, bs.len) * row_bytes];
                    const want_blk = history[@as(usize, block_logical_start) * row_bytes ..][0 .. @as(usize, bs.len) * row_bytes];
                    try t.expectEqualSlices(u8, want_blk, got_blk);
                }
            }
        }
    }
    try t.expect(saw_three_seg);
    try t.expect(saw_zero_tail);
}

test "QSA raw ring: applyCopyPlan fails closed on bad lengths, overlap, and corrupted segments" {
    const a = t.allocator;
    const row_bytes: usize = 16;
    const src_geom = try ring.validateGeometry(12, 4, 0, 8);
    const dst_geom = try ring.validateGeometry(16, 4, 4, 8);
    const src_ring = try a.alloc(u8, @as(usize, src_geom.ring_rows) * row_bytes);
    defer a.free(src_ring);
    const dst_ring = try a.alloc(u8, @as(usize, dst_geom.ring_rows) * row_bytes);
    defer a.free(dst_ring);
    @memset(src_ring, 0x11);
    @memset(dst_ring, 0xcd);

    const plan = try ring.restoreCopyPlan(src_geom, dst_geom, 39, 8);
    try t.expectEqual(@as(u8, 3), plan.count);
    try t.expectError(error.LengthMismatch, ring.applyCopyPlan(&plan, src_geom, dst_geom, src_ring[0 .. src_ring.len - 1], dst_ring, row_bytes));
    try t.expectError(error.LengthMismatch, ring.applyCopyPlan(&plan, src_geom, dst_geom, src_ring, dst_ring[0 .. dst_ring.len - 1], row_bytes));
    try t.expectError(error.InvalidGeometry, ring.applyCopyPlan(&plan, src_geom, dst_geom, src_ring, dst_ring, 0));

    var bad_plan = plan;
    bad_plan.segments[0].dst_start = 15;
    try t.expectError(error.RingWrapViolation, ring.applyCopyPlan(&bad_plan, src_geom, dst_geom, src_ring, dst_ring, row_bytes));
    for (dst_ring) |b| try t.expectEqual(@as(u8, 0xcd), b);

    const alias_buf = try a.alloc(u8, @as(usize, dst_geom.ring_rows) * row_bytes);
    defer a.free(alias_buf);
    @memset(alias_buf, 0x33);
    const same_plan = try ring.restoreCopyPlan(dst_geom, dst_geom, 39, 8);
    try ring.applyCopyPlan(&same_plan, dst_geom, dst_geom, alias_buf, alias_buf, row_bytes);
    for (alias_buf) |b| try t.expectEqual(@as(u8, 0x33), b);
    try t.expectError(
        error.OverlappingBuffers,
        ring.applyCopyPlan(&plan, src_geom, dst_geom, alias_buf[0..src_ring.len], alias_buf, row_bytes),
    );
}

test "QSA raw ring: sizing and constants cross-check with ssd_sparse_state" {
    try t.expectEqualStrings(sss.compact_raw_env_name, ring.compact_raw_env_name);
    try t.expectEqual(sss.flag_compact_tail_only, ring.flag_compact_tail_only);

    const q4: sss.LayerSpec = .{ .layer_index = 0, .index_heads = 1, .index_dim = 128, .index_budget = 512, .index_ratio = 4 };
    const geom_default = try ring.compactRingGeometry(q4, 256, 64);
    try t.expectEqual(@as(u32, 4096), geom_default.ring_rows);
    try t.expectEqual(try q4.compactRawRingBytes(4096), try ring.compactRawRingBytes(q4, 4096));
    try t.expectEqual(try q4.compactRawRingBytes(128), try ring.ringBytes(q4, geom_default.ring_rows));

    const geom_chunk4k = try ring.compactRingGeometry(q4, 4096, 0);
    try t.expectEqual(@as(u32, 4100), geom_chunk4k.ring_rows);
    try t.expectEqual(try q4.compactRawRingBytes(4100), try ring.ringBytes(q4, geom_chunk4k.ring_rows));

    const q12: sss.LayerSpec = .{ .layer_index = 1, .index_heads = 1, .index_dim = 64, .index_budget = 384, .index_ratio = 12 };
    const geom_q12 = try ring.compactRingGeometry(q12, 256, 64);
    try t.expectEqual(@as(u32, 4104), geom_q12.ring_rows);
    try t.expectEqual(@as(u32, 0), geom_q12.ring_rows % q12.index_ratio);
    try t.expect((try ring.ringBytes(q12, geom_q12.ring_rows)) >= (try q12.compactRawRingBytes(4096)));

    const bad_spec: sss.LayerSpec = .{ .layer_index = 0, .index_heads = 0, .index_dim = 128, .index_budget = 512, .index_ratio = 4 };
    try t.expectError(error.InvalidGeometry, ring.compactRawRingBytes(bad_spec, 4096));
    try t.expectError(error.InvalidGeometry, ring.compactRingGeometry(bad_spec, 256, 64));

    const huge_spec: sss.LayerSpec = .{
        .layer_index = 0,
        .index_heads = 1,
        .index_dim = std.math.maxInt(u32),
        .index_budget = std.math.maxInt(u32),
        .index_ratio = std.math.maxInt(u32),
    };
    try t.expectError(error.DimensionOverflow, ring.compactRawRingBytes(huge_spec, std.math.maxInt(u32)));
    try t.expectEqual(@as(u64, @as(u64, std.math.maxInt(u32)) * 2), try ring.rowBytes(huge_spec));
    try t.expectError(error.DimensionOverflow, ring.ringBytes(huge_spec, std.math.maxInt(u32)));
}
