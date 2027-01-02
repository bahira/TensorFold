//! Host test step for opt-in Qwen4 sparse-index state persistence and compact QSA raw ring planning.
const std = @import("std");

pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    const suite = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen4/ssd_sparse_state_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const ring_suite = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen4/qsa_raw_ring_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const state_suite = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen4/qsa_raw_ring_state_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = suite }));
    const run_ring = b.addRunArtifact(b.addTest(.{ .root_module = ring_suite }));
    const run_state = b.addRunArtifact(b.addTest(.{ .root_module = state_suite }));
    const step = b.step("test-qwen4-ssd-sparse-state-host", "Opt-in Qwen4 sparse-index SSD prompt image round-trip, raw ring contract, faults, and env refusals");
    step.dependOn(&run.step);
    step.dependOn(&run_ring.step);
    step.dependOn(&run_state.step);
    parent.dependOn(step);
}
