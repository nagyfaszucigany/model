const std = @import("std");
const Tensor = @import("core/tensor.zig").Tensor;
const sfd = @import("optimizer/sfd.zig");
const allocator = std.heap.c_allocator;

const Control = extern struct {
    norm: f32,
    scale: f32,
    beta: f32,
    gamma: f32,
    damping: f32,
    epsilon: f32,
    trust: f32,
    floor: f32,
};

export fn dense_tensor_create(count: usize) ?*Tensor {
    if (count == 0) return null;
    const t = allocator.create(Tensor) catch return null;
    t.* = Tensor.init(allocator, &.{count}) catch {
        allocator.destroy(t);
        return null;
    };
    return t;
}

export fn dense_tensor_data(t: *Tensor) [*]f32 {
    return t.data.ptr;
}

export fn dense_tensor_destroy(t: *Tensor) void {
    t.deinit();
    allocator.destroy(t);
}

export fn dense_sfd_control(t: *const Tensor, out: *Control) c_int {
    const cfg = sfd.SFDConfig{};
    sfd.validateConfig(cfg) catch return 1;
    const norm = t.normL2() catch return 2;
    if (!std.math.isFinite(norm) or norm <= 0) return 3;
    out.* = .{ .norm = norm, .scale = @min(1.0, 1.0 / norm), .beta = cfg.beta1, .gamma = cfg.fisher_gamma, .damping = cfg.fisher_epsilon, .epsilon = cfg.eps, .trust = cfg.clip_threshold, .floor = cfg.weight_floor };
    return 0;
}

test "dense SFD uses the tensor norm and rejects invalid gradient blocks" {
    const t = dense_tensor_create(2) orelse return error.OutOfMemory;
    defer dense_tensor_destroy(t);
    const v = dense_tensor_data(t);
    v[0] = 3;
    v[1] = 4;
    var c: Control = undefined;
    try std.testing.expectEqual(@as(c_int, 0), dense_sfd_control(t, &c));
    try std.testing.expectEqual(@as(f32, 5), c.norm);
    try std.testing.expectEqual(@as(f32, 0.2), c.scale);
    v[0] = std.math.nan(f32);
    try std.testing.expect(dense_sfd_control(t, &c) != 0);
}
