const std = @import("std");

pub fn run(allocator: std.mem.Allocator, arguments: []const [:0]u8) !void {
    if (arguments.len > 2) return error.InvalidModalArguments;
    var environment = try std.process.getEnvMap(allocator);
    defer environment.deinit();
    if (arguments.len >= 1) {
        if (arguments[0].len == 0) return error.InvalidModalArguments;
        try environment.put("JAIDE_BENCH_RESUME_CHECKPOINT", arguments[0]);
    }
    if (arguments.len == 2) {
        if (arguments[1].len == 0) return error.InvalidModalArguments;
        try environment.put("JAIDE_BENCH_DATASET_PATH", arguments[1]);
    }

    return std.process.execve(allocator, &.{ "uv", "run", "--frozen", "jaide-bench" }, &environment);
}
