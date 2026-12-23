const std = @import("std");

pub const default_size: usize = 3;

pub fn parse(root: std.json.Value) !usize {
    const field = root.object.get("no_repeat_ngram_size") orelse return default_size;
    if (field == .null) return default_size;
    if (field != .integer or field.integer < 0) return error.InvalidNgramSize;
    return std.math.cast(usize, field.integer) orelse error.InvalidNgramSize;
}

pub fn mark(blocked: []bool, generated: []const u32, size: usize) void {
    @memset(blocked, false);
    if (size == 0 or generated.len < size) return;
    const prefix = generated[generated.len - (size - 1) ..];
    var windows = std.mem.window(u32, generated, size, 1);
    while (windows.next()) |window| {
        if (window.len != size) break;
        if (std.mem.eql(u32, window[0 .. size - 1], prefix)) blocked[window[size - 1]] = true;
    }
}

test "block only continuations that repeat an existing ngram" {
    var blocked: [12]bool = undefined;
    const tokens = [_]u32{ 4, 5, 6, 4, 5, 7, 4, 5 };
    mark(&blocked, &tokens, 3);
    for (blocked, 0..) |value, id| try std.testing.expectEqual(id == 6 or id == 7, value);
    mark(&blocked, &tokens, 1);
    for (blocked, 0..) |value, id| try std.testing.expectEqual(id >= 4 and id <= 7, value);
    mark(&blocked, &tokens, 0);
    for (blocked) |value| try std.testing.expect(!value);
    mark(&blocked, &.{ 4, 4, 4 }, 3);
    try std.testing.expect(blocked[4]);
    mark(&blocked, &.{ 4, 4 }, 3);
    try std.testing.expect(!blocked[4]);
    mark(&blocked, &tokens, std.math.maxInt(usize));
    for (blocked) |value| try std.testing.expect(!value);
}
