const std = @import("std");
const MGT = @import("tokenizer/mgt.zig").MGT;
const Stream = @import("core/stream_context.zig").Stream;
const Pair = struct { question: []const u8, answer: ?[]const u8 = null, generated: []const u32 = &.{} };
const Record = extern struct { ids: [4]u16, target: u16, position: u16, assistant: u16, reserved: u16 = 0 };

pub fn main() !void {
    const alloc = std.heap.c_allocator;
    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    if (args.len != 3) return error.ExpectedVocabularyAndMode;
    var mgt = try MGT.init(alloc, &.{}, &.{}, null, .english);
    defer mgt.deinit();
    const file = try std.fs.cwd().openFile(args[1], .{});
    defer file.close();
    var buffered = std.io.bufferedReader(file.reader());
    try mgt.readVocab(buffered.reader(), try file.getEndPos());
    mgt.allow_dynamic_tokens = false;
    const vocab = mgt.vocabSize();
    if (vocab != 16384 or @sizeOf(Record) != 16) return error.InvalidLayout;
    var out = std.io.bufferedWriter(std.io.getStdOut().writer());
    const writer = out.writer();
    if (std.mem.eql(u8, args[2], "tokens")) {
        var bytes = std.ArrayList(u8).init(alloc);
        defer bytes.deinit();
        for (0..vocab) |id| {
            bytes.clearRetainingCapacity();
            try mgt.decode(&.{@intCast(id)}, &bytes);
            try writer.print("{s}\n", .{std.fmt.fmtSliceHexLower(bytes.items)});
        }
        try out.flush();
        return;
    }
    const prompt = std.mem.eql(u8, args[2], "prompt");
    if (!prompt and !std.mem.eql(u8, args[2], "pairs")) return error.UnknownMode;
    var input = std.io.bufferedReader(std.io.getStdIn().reader());
    const reader = input.reader();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var ids = std.ArrayList(u32).init(alloc);
    defer ids.deinit();
    while (try reader.readUntilDelimiterOrEofAlloc(a, '\n', 1 << 20)) |line| {
        defer _ = arena.reset(.retain_capacity);
        const pair = try std.json.parseFromSliceLeaky(Pair, a, line, .{ .ignore_unknown_fields = true });
        const text = try std.fmt.allocPrint(a, "User: {s}\nAssistant:", .{pair.question});
        ids.clearRetainingCapacity();
        try ids.append(MGT.SPECIAL_TOKENS.BOS);
        try mgt.encode(text, &ids);
        const n = ids.items.len;
        if (prompt) {
            for (pair.generated) |token| if (token >= vocab or token < 4) return error.InvalidToken;
            try ids.appendSlice(pair.generated);
            try writer.writeInt(u32, @intCast(ids.items.len), .little);
        } else {
            const answer = pair.answer orelse return error.MissingAnswer;
            try mgt.encode(try std.fmt.allocPrint(a, " {s}", .{answer}), &ids);
            try ids.append(MGT.SPECIAL_TOKENS.EOS);
        }
        const count = ids.items.len - @as(usize, @intFromBool(!prompt));
        if (count > 65535) return error.SequenceTooLong;
        var stream = try Stream.init(alloc);
        defer stream.deinit();
        for (0..count) |j| {
            const prefix = ids.items[0 .. j + 1];
            try stream.push(ids.items[j]);
            const rows = stream.resolve(prefix, vocab);
            var rec = Record{ .ids = undefined, .target = if (prompt) 0 else @intCast(ids.items[j + 1]), .position = @intCast(j), .assistant = @intFromBool(j + 1 >= n) };
            for (rows, &rec.ids) |row, *value| value.* = @intCast(row);
            try writer.writeAll(std.mem.asBytes(&rec));
        }
        if (prompt) try out.flush();
    }
    try out.flush();
}
