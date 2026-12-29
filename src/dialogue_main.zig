const std = @import("std");
const MGT = @import("tokenizer/mgt.zig").MGT;
const Stream = @import("core/stream_context.zig").Stream;
const Pair = struct { facts: []const u8 = "", question: []const u8, answer: ?[]const u8 = null, generated: []const u32 = &.{} };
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
    const knowledge = std.mem.eql(u8, args[2], "knowledge");
    const prompt = std.mem.eql(u8, args[2], "prompt");
    if (!knowledge and !prompt and !std.mem.eql(u8, args[2], "pairs")) return error.UnknownMode;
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
        if (knowledge) {
            try guidance(a, &mgt, pair, writer);
            try out.flush();
            continue;
        }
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

fn guidance(a: std.mem.Allocator, mgt: *MGT, pair: Pair, writer: anytype) !void {
    const crev = @import("core_relational/crev_pipeline.zig");
    const ESSO = @import("core_relational/esso_optimizer.zig").EntangledStochasticSymmetryOptimizer;
    if (pair.facts.len > 8192 or pair.question.len > 16384) return error.ContextTooLarge;
    var kernel = crev.ChaosCoreKernel.init(a);
    defer kernel.deinit();
    var graph = try crev.SelfSimilarRelationalGraph.init(a);
    defer graph.deinit();
    var cp = try crev.CREVPipeline.init(a, &kernel);
    defer cp.deinit();
    try cp.attachGraph(&graph);
    if (pair.facts.len > 0) _ = try cp.processInferenceText(pair.facts);
    _ = try cp.processInferenceText(pair.question);
    var optimizer = ESSO.initWithSeed(a, 0.1, 0.92, 32, 42);
    defer optimizer.deinit();
    if (cp.getKnowledgeGraphSize() > 0) {
        const best = try optimizer.optimize(&graph, null);
        defer a.destroy(best);
        defer best.deinit();
        var edges = graph.edges.valueIterator();
        while (edges.next()) |list| {
            for (list.items) |*edge| {
                const relation = edge.metadata.get("crev_relation") orelse continue;
                const updated = best.getEdgesConst(edge.source, edge.target) orelse continue;
                for (updated) |candidate| {
                    if (std.mem.eql(u8, relation, candidate.metadata.get("crev_relation") orelse continue)) {
                        edge.weight = (edge.weight + candidate.weight) * 0.5;
                        const src = best.getNodeConst(edge.source) orelse break;
                        const dst = best.getNodeConst(edge.target) orelse break;
                        edge.weight *= 0.9 + 0.1 * @cos(src.phase - dst.phase);
                        break;
                    }
                }
            }
        }
    }
    var buf: [8]crev.InferenceCue = undefined;
    const input = std.mem.trim(u8, pair.question, " \r\n\t");
    const start = if (std.mem.lastIndexOfAny(u8, input, ".!\n")) |at| at + 1 else 0;
    const query = std.mem.trim(u8, input[start..], " \r\n\t");
    const cues = try cp.findInferenceCues(if (query.len == 0) input else query, &buf);
    const Hint = struct { ids: []const u32, confidence: f64, direct: bool };
    var hints = std.ArrayList(Hint).init(a);
    for (cues) |cue| {
        var tokens = std.ArrayList(u32).init(a);
        try mgt.encode(try std.fmt.allocPrint(a, " {s}", .{cue.text}), &tokens);
        if (tokens.items.len > 0) try hints.append(.{ .ids = tokens.items, .confidence = cue.confidence, .direct = cue.direct });
    }
    const Link = struct { source: []const u32, target: []const u32, relation: []const u8, weight: f64 };
    var links = std.ArrayList(Link).init(a);
    var edges = graph.edges.valueIterator();
    while (edges.next()) |list| {
        for (list.items) |edge| {
            const relation = edge.metadata.get("crev_relation") orelse continue;
            const subject = graph.decodeInformation(edge.source) orelse continue;
            const object = graph.decodeInformation(edge.target) orelse continue;
            var src = std.ArrayList(u32).init(a);
            var dst = std.ArrayList(u32).init(a);
            try mgt.encode(try std.fmt.allocPrint(a, " {s}", .{subject}), &src);
            try mgt.encode(try std.fmt.allocPrint(a, " {s}", .{object}), &dst);
            if (src.items.len != 0 and dst.items.len != 0) try links.append(.{ .source = src.items, .target = dst.items, .relation = relation, .weight = edge.weight });
        }
    }
    try std.json.stringify(.{ .links = links.items, .relations = cp.getKnowledgeGraphSize(), .iterations = optimizer.current_iteration, .hints = hints.items }, .{}, writer);
    try writer.writeByte('\n');
}
