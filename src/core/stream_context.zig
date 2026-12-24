const std = @import("std");
const context = @import("context_embedding.zig");
const Ranker = @import("../ranker/ranker.zig").Ranker;
const SSI = @import("../index/ssi.zig").SSI;
const segment = 32;
const k = 6;

pub const Stream = struct {
    legacy: bool = false,
    index: SSI,
    ranker: Ranker,
    scratch: std.heap.ArenaAllocator,
    pending: [segment]u32 = undefined,
    query: [segment]u32 = undefined,
    candidates: [k][segment]u32 = undefined,
    scores: [k]f32 = undefined,
    count: usize = 0,
    seen: usize = 0,
    hits: usize = 0,
    selected: ?u32 = null,

    pub fn init(allocator: std.mem.Allocator) !Stream {
        return .{
            .index = SSI.init(allocator),
            .ranker = try Ranker.initTokenIndex(allocator, 4, 16, 42),
            .scratch = std.heap.ArenaAllocator.init(allocator),
        };
    }

    pub fn deinit(self: *Stream) void {
        self.index.deinit();
        self.ranker.deinit();
        self.scratch.deinit();
    }

    fn refresh(self: *Stream) !void {
        if (self.seen >= 2 * segment) {
            try self.index.addTokens(&self.pending, self.seen - 2 * segment, true);
            _ = self.scratch.reset(.retain_capacity);
            const tmp = self.scratch.allocator();
            const found = try self.index.retrieveTopK(&self.query, k, tmp);
            self.count = found.len;
            for (found, 0..) |candidate, i| {
                if (candidate.tokens.len != segment) return error.InvalidSegment;
                @memcpy(&self.candidates[i], candidate.tokens);
                self.scores[i] = try self.ranker.scoreRetrieved(candidate.tokens, &self.query, candidate.position, found, tmp);
                if (!std.math.isFinite(self.scores[i])) return error.InvalidScore;
            }
        }
        self.pending = self.query;
    }

    pub fn push(self: *Stream, token: u32) !void {
        self.query[self.seen % segment] = token;
        self.seen += 1;
        if (self.seen % segment == 0) try self.refresh();
        self.selected = null;
        if (self.count == 0) return;
        const offset = self.seen % segment;
        var best: f32 = 0;
        for (0..self.count) |c| {
            const history = &self.candidates[c];
            for (1..segment) |j| {
                if (history[j - 1] != token) continue;
                var len: usize = 1;
                while (len < j) : (len += 1) {
                    const previous = if (len < offset) self.query[offset - 1 - len] else self.pending[segment + offset - 1 - len];
                    if (history[j - 1 - len] != previous) break;
                }
                const value = @as(f32, @floatFromInt(len)) + 0.75 * self.scores[c];
                if (value > best) {
                    best = value;
                    self.selected = history[j];
                }
            }
        }
        if (self.selected != null) self.hits += 1;
    }

    pub fn resolve(self: *const Stream, prefix: []const u32, vocab: usize) context.Rows {
        var ids = context.addresses(prefix, vocab, self.legacy);
        if (self.selected) |id| {
            if (self.legacy or vocab <= 4) ids[3] = id else ids[3] = 4 + (ids[3] - 4 + id) % (vocab - 4);
        }
        return ids;
    }
};

pub fn encode(allocator: std.mem.Allocator, tokens: []const u32, vocab: usize, output: []i64) !usize {
    if (output.len != tokens.len * context.order) return error.InvalidDimensions;
    var stream = try Stream.init(allocator);
    defer stream.deinit();
    for (tokens, 0..) |t, i| {
        if (t >= vocab) return error.InvalidToken;
        try stream.push(t);
        const ids = stream.resolve(tokens[0 .. i + 1], vocab);
        for (ids, 0..) |row, b| output[i * context.order + b] = @intCast(row * context.order + b);
    }
    return stream.hits;
}
