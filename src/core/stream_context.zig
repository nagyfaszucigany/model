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

const EncodeRange = struct {
    tokens: []const u32,
    output: []i64,
    sequence_length: usize,
    vocabulary_size: usize,
    hits: usize = 0,
    failure: ?anyerror = null,

    fn run(self: *EncodeRange) void {
        const width = self.sequence_length;
        var begin: usize = 0;
        while (begin < self.tokens.len) : (begin += width) {
            const indices = self.output[begin * context.order ..][0 .. width * context.order];
            self.hits += encode(std.heap.c_allocator, self.tokens[begin..][0..width], self.vocabulary_size, indices) catch |err| {
                self.failure = err;
                return;
            };
        }
    }
};

pub fn encodeBatch(tokens: []const u32, sequence_length: usize, vocab: usize, output: []i64) !usize {
    if (sequence_length == 0 or tokens.len % sequence_length != 0 or output.len != tokens.len * context.order)
        return error.InvalidDimensions;
    const count = tokens.len / sequence_length;
    if (count == 0) return 0;
    var jobs: [8]EncodeRange = undefined;
    var threads: [8]?std.Thread = @splat(null);
    const workers = @min(count, jobs.len);
    for (0..workers) |worker| {
        const begin = (count * worker / workers) * sequence_length;
        const end = (count * (worker + 1) / workers) * sequence_length;
        jobs[worker] = .{
            .tokens = tokens[begin..end],
            .output = output[begin * context.order .. end * context.order],
            .sequence_length = sequence_length,
            .vocabulary_size = vocab,
        };
        if (worker + 1 < workers)
            threads[worker] = std.Thread.spawn(.{}, EncodeRange.run, .{&jobs[worker]}) catch null;
        if (threads[worker] == null) jobs[worker].run();
    }
    for (threads[0..workers]) |thread| if (thread) |handle| handle.join();
    var hits: usize = 0;
    for (jobs[0..workers]) |job| {
        if (job.failure) |failure| return failure;
        hits += job.hits;
    }
    return hits;
}
