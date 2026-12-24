const std = @import("std");
const SSI = @import("../index/ssi.zig").SSI;
const Ranker = @import("../ranker/ranker.zig").Ranker;
const rsf = @import("../processor/rsf.zig");
const Tensor = @import("tensor.zig").Tensor;
const Stream = @import("stream_context.zig").Stream;
const LearnedEmbedding = @import("learned_embedding.zig").LearnedEmbedding;
const Allocator = std.mem.Allocator;
pub const capacity = 6;
pub const Suggestion = struct { token: u32, bonus: f64 };

pub const Recall = struct {
    memory: SSI,
    ranker: Ranker,
    labels: std.ArrayList(u32),
    model: *rsf.RSF,
    allocator: Allocator,
    state: rsf.RSFLatentState,

    pub fn init(allocator: Allocator, model: *rsf.RSF) !Recall {
        var ranker = try Ranker.init(allocator, 4, 16, 42, model);
        errdefer ranker.deinit();
        return .{
            .ranker = ranker,
            .memory = SSI.init(allocator),
            .labels = std.ArrayList(u32).init(allocator),
            .model = model,
            .allocator = allocator,
            .state = try rsf.RSFLatentState.init(allocator, model, 1),
        };
    }

    pub fn deinit(self: *Recall) void {
        self.state.deinit();
        self.labels.deinit();
        self.ranker.deinit();
        self.memory.deinit();
    }

    fn setState(self: *Recall, blocked: []const f32, logdet: f32) !void {
        const half = self.state.binding.dim;
        if (blocked.len != 2 * half or !std.math.isFinite(logdet)) return error.InvalidLatent;
        for (0..half) |i| {
            self.state.data.data[2 * i] = blocked[i];
            self.state.data.data[2 * i + 1] = blocked[i + half];
        }
        self.state.log_det = logdet;
    }

    pub fn gather(stream: *const Stream, prefix: []const u32, embedding: *const LearnedEmbedding, output: []f32) !void {
        if (prefix.len == 0 or output.len != embedding.dim or output.len % 4 != 0) return error.InvalidContextDimensions;
        const width = output.len / 4;
        for (stream.resolve(prefix, embedding.vocab_size), 0..) |row, b| {
            if (row >= embedding.vocab_size) return error.InvalidContextToken;
            const offset = row * output.len + b * width;
            @memcpy(output[b * width ..][0..width], embedding.weight.data[offset..][0..width]);
        }
    }

    pub fn ingest(self: *Recall, stream: *Stream, prompt: []const u32, embedding: *const LearnedEmbedding, tensor: *Tensor) !void {
        for (prompt, 0..) |token, i| {
            if (token >= embedding.vocab_size) return error.InvalidContextToken;
            try stream.push(token);
            const end = i + 1;
            if (end % 32 != 0 or end == prompt.len) continue;
            try gather(stream, prompt[0..end], embedding, tensor.data);
            var det: [1]f32 = undefined;
            try self.model.forwardWithLogDet(tensor, &det);
            try self.setState(tensor.data, det[0]);
            const context = prompt[end - 32 .. end];
            if (self.labels.items.len > 1) {
                var suggestions: [capacity]Suggestion = undefined;
                _ = try self.retrieve(context, tensor.data, prompt[end], &suggestions);
            }
            try self.memory.addLatent(self.model, &self.state, context, self.labels.items.len, true);
            try self.labels.append(prompt[end]);
        }
    }

    pub fn suggest(self: *Recall, prefix: []const u32, blocked: []const f32, logdet: f32, out: *[capacity]Suggestion) !usize {
        if (self.labels.items.len == 0) return 0;
        try self.setState(blocked, logdet);
        return self.retrieve(prefix, blocked, null, out);
    }

    fn retrieve(self: *Recall, prefix: []const u32, blocked: []const f32, actual: ?u32, out: *[capacity]Suggestion) !usize {
        const candidates = try self.memory.retrieveTopKLatent(blocked, self.state.log_det, capacity, self.allocator);
        defer {
            for (candidates) |*candidate| candidate.deinit(self.allocator);
            self.allocator.free(candidates);
        }
        var criteria: [capacity][4]f32 = undefined;
        var labels: [capacity]f32 = undefined;
        var n: usize = 0;
        for (candidates, 0..) |c, i| {
            const token = self.labels.items[@intCast(c.position)];
            const z = try self.ranker.criteriaVector(self.model, &self.state, prefix, c.tokens, c.position, &self.memory, self.allocator);
            if (actual) |truth| {
                criteria[i] = z;
                labels[i] = @floatFromInt(@intFromBool(token == truth));
                continue;
            }
            const suffix = @min(c.tokens.len, prefix.len);
            var matched: usize = 0;
            while (matched < suffix and prefix[prefix.len - 1 - matched] == c.tokens[c.tokens.len - 1 - matched]) matched += 1;
            if (matched == 0 or z[1] <= 0 or z[2] <= 0) continue;
            const score = try self.ranker.fusedFromZ(z, self.allocator);
            const confidence = @as(f64, @floatFromInt(@min(matched, 4))) / 4.0;
            out[n] = .{ .token = token, .bonus = confidence * score * z[1] * z[2] * 0.18 };
            n += 1;
        }
        if (actual != null and candidates.len > 1) try self.ranker.fitCriteria(criteria[0..candidates.len], labels[0..candidates.len], 1);
        return n;
    }
};
