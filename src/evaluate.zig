const std = @import("std");
const InferenceServer = @import("api/inference_server.zig").InferenceServer;
const dataset = @import("distributed/mmap_token_dataset.zig");
const Dataset = dataset.MmapTokenDataset;
const MGT = @import("tokenizer/mgt.zig").MGT;
const Candidate = InferenceServer.Candidate;
const context = @import("core/context_embedding.zig");

const Accuracy = struct {
    samples: u64 = 0,
    top1_hits: u64 = 0,
    top5_hits: u64 = 0,
    top1: ?f64 = null,
    top5: ?f64 = null,

    fn add(self: *Accuracy, predicted: []const Candidate, target: u32) void {
        self.samples += 1;
        for (predicted, 0..) |entry, i| {
            if (entry.token == target) {
                self.top1_hits += @intFromBool(i == 0);
                self.top5_hits += 1;
                break;
            }
        }
        self.top1 = asFloat(self.top1_hits) / asFloat(self.samples);
        self.top5 = asFloat(self.top5_hits) / asFloat(self.samples);
    }
};

const Scores = struct {
    all: Accuracy = .{},
    whitespace: Accuracy = .{},
    non_whitespace: Accuracy = .{},
    punctuation: Accuracy = .{},
    morphemes: Accuracy = .{},
    content: Accuracy = .{},
    rare: Accuracy = .{},
    eos: Accuracy = .{},
    shuffled: Accuracy = .{},
    unigram: Accuracy = .{},
    repeat_last: Accuracy = .{},
    predicted_whitespace: u64 = 0,
    context_queries: u64 = 0,
    context_collisions: u64 = 0,
    output_rms: f64 = 0,
    cosine_margin: f64 = 0,
    prediction_mse: f64 = 0,
    zero_mse: f64 = 0,
    mean_target_mse: f64 = 0,
    last_token_mse: f64 = 0,
    unigram_mse: f64 = 0,
    shuffled_mse: f64 = 0,
};

fn asFloat(x: anytype) f64 {
    return @floatFromInt(x);
}

const Kind = enum { whitespace, punctuation, morphemes, content, eos };

fn classify(tokenizer: *const MGT, token: u32) !Kind {
    if (token == MGT.SPECIAL_TOKENS.EOS) return .eos;
    const value = tokenizer.byte_token_values.get(token);
    const text: []const u8 = if (value) |*v| @as(*const [1]u8, @ptrCast(v)) else tokenizer.id_to_token.get(token) orelse return error.InvalidToken;
    const surface = std.mem.trim(u8, text, " \t\r\n\x0b\x0c");
    if (surface.len == 0) return .whitespace;
    if (std.mem.indexOfNone(u8, surface, "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") == null) return .punctuation;
    if (tokenizer.prefixes.contains(surface) or tokenizer.suffixes.contains(surface) or tokenizer.roots.contains(surface)) return .morphemes;
    return .content;
}

fn width(data: *const Dataset) !usize {
    const size = try std.math.add(usize, @intCast(data.header.maximum_sequence_length), 1);
    if (size < 2 or data.payload.len % size != 0) return error.InvalidTokenCount;
    return size;
}

fn countTargets(data: *const Dataset, counts: ?[]u64, targets: ?*std.ArrayList(u32)) !usize {
    var windows = std.mem.window(u32, data.payload, try width(data), try width(data));
    var total: usize = 0;
    while (windows.next()) |window| {
        const length = try dataset.predictionLength(window);
        if (length == 0) continue;
        if (window[0] != MGT.SPECIAL_TOKENS.BOS) return error.MissingDocumentStart;
        const row = window[1 .. length + 1];
        for (row, 0..) |token, i| {
            if (token >= data.header.vocabulary_size or token == MGT.SPECIAL_TOKENS.BOS or (token == MGT.SPECIAL_TOKENS.EOS and i + 1 != row.len)) return error.InvalidToken;
            if (counts) |c| c[token] += 1;
        }
        if (targets) |t| try t.appendSlice(row);
        total += length;
    }
    if (total == 0) return error.EmptyDataset;
    return total;
}

fn sq(x: f64) f64 {
    return x * x;
}

fn targetRow(weights: []const f32, dim: usize, token: u32) []const f32 {
    return weights[@as(usize, token) * dim ..][0..dim];
}

pub fn main() !void {
    var gpa = std.heap.DebugAllocator(.{ .stack_trace_frames = 3 }){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);
    if (args.len != 4) {
        std.debug.print("jaide-evaluate <model.ckpt> <training.bin> <validation.bin>\n", .{});
        return error.InvalidArguments;
    }
    var server = try InferenceServer.init(allocator, .{ .require_api_key = false });
    defer server.deinit();
    try server.loadModel(args[1]);
    const state = server.state.?;
    const embedding = &state.embedding.?;
    const weights = state.frozen_target orelse return error.MissingFrozenTarget;
    const tokenizer = state.model.?.mgt.?;
    const vocab = embedding.vocab_size;
    const dim = embedding.dim;
    const cursor = state.cursor orelse return error.MissingTrainingCursor;
    var training = try Dataset.open(args[2], vocab);
    defer training.close();
    if (!std.mem.eql(u8, &training.digest, &cursor.dataset)) return error.TrainingDataMismatch;
    var validation = try Dataset.open(args[3], vocab);
    defer validation.close();
    if (std.mem.eql(u8, &validation.digest, &training.digest)) return error.ValidationDataMatchesTraining;
    const counts = try allocator.alloc(u64, vocab);
    defer allocator.free(counts);
    @memset(counts, 0);
    const train_size = try countTargets(&training, counts, null);
    var shuffled = std.ArrayList(u32).init(allocator);
    defer shuffled.deinit();
    const size = try countTargets(&validation, null, &shuffled);
    var generator = std.Random.DefaultPrng.init(42);
    generator.random().shuffle(u32, shuffled.items);
    const center = try allocator.alloc(f64, dim);
    defer allocator.free(center);
    @memset(center, 0);
    var unigram: [5]Candidate = undefined;
    var used: usize = 0;
    for (counts, 0..) |frequency, id| {
        if (frequency == 0) continue;
        const token: u32 = @intCast(id);
        const row = targetRow(weights, dim, token);
        for (center, row) |*c, x| c.* += asFloat(frequency) * x;
        const score = asFloat(frequency);
        if (used == unigram.len and unigram[used - 1].score >= score) continue;
        var index = @min(used, unigram.len - 1);
        while (index > 0 and unigram[index - 1].score < score) : (index -= 1) unigram[index] = unigram[index - 1];
        unigram[index] = .{ .token = token, .score = score };
        used = @min(used + 1, unigram.len);
    }
    for (center) |*c| c.* /= asFloat(train_size);
    const frequent = targetRow(weights, dim, unigram[0].token);
    var report = Scores{};
    const slots = try allocator.alloc(?u64, if (state.contextual) (context.order - 1) * vocab else 0);
    defer allocator.free(slots);
    @memset(slots, null);
    const stride = try width(&validation);
    var windows = std.mem.window(u32, validation.payload, stride, stride);
    while (windows.next()) |window| {
        var prediction = try InferenceServer.PredictionCursor.init(&server, allocator);
        defer prediction.deinit();
        const length = try dataset.predictionLength(window);
        for (0..length) |i| {
            const prefix = window[0 .. i + 1];
            const output = try prediction.advance(prefix);
            const target = window[i + 1];
            const other = shuffled.items[report.all.samples];
            var candidates: [5]Candidate = undefined;
            const best = try server.topPredictions(output, &candidates);
            if (best.len < 2) return error.InsufficientPredictions;
            report.all.add(best, target);
            report.unigram.add(unigram[0..used], target);
            report.repeat_last.add(&.{.{ .token = window[i], .score = 1 }}, target);
            report.shuffled.add(best, other);
            if (counts[target] <= 5) report.rare.add(best, target);
            const kind = try classify(tokenizer, target);
            if (kind != .whitespace) report.non_whitespace.add(best, target);
            if (try classify(tokenizer, best[0].token) == .whitespace) report.predicted_whitespace += 1;
            switch (kind) {
                inline else => |k| @field(report, @tagName(k)).add(best, target),
            }
            if (state.contextual) {
                const addresses = if (prediction.stream) |*stream| stream.resolve(prefix, vocab) else context.rows(prefix, vocab);
                const keys = context.fingerprints(prefix, false);
                for (1..context.order) |bank| {
                    var key = keys[bank];
                    if (bank == context.order - 1) {
                        if (prediction.stream) |*stream| {
                            if (stream.selected) |selected| key ^= (@as(u64, selected) + 1) *% 0x9e3779b97f4a7c15;
                        }
                    }
                    const slot = &slots[(bank - 1) * vocab + addresses[bank]];
                    if (slot.*) |old| {
                        if (old != key) report.context_collisions += 1;
                    } else slot.* = key;
                    report.context_queries += 1;
                }
            }
            const truth = targetRow(weights, dim, target);
            const last = targetRow(weights, dim, window[i]);
            const permuted = targetRow(weights, dim, other);
            var dot: f64 = 0;
            var xx: f64 = 0;
            var tt: f64 = 0;
            for (output, truth, 0..) |x, t, j| {
                const y: f64 = t;
                dot += @as(f64, x) * y;
                xx += sq(x);
                tt += sq(y);
                report.prediction_mse += sq(x - y);
                report.mean_target_mse += sq(center[j] - y);
                report.last_token_mse += sq(last[j] - y);
                report.unigram_mse += sq(frequent[j] - y);
                report.shuffled_mse += sq(@as(f64, x) - permuted[j]);
            }
            if (xx <= 0 or tt <= 0) return error.InvalidEmbedding;
            report.cosine_margin += dot / @sqrt(xx * tt) - best[@intFromBool(best[0].token == target)].score;
            report.output_rms += xx;
            report.zero_mse += tt;
        }
    }
    const elements = asFloat(size) * asFloat(dim);
    report.output_rms = @sqrt(report.output_rms / elements);
    report.cosine_margin /= asFloat(size);
    inline for (.{ "prediction_mse", "zero_mse", "mean_target_mse", "last_token_mse", "unigram_mse", "shuffled_mse" }) |field| @field(report, field) /= elements;
    const out = std.io.getStdOut().writer();
    try std.json.stringify(report, .{ .whitespace = .indent_2 }, out);
    try out.writeByte('\n');
}
