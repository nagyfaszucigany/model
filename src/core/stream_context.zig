const std = @import("std");
const context = @import("context_embedding.zig");
const RankerConfig = @import("../ranker/ranker.zig").RankerConfig;
const stableHash = @import("io.zig").stableHash;
const SSI = @import("../index/ssi.zig").SSI;
const segment = 32;
const k = 6;
const inline_capacity = 128;
const seed: u64 = 42;

const Entry = struct {
    tokens: [segment]u32,
    grams: [4][segment]u64 = undefined,
    sorted_tokens: [segment]u32 = undefined,
    unique_count: usize = 0,
    token_hash: u64,
    signature: u64,
    position: usize,
    anchor: bool,
    next: ?usize,
};

const Bucket = struct {
    first: ?usize = null,
    newest: ?usize = null,
};

const Candidate = struct {
    entry: usize,
    score: f32,

    fn ascending(_: void, a: Candidate, b: Candidate) std.math.Order {
        return std.math.order(a.score, b.score);
    }
};

const Heap = std.PriorityQueue(Candidate, void, Candidate.ascending);

fn asFloat(value: usize) f32 {
    return @floatFromInt(value);
}

fn uniqueTokens(tokens: *[segment]u32) []const u32 {
    std.mem.sort(u32, tokens, {}, std.sort.asc(u32));
    var count: usize = 1;
    for (tokens[1..]) |token| {
        if (token != tokens[count - 1]) {
            tokens[count] = token;
            count += 1;
        }
    }
    return tokens[0..count];
}

fn positionsInBoth(a: []const u32, b: []const u32) usize {
    var i: usize = 0;
    var j: usize = 0;
    var count: usize = 0;
    while (i < a.len and j < b.len) {
        if (a[i] < b[j]) {
            i += 1;
        } else if (a[i] > b[j]) {
            j += 1;
        } else {
            count += 1;
            i += 1;
            j += 1;
        }
    }
    return count;
}

fn countMatches(lookup: []const u64, reference: []const u64) usize {
    var i: usize = 0;
    var matches: usize = 0;
    for (reference) |hash| {
        while (i < lookup.len and lookup[i] < hash) i += 1;
        if (i == lookup.len) break;
        if (lookup[i] == hash) matches += 1;
    }
    return matches;
}

fn fillHashes(tokens: *const [segment]u32, gram: usize, hashes: []u64) void {
    var window: [4]u32 = undefined;
    for (hashes, 0..) |*hash, i| {
        for (window[0..gram], tokens[i..][0..gram]) |*slot, token|
            slot.* = std.mem.nativeToLittle(u32, token);
        hash.* = stableHash(std.mem.sliceAsBytes(window[0..gram]), seed);
    }
}

pub const Stream = struct {
    legacy: bool = false,
    allocator: std.mem.Allocator,
    entries: [inline_capacity]Entry = undefined,
    extended: std.ArrayListUnmanaged(Entry) = .empty,
    buckets: [SSI.bucket_count]Bucket = @splat(.{}),
    occupied: u64 = 0,
    history_count: usize = 0,
    pending: [segment]u32 = undefined,
    query: [segment]u32 = undefined,
    candidates: [k][segment]u32 = undefined,
    scores: [k]f32 = undefined,
    count: usize = 0,
    seen: usize = 0,
    hits: usize = 0,
    selected: ?u32 = null,

    pub fn init(allocator: std.mem.Allocator) !Stream {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Stream) void {
        self.extended.deinit(self.allocator);
    }

    fn entry(self: *const Stream, index: usize) *const Entry {
        if (index < inline_capacity) return &self.entries[index];
        return &self.extended.items[index - inline_capacity];
    }

    fn insert(self: *Stream) !void {
        const position = self.seen - 2 * segment;
        const slot = SSI.bucketIndex(position);
        const bucket = &self.buckets[slot];
        const index = self.history_count;
        var item: Entry = .{
            .tokens = self.pending,
            .token_hash = SSI.hashTokens(&self.pending),
            .signature = SSI.computeMinHashSignature(&self.pending),
            .position = position,
            .anchor = SSI.computeAnchorHash(&self.pending, position) != 0,
            .next = bucket.newest,
        };
        item.sorted_tokens = item.tokens;
        item.unique_count = uniqueTokens(&item.sorted_tokens).len;
        for (&item.grams, 1..5) |*hashes, gram| {
            const windows = hashes[0 .. segment - gram + 1];
            fillHashes(&item.tokens, gram, windows);
            std.mem.sort(u64, windows, {}, std.sort.asc(u64));
        }
        if (index < inline_capacity) self.entries[index] = item else try self.extended.append(self.allocator, item);
        self.history_count += 1;
        if (bucket.first == null) {
            bucket.first = index;
            self.occupied |= @as(u64, 1) << @intCast(slot);
        } else {
            bucket.newest = index;
        }
    }

    fn consider(self: *const Stream, queue: *Heap, index: usize, query_hash: u64, query_signature: u64) !void {
        const item = self.entry(index);
        const score = SSI.computeFusedSimilarity(query_hash, query_signature, item.token_hash, item.signature);
        if (queue.count() == k and score <= queue.peek().?.score) return;
        try queue.add(.{ .entry = index, .score = score });
        if (queue.count() > k) _ = queue.remove();
    }

    fn retrieve(self: *const Stream, output: *[k]usize) !usize {
        var storage: [k + 1]Candidate = undefined;
        var fixed = std.heap.FixedBufferAllocator.init(std.mem.asBytes(&storage));
        var queue = Heap.init(fixed.allocator(), {});
        try queue.ensureTotalCapacityPrecise(storage.len);
        const hash = SSI.hashTokens(&self.query);
        const signature = SSI.computeMinHashSignature(&self.query);
        var occupied = self.occupied;
        while (occupied != 0) : (occupied &= occupied - 1) {
            const bucket = self.buckets[@ctz(occupied)];
            if (bucket.first) |index| try self.consider(&queue, index, hash, signature);
            var cursor = bucket.newest;
            while (cursor) |index| {
                try self.consider(&queue, index, hash, signature);
                cursor = self.entry(index).next;
            }
        }
        const count = queue.count();
        var i = count;
        while (queue.removeOrNull()) |candidate| {
            i -= 1;
            output[i] = candidate.entry;
        }
        return count;
    }

    fn scoreCandidates(self: *Stream, selected: []const usize) void {
        var total = [_]f32{0} ** k;
        var weight_sum: f32 = 0;
        for (1..5) |gram| {
            const windows = segment - gram + 1;
            const weight: f32 = 1 / asFloat(gram);
            weight_sum += weight;
            for (selected, 0..) |index, i| {
                const lookup = self.entry(index).grams[gram - 1][0..windows];
                var matches: usize = 0;
                for (selected) |reference| {
                    if (index == reference) continue;
                    matches += countMatches(lookup, self.entry(reference).grams[gram - 1][0..windows]);
                }
                const rate = asFloat(matches) / asFloat(windows * @max(selected.len - 1, 1));
                total[i] += weight * rate;
            }
        }

        var query = self.query;
        const query_unique = uniqueTokens(&query);
        for (selected, 0..) |index, i| {
            const candidate = self.entry(index);
            const unique = candidate.sorted_tokens[0..candidate.unique_count];
            var distance: usize = 0;
            var anchors: usize = 0;
            for (selected) |other| {
                const reference = self.entry(other);
                if (other == index or !reference.anchor) continue;
                anchors += 1;
                const d = @max(reference.position, candidate.position) - @min(reference.position, candidate.position);
                distance += @min(d, RankerConfig.PROXIMITY_SCALE);
            }
            const proximity = if (anchors == 0) 0 else 1 - std.math.clamp(asFloat(distance / anchors) / asFloat(RankerConfig.PROXIMITY_SCALE), 0, 1);
            const diversity = asFloat(unique.len) / asFloat(segment);
            const raw = total[i] / weight_sum + RankerConfig.DIVERSITY_WEIGHT * diversity + RankerConfig.PROXIMITY_WEIGHT * proximity;
            const z = (raw - RankerConfig.SCORE_SIGMOID_CENTER) / RankerConfig.SCORE_SIGMOID_WIDTH;
            const e = @exp(if (z >= 0) -z else z);
            const base = (if (z >= 0) @as(f32, 1) else e) / (1 + e);
            const common = positionsInBoth(unique, query_unique);
            const overlap = asFloat(common) / asFloat(@min(unique.len, query_unique.len));
            const jaccard = asFloat(common) / asFloat(unique.len + query_unique.len - common);
            self.scores[i] = std.math.clamp(base * RankerConfig.BASE_SCORE_WEIGHT + overlap * RankerConfig.OVERLAP_WEIGHT +
                jaccard * RankerConfig.JACCARD_WEIGHT, 0, 1);
            self.candidates[i] = candidate.tokens;
        }
    }

    fn refresh(self: *Stream) !void {
        if (self.seen >= 2 * segment) {
            try self.insert();
            var selected: [k]usize = undefined;
            self.count = try self.retrieve(&selected);
            self.scoreCandidates(selected[0..self.count]);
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
