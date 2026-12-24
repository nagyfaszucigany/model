const std = @import("std");
const net = std.net;
const mem = std.mem;
const fs = std.fs;
const Thread = std.Thread;
const Allocator = mem.Allocator;
const RSF = @import("../processor/rsf.zig").RSF;
const RSFLatentState = @import("../processor/rsf.zig").RSFLatentState;
const MGT = @import("../tokenizer/mgt.zig").MGT;
const SSI = @import("../index/ssi.zig").SSI;
const Tensor = @import("../core/tensor.zig").Tensor;
const ModelFormat = @import("../core/model_io.zig").ModelFormat;
const importModel = @import("../core/model_io.zig").importModel;
const LearnedEmbedding = @import("../core/learned_embedding.zig").LearnedEmbedding;
const core_relational = @import("../core_relational/mod.zig");
const ChaosCoreKernel = core_relational.ChaosCoreKernel;
const CREVPipeline = core_relational.CREVPipeline;
const crev = core_relational.crev_pipeline;
const crev_log = std.log.scoped(.crev);
const MAX_KNOWLEDGE_CUES = 8;
const EntangledStochasticSymmetryOptimizer = core_relational.EntangledStochasticSymmetryOptimizer;
const ReasoningOrchestrator = core_relational.ReasoningOrchestrator;
const SurpriseMemoryManager = core_relational.SurpriseMemoryManager;
const TemporalGraph = core_relational.TemporalGraph;
const SignalPropagationEngine = core_relational.SignalPropagationEngine;
const ZRuntime = core_relational.ZRuntime;
const SelfSimilarRelationalGraph = core_relational.SelfSimilarRelationalGraph;
const QuantumState = core_relational.QuantumState;
const FractalLPU = @import("../hw/accel/fractal_lpu.zig").FractalLPU;
const RelationalGraphProcessingUnit = core_relational.RelationalGraphProcessingUnit;
const VPU = core_relational.VPU;
const FNDSManager = core_relational.FNDSManager;
const PatternLocation = core_relational.PatternLocation;
const checkpoint_schema = @import("../distributed/checkpoint_envelope.zig");

const RESERVED_TOKEN_COUNT: usize = 4;
const DISTRIBUTED_CHECKPOINT_MAGIC = checkpoint_schema.MAGIC;
const ngram_filter = @import("ngram_filter.zig");
const context_embedding = @import("../core/context_embedding.zig");
const MAX_DISTRIBUTED_CHECKPOINT_FILE_SIZE: u64 = checkpoint_schema.MAX_BYTES;
const MAX_DISTRIBUTED_MODEL_DIM: u64 = 1 << 20;
const MAX_DISTRIBUTED_LAYER_COUNT: u64 = 1 << 20;
const MAX_DISTRIBUTED_VOCAB_SIZE: u64 = 1 << 24;
const MAX_DISTRIBUTED_GRAPH_NODES: u32 = 1 << 20;
const MAX_DISTRIBUTED_GRAPH_EDGES: u32 = 1 << 24;
const MAX_DISTRIBUTED_ID_LENGTH: u32 = 1 << 20;
const MAX_DISTRIBUTED_NODE_DATA_LENGTH: u32 = 1 << 24;

fn checkpointOpenReadFile(path: []const u8) !fs.File {
    if (fs.path.isAbsolute(path)) return fs.openFileAbsolute(path, .{ .mode = .read_only });
    return fs.cwd().openFile(path, .{ .mode = .read_only });
}

fn CheckpointReader(comptime ReaderType: type) type {
    return struct {
        inner: ReaderType,
        crc: std.hash.Crc32 = std.hash.Crc32.init(),

        const Self = @This();

        pub fn readByte(self: *Self) !u8 {
            const byte = try self.inner.readByte();
            self.crc.update(&.{byte});
            return byte;
        }

        pub fn readInt(self: *Self, comptime T: type, endian: std.builtin.Endian) !T {
            var bytes: [@sizeOf(T)]u8 = undefined;
            try self.inner.readNoEof(&bytes);
            self.crc.update(&bytes);
            return mem.readInt(T, &bytes, endian);
        }

        const VocabularyReader = std.io.Reader(*Self, ReaderType.Error, read);

        fn read(self: *Self, buffer: []u8) ReaderType.Error!usize {
            const count = try self.inner.read(buffer);
            self.crc.update(buffer[0..count]);
            return count;
        }

        pub fn readNoEof(self: *Self, buffer: []u8) !void {
            try self.inner.readNoEof(buffer);
            self.crc.update(buffer);
        }

        fn skip(self: *Self, length: usize) !void {
            var buffer: [4096]u8 = undefined;
            var remaining = length;
            while (remaining > 0) {
                const chunk = @min(remaining, buffer.len);
                try self.readNoEof(buffer[0..chunk]);
                remaining -= chunk;
            }
        }
    };
}

fn checkpointReadF32(reader: anytype) !f32 {
    const bits = try reader.readInt(u32, .little);
    const value: f32 = @bitCast(bits);
    if (!std.math.isFinite(value)) return error.InvalidCheckpointValue;
    return value;
}

fn checkpointForwardShadow(value: f32) f32 {
    const clamped = std.math.clamp(value, @as(f32, -65504.0), @as(f32, 65504.0));
    const shadow: f16 = @floatCast(clamped);
    return @floatCast(shadow);
}

fn checkpointReadF64(reader: anytype) !f64 {
    const bits = try reader.readInt(u64, .little);
    const value: f64 = @bitCast(bits);
    if (!std.math.isFinite(value)) return error.InvalidCheckpointValue;
    return value;
}

fn checkpointReadExpectedF32Array(reader: anytype, destination: []f32, nonnegative: bool) !void {
    const length = try reader.readInt(u64, .little);
    if (length != destination.len) return error.InvalidCheckpointWeights;
    if (comptime @import("builtin").cpu.arch.endian() == .little) {
        try reader.readNoEof(mem.sliceAsBytes(destination));
    } else {
        for (destination) |*value| value.* = @bitCast(try reader.readInt(u32, .little));
    }
    for (destination) |value| {
        if (!std.math.isFinite(value) or (nonnegative and value < 0.0)) return error.InvalidCheckpointValue;
    }
}

fn checkpointValidateExpectedF32Array(reader: anytype, expected_length: usize, nonnegative: bool) !void {
    const length = try reader.readInt(u64, .little);
    if (length != expected_length) return error.InvalidCheckpointWeights;
    var bytes: [16 * 1024]u8 = undefined;
    var offset: usize = 0;
    while (offset < expected_length) {
        const count: usize = @min(bytes.len / @sizeOf(f32), expected_length - offset);
        try reader.readNoEof(bytes[0 .. count * @sizeOf(f32)]);
        var index: usize = 0;
        while (index < count) : (index += 1) {
            const value: f32 = @bitCast(mem.readInt(u32, bytes[index * 4 ..][0..4], .little));
            if (!std.math.isFinite(value) or (nonnegative and value < 0.0)) return error.InvalidCheckpointValue;
        }
        offset += count;
    }
}

fn checkpointReadBoundedLength(reader: anytype, maximum: u32) !usize {
    const length = try reader.readInt(u32, .little);
    if (length > maximum) return error.InvalidCheckpointStructure;
    return @intCast(length);
}

fn graphId(reader: anytype, allocator: Allocator, prefix: []const u8) ![]u8 {
    const n = try checkpointReadBoundedLength(reader, MAX_DISTRIBUTED_ID_LENGTH);
    if (n == 0) return error.InvalidCheckpointStructure;
    const id = try allocator.alloc(u8, prefix.len + n);
    errdefer allocator.free(id);
    @memcpy(id[0..prefix.len], prefix);
    try reader.readNoEof(id[prefix.len..]);
    return id;
}

fn checkpointReadGraph(reader: anytype, graph: *SelfSimilarRelationalGraph, prefix: []const u8, modern: bool) !void {
    const nsir = @import("../core_relational/nsir_core.zig");
    const allocator = graph.allocator;
    const node_count = try reader.readInt(u32, .little);
    if (node_count > MAX_DISTRIBUTED_GRAPH_NODES) return error.InvalidCheckpointStructure;

    var node_index: u32 = 0;
    while (node_index < node_count) : (node_index += 1) {
        const id = try graphId(reader, allocator, prefix);
        defer allocator.free(id);
        if (graph.nodes.contains(id)) return error.InvalidCheckpointStructure;
        const data = try allocator.alloc(u8, try checkpointReadBoundedLength(reader, MAX_DISTRIBUTED_NODE_DATA_LENGTH));
        defer allocator.free(data);
        try reader.readNoEof(data);
        var values: [5]f64 = undefined;
        for (&values) |*value| value.* = try checkpointReadF64(reader);
        const Complex = std.math.Complex(f64);
        const qubit = nsir.Qubit{ .a = Complex.init(values[0], values[1]), .b = Complex.init(values[2], values[3]) };
        if (@abs(qubit.normSquared() - 1) > 1.0e-9) return error.InvalidCheckpointStructure;
        var node = try nsir.Node.init(allocator, id, data, qubit, values[4]);
        errdefer node.deinit();
        try graph.addNode(node);
    }

    const edge_group_count = try reader.readInt(u32, .little);
    if (edge_group_count > MAX_DISTRIBUTED_GRAPH_EDGES) return error.InvalidCheckpointStructure;

    var total_edges: u64 = 0;
    var group_index: u32 = 0;
    while (group_index < edge_group_count) : (group_index += 1) {
        const source = try graphId(reader, allocator, prefix);
        defer allocator.free(source);
        const target = try graphId(reader, allocator, prefix);
        defer allocator.free(target);
        const edge_count = try reader.readInt(u32, .little);
        if (edge_count == 0 or graph.hasEdge(source, target)) return error.InvalidCheckpointStructure;
        total_edges = std.math.add(u64, total_edges, edge_count) catch return error.InvalidCheckpointStructure;
        if (total_edges > MAX_DISTRIBUTED_GRAPH_EDGES) return error.InvalidCheckpointStructure;

        var edge_index: u32 = 0;
        while (edge_index < edge_count) : (edge_index += 1) {
            const weight = try checkpointReadF64(reader);
            const quality = try std.meta.intToEnum(nsir.EdgeQuality, try reader.readByte());
            const re = try checkpointReadF64(reader);
            const im = try checkpointReadF64(reader);
            const fd = try checkpointReadF64(reader);
            const relation_len = if (modern) try checkpointReadBoundedLength(reader, MAX_DISTRIBUTED_ID_LENGTH) else 0;
            const relation = try allocator.alloc(u8, relation_len);
            defer allocator.free(relation);
            try reader.readNoEof(relation);
            if (!std.unicode.utf8ValidateSlice(relation)) return error.InvalidCheckpointStructure;
            var edge = try nsir.Edge.init(allocator, source, target, quality, weight, std.math.Complex(f64).init(re, im), fd);
            if (relation.len > 0) edge.setMetadata("crev_relation", relation) catch |err| {
                edge.deinit();
                return err;
            };
            try graph.addEdge(source, target, edge);
        }
    }
}

fn loadDistributedCheckpoint(allocator: Allocator, path: []const u8, frozen_target: *?[]f32, contextual: *bool, streaming: *bool, graph: *SelfSimilarRelationalGraph, modern: *bool, causal: *bool, cursor: *?checkpoint_schema.TrainingCursor) !ModelFormat {
    const file = try checkpointOpenReadFile(path);
    defer file.close();

    const stat = try file.stat();
    if (stat.size < 8 + @sizeOf(u32) * 4) return error.InvalidCheckpointStructure;
    if (stat.size > MAX_DISTRIBUTED_CHECKPOINT_FILE_SIZE) return error.CheckpointTooLarge;

    const raw = try std.posix.mmap(null, @intCast(stat.size), std.posix.PROT.READ, .{ .TYPE = .PRIVATE }, file.handle, 0);
    defer std.posix.munmap(raw);
    const format = mem.readInt(u32, raw[8..12], .little);
    _ = try checkpoint_schema.validate(raw, DISTRIBUTED_CHECKPOINT_MAGIC, format);
    var buffered_reader = std.io.bufferedReader(file.reader());
    const base_reader = buffered_reader.reader();
    var reader = CheckpointReader(@TypeOf(base_reader)){ .inner = base_reader };

    var magic: [8]u8 = undefined;
    try reader.readNoEof(&magic);
    if (!mem.eql(u8, magic[0..], DISTRIBUTED_CHECKPOINT_MAGIC[0..])) return error.InvalidCheckpointMagic;
    if (try reader.readInt(u32, .little) != format) return error.InvalidCheckpointStructure;
    modern.* = format == checkpoint_schema.FORMAT_VERSION;
    const version = if (format == checkpoint_schema.FORMAT_VERSION) try reader.readInt(u32, .little) else format;
    if (!checkpoint_schema.supportedVersion(version)) return error.UnsupportedCheckpointVersion;
    if (try reader.readInt(u32, .little) != checkpoint_schema.ENDIAN_MARKER) return error.InvalidCheckpointStructure;

    const metadata = checkpoint_schema.readMetadata(&reader) catch |err| switch (err) {
        error.InvalidFloat, error.InvalidBoolean => return error.InvalidCheckpointStructure,
        else => return err,
    };
    if (!checkpoint_schema.validContext(version, metadata.model_dim, metadata.target_source_frozen)) return error.InvalidCheckpointModel;
    const model_dim_u64 = metadata.model_dim;
    const layer_count_u64 = metadata.layer_count;
    const vocab_size_u64 = metadata.vocab_size;
    const clip_min = metadata.clip_min;
    const clip_max = metadata.clip_max;

    if (model_dim_u64 == 0 or model_dim_u64 > MAX_DISTRIBUTED_MODEL_DIM or model_dim_u64 % 2 != 0) return error.InvalidCheckpointModel;
    if (layer_count_u64 == 0 or layer_count_u64 > MAX_DISTRIBUTED_LAYER_COUNT) return error.InvalidCheckpointModel;
    if (vocab_size_u64 == 0 or vocab_size_u64 > MAX_DISTRIBUTED_VOCAB_SIZE) return error.InvalidCheckpointVocabulary;
    if (!(clip_min < clip_max)) return error.InvalidCheckpointClipRange;

    const model_dim: usize = @intCast(model_dim_u64);
    const layer_count: usize = @intCast(layer_count_u64);
    const vocab_size: usize = @intCast(vocab_size_u64);
    if (metadata.global_step != metadata.rsf_optimizer_step) return error.InvalidOptimizerStep;
    if (format == checkpoint_schema.FORMAT_VERSION) {
        cursor.* = try checkpoint_schema.TrainingCursor.read(&reader);
        const u_len = try reader.readInt(u64, .little);
        if (u_len != 0 and u_len != vocab_size) return error.InvalidCheckpointStructure;
        try reader.skip(u_len * 4);
        try checkpointValidateExpectedF32Array(&reader, if (u_len == 0) 0 else model_dim, false);
    }
    const rsf_dim = model_dim / 2;
    const columns: usize = 2;
    const matrix_length = std.math.mul(usize, rsf_dim, columns) catch return error.InvalidCheckpointModel;
    const stack_length = std.math.mul(usize, matrix_length, layer_count) catch return error.InvalidCheckpointModel;
    const stack_state_bytes = std.math.mul(usize, stack_length, @sizeOf(f32) * 6) catch return error.InvalidCheckpointModel;
    const min_bytes = @as(u128, stack_state_bytes) + @as(u128, vocab_size) * model_dim * (if (metadata.target_source_frozen) @as(u64, 16) else 12);
    if (min_bytes > stat.size) return error.InvalidCheckpointStructure;

    const master_s = try allocator.alloc(f32, stack_length);
    defer allocator.free(master_s);
    const master_t = try allocator.alloc(f32, stack_length);
    defer allocator.free(master_t);
    try checkpointReadExpectedF32Array(&reader, master_s, false);
    try checkpointReadExpectedF32Array(&reader, master_t, false);
    try checkpointValidateExpectedF32Array(&reader, stack_length, false);
    try checkpointValidateExpectedF32Array(&reader, stack_length, false);
    const fisher_rows = std.math.mul(usize, rsf_dim, layer_count) catch return error.InvalidCheckpointModel;
    try checkpoint_schema.readRsFFisher(&reader, fisher_rows, null);
    try checkpoint_schema.readRsFFisher(&reader, fisher_rows, null);

    var model = try ModelFormat.init(allocator, "JAIDE Distributed Checkpoint", "Distributed trainer checkpoint");
    errdefer model.deinit();
    const rsf_ptr = try allocator.create(RSF);
    var rsf_committed = false;
    errdefer if (!rsf_committed) allocator.destroy(rsf_ptr);
    rsf_ptr.* = try RSF.initModel(allocator, rsf_dim, layer_count, .{ .clip_min = clip_min, .clip_max = clip_max }, false);
    if (format != checkpoint_schema.FORMAT_VERSION and std.math.isPowerOfTwo(model_dim)) {
        rsf_ptr.ctrl.?.cfg.allow_gpu = false;
        rsf_ptr.ctrl.?.oftb.legacy_negation = true;
    }
    model.setRSF(rsf_ptr);
    rsf_committed = true;
    for (rsf_ptr.ctrl.?.layers, 0..) |*layer, layer_index| {
        const start = layer_index * matrix_length;
        for (layer.s_weight.data, master_s[start .. start + matrix_length]) |*destination, source| destination.* = checkpointForwardShadow(source);
        for (layer.t_weight.data, master_t[start .. start + matrix_length]) |*destination, source| destination.* = checkpointForwardShadow(source);
        layer.clip_min = clip_min;
        layer.clip_max = clip_max;
    }
    rsf_ptr.ctrl.?.cfg.clip_min = clip_min;
    rsf_ptr.ctrl.?.cfg.clip_max = clip_max;

    const has_embedding = try reader.readByte();
    if (has_embedding != 1) return error.MissingCheckpointEmbedding;
    const embedding_vocab_u64 = try reader.readInt(u64, .little);
    const embedding_dim_u64 = try reader.readInt(u64, .little);
    if (try reader.readInt(u64, .little) != metadata.global_step or metadata.rsf_optimizer_step != metadata.global_step) return error.InvalidOptimizerStep;
    if (embedding_vocab_u64 != vocab_size_u64 or embedding_dim_u64 != model_dim_u64) return error.InvalidCheckpointEmbedding;
    const embedding_elements = std.math.mul(usize, vocab_size, model_dim) catch return error.InvalidCheckpointEmbedding;
    const embedding_state_bytes = std.math.mul(usize, embedding_elements, @sizeOf(f32) * 3) catch return error.InvalidCheckpointEmbedding;
    if (embedding_state_bytes > stat.size) return error.InvalidCheckpointStructure;
    model.embedding = try LearnedEmbedding.initStorage(allocator, vocab_size, model_dim);
    const embedding_weights = model.embedding.?.weight.data;
    try checkpointReadExpectedF32Array(&reader, embedding_weights, false);
    for (embedding_weights) |*weight| weight.* = checkpointForwardShadow(weight.*);
    try checkpointValidateExpectedF32Array(&reader, embedding_elements, false);
    try checkpointValidateExpectedF32Array(&reader, embedding_elements, true);

    const has_target_source = try reader.readByte();
    if (has_target_source != @intFromBool(metadata.target_source_frozen)) return error.InvalidCheckpointEmbedding;

    var target_weights: ?[]f32 = null;
    errdefer if (target_weights) |weights| allocator.free(weights);
    if (has_target_source == 1) {
        const target_vocab = try reader.readInt(u64, .little);
        const target_dim = try reader.readInt(u64, .little);
        if (target_vocab != vocab_size_u64 or target_dim != model_dim_u64) return error.InvalidCheckpointEmbedding;
        const weights = try allocator.alloc(f32, embedding_elements);
        target_weights = weights;
        try checkpointReadExpectedF32Array(&reader, weights, false);
        for (weights) |*weight| weight.* = checkpointForwardShadow(weight.*);
    }

    var nonce: [32]u8 = undefined;
    try reader.readNoEof(&nonce);
    try checkpointReadGraph(&reader, graph, "training/", modern.*);
    try checkpointReadGraph(&reader, graph, "knowledge/", modern.*);

    const tokenizer_length = try reader.readInt(u64, .little);
    if (tokenizer_length == 0 or tokenizer_length > stat.size) return error.InvalidCheckpointTokenizer;

    if (cursor.*) |c| {
        if (tokenizer_length > raw.len - 8) return error.InvalidCheckpointTokenizer;
        var digest: [32]u8 = undefined;
        std.crypto.hash.Blake3.hash(raw[raw.len - 8 - @as(usize, @intCast(tokenizer_length)) .. raw.len - 8], &digest, .{});
        if (!mem.eql(u8, &digest, &c.tokenizer)) return error.InvalidCheckpointTokenizer;
    }
    const tokenizer_ptr = try allocator.create(MGT);
    errdefer allocator.destroy(tokenizer_ptr);
    tokenizer_ptr.* = try MGT.init(allocator, &.{}, &.{}, null, .english);
    errdefer tokenizer_ptr.deinit();
    try tokenizer_ptr.readVocab(CheckpointReader(@TypeOf(base_reader)).VocabularyReader{ .context = &reader }, tokenizer_length);
    if (tokenizer_ptr.vocabSize() != vocab_size) return error.InvalidCheckpointVocabulary;
    if (try reader.readInt(u32, .little) != checkpoint_schema.TRAILER) return error.InvalidCheckpointTrailer;
    if (reader.crc.final() != try reader.inner.readInt(u32, .little)) return error.CheckpointChecksumMismatch;
    _ = reader.inner.readByte() catch |err| {
        if (err != error.EndOfStream) return err;
        try rsf_ptr.notifyWeightsChanged();
        model.setMGT(tokenizer_ptr);
        causal.* = version == checkpoint_schema.CAUSAL_VERSION;
        streaming.* = causal.* or version == checkpoint_schema.STREAM_VERSION;
        contextual.* = streaming.* or version == checkpoint_schema.CONTEXT_VERSION;
        frozen_target.* = target_weights;
        return model;
    };
    return error.TrailingCheckpointData;
}

fn isDistributedCheckpoint(path: []const u8) !bool {
    const file = try checkpointOpenReadFile(path);
    defer file.close();

    var magic: [8]u8 = undefined;
    const bytes_read = file.read(&magic) catch return error.InvalidCheckpointStructure;
    if (bytes_read != magic.len) return false;
    return mem.eql(u8, magic[0..], DISTRIBUTED_CHECKPOINT_MAGIC[0..]);
}

pub const ServerConfig = struct {
    port: u16 = 8080,
    host: []const u8 = "127.0.0.1",
    max_connections: u32 = 100,
    request_timeout_ms: u64 = 30000,
    batch_size: usize = 32,
    max_generated_tokens: usize = 1024,
    model_path: ?[]const u8 = null,
    dataset_path: ?[]const u8 = null,
    rate_limit_per_minute: u32 = 10,
    max_request_size_bytes: usize = 16 * 1024 * 1024,
    require_api_key: bool = true,
    num_worker_threads: u32 = 4,
    keep_alive_timeout_ms: u64 = 5000,
    esso_initial_temp: f64 = 100.0,
    esso_cooling_rate: f64 = 0.95,
    esso_max_iterations: usize = 10000,
};

const RateLimiter = struct {
    const RequestLog = std.ArrayList(i64);
    const window_seconds = 60;

    logs: std.StringHashMap(RequestLog),
    allocator: Allocator,
    mutex: Thread.Mutex = .{},
    max_requests: u32,
    last_cleanup: i64 = 0,

    fn init(allocator: Allocator, max_requests: u32) RateLimiter {
        return .{
            .logs = std.StringHashMap(RequestLog).init(allocator),
            .allocator = allocator,
            .max_requests = max_requests,
        };
    }

    fn deinit(self: *RateLimiter) void {
        var entries = self.logs.iterator();
        while (entries.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit();
        }
        self.logs.deinit();
    }

    fn checkAndRecord(self: *RateLimiter, ip_address: []const u8) !bool {
        const now = std.time.timestamp();
        const cutoff = now - window_seconds;

        self.mutex.lock();
        defer self.mutex.unlock();

        if (now - self.last_cleanup >= window_seconds) {
            var entries = self.logs.iterator();
            while (entries.next()) |entry| {
                const timestamps = entry.value_ptr.items;
                if (timestamps.len == 0 or timestamps[timestamps.len - 1] <= cutoff) {
                    const owned_key = entry.key_ptr.*;
                    entry.value_ptr.deinit();
                    self.logs.removeByPtr(entry.key_ptr);
                    self.allocator.free(owned_key);
                }
            }
            self.last_cleanup = now;
        }

        const result = try self.logs.getOrPut(ip_address);
        if (!result.found_existing) {
            errdefer _ = self.logs.remove(ip_address);
            result.key_ptr.* = try self.allocator.dupe(u8, ip_address);
            result.value_ptr.* = RequestLog.init(self.allocator);
        }

        const log = result.value_ptr;
        var start: usize = 0;
        while (start < log.items.len and log.items[start] <= cutoff) : (start += 1) {}
        if (start > 0) {
            const remaining = log.items[start..];
            mem.copyForwards(i64, log.items, remaining);
            log.shrinkRetainingCapacity(remaining.len);
        }

        if (log.items.len >= self.max_requests) return false;
        try log.append(now);
        return true;
    }
};

const Sampling = struct {
    top_k: usize = 1,
    temperature: f64 = 1,
    seed: u64 = 0,
    include_prompt: bool = true,
    fn parse(root: std.json.Value) !Sampling {
        var result = Sampling{};
        if (root.object.get("top_k")) |v| {
            if (v != .integer or v.integer < 1 or v.integer > 1024) return error.InvalidTopK;
            result.top_k = @intCast(v.integer);
        }
        if (root.object.get("temperature")) |v| {
            result.temperature = switch (v) {
                .integer => @floatFromInt(v.integer),
                .float => v.float,
                else => return error.InvalidTemperature,
            };
            if (!std.math.isFinite(result.temperature) or result.temperature <= 0) return error.InvalidTemperature;
        }
        if (root.object.get("seed")) |v| {
            if (v != .integer or v.integer < 0) return error.InvalidSeed;
            result.seed = @intCast(v.integer);
        }
        if (root.object.get("include_prompt_in_ngram")) |v| {
            if (v != .bool) return error.InvalidNgramSetting;
            result.include_prompt = v.bool;
        }
        return result;
    }
};

pub const InferenceRequest = struct {
    text: []const u8,
    max_tokens: ?usize = null,
    no_repeat_ngram_size: usize = ngram_filter.default_size,
    sampling: Sampling = .{},
    return_embeddings: bool = false,

    pub fn fromJson(allocator: Allocator, json: []const u8) !InferenceRequest {
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch return error.InvalidJson;
        defer parsed.deinit();

        const root = parsed.value;
        if (root != .object) return error.InvalidJson;

        const text_val = root.object.get("text") orelse return error.MissingTextField;
        if (text_val != .string) return error.InvalidTextField;

        const no_repeat_ngram_size = try ngram_filter.parse(root);
        var max_tokens: ?usize = null;
        if (root.object.get("max_tokens")) |mt| {
            if (mt != .null) {
                if (mt != .integer or mt.integer < 0) return error.InvalidMaxTokens;
                max_tokens = std.math.cast(usize, mt.integer) orelse return error.InvalidMaxTokens;
            }
        }

        var return_embeddings = false;
        if (root.object.get("return_embeddings")) |re| {
            if (re != .bool) return error.InvalidReturnEmbeddings;
            return_embeddings = re.bool;
        }

        const sampling = try Sampling.parse(root);
        return InferenceRequest{
            .text = try allocator.dupe(u8, text_val.string),
            .max_tokens = max_tokens,
            .no_repeat_ngram_size = no_repeat_ngram_size,
            .sampling = sampling,
            .return_embeddings = return_embeddings,
        };
    }

    pub fn deinit(self: *InferenceRequest, allocator: Allocator) void {
        allocator.free(self.text);
    }
};

pub const InferenceResponse = struct {
    tokens: []u32,
    text: ?[]const u8 = null,
    input_tokens: ?[]u32 = null,
    embeddings: ?[]f32 = null,
    processing_time_ms: f64,

    pub fn toJson(self: *const InferenceResponse, allocator: Allocator) ![]u8 {
        return std.json.stringifyAlloc(allocator, self, .{ .emit_null_optional_fields = false });
    }

    pub fn deinit(self: *InferenceResponse, allocator: Allocator) void {
        allocator.free(self.tokens);
        if (self.text) |t| {
            allocator.free(t);
        }
        if (self.input_tokens) |it| {
            allocator.free(it);
        }
        if (self.embeddings) |emb| {
            allocator.free(emb);
        }
    }
};

pub const HealthResponse = struct {
    status: []const u8 = "healthy",
    uptime_seconds: u64,
    model_loaded: bool,
    version: []const u8 = "1.0.0",

    pub fn toJson(self: *const HealthResponse, allocator: Allocator) ![]u8 {
        var list = std.ArrayList(u8).init(allocator);
        errdefer list.deinit();
        var writer = list.writer();

        try writer.writeAll("{");
        try writer.print("\"status\":\"{s}\",", .{self.status});
        try writer.print("\"uptime_seconds\":{d},", .{self.uptime_seconds});
        try writer.print("\"model_loaded\":{s},", .{if (self.model_loaded) "true" else "false"});
        try writer.print("\"version\":\"{s}\"", .{self.version});
        try writer.writeAll("}");

        return try list.toOwnedSlice();
    }
};

const ConnectionContext = struct {
    server: *InferenceServer,
    stream: net.Stream,
    client_addr: net.Address,
};

const latent_recall = @import("../core/latent_recall.zig");
const TokenSupport = struct {
    entries: [MAX_KNOWLEDGE_CUES + latent_recall.capacity]latent_recall.Suggestion = undefined,
    count: usize = 0,

    fn get(self: *const TokenSupport, token: u32) f64 {
        var bonus: f64 = 0;
        for (self.entries[0..self.count]) |entry| {
            if (entry.token == token) bonus = @max(bonus, entry.bonus);
        }
        return bonus;
    }
};

const KnowledgeGuidance = struct {
    entries: [MAX_KNOWLEDGE_CUES]struct { tokens: []u32, confidence: f64, direct: bool } = undefined,
    count: usize = 0,

    fn deinit(self: *KnowledgeGuidance, allocator: Allocator) void {
        for (self.entries[0..self.count]) |entry| allocator.free(entry.tokens);
    }

    fn completedAnswer(self: *const KnowledgeGuidance, generated: []const u32) bool {
        return self.count == 1 and self.entries[0].direct and std.mem.eql(u32, generated, self.entries[0].tokens);
    }

    fn nextTokenSupport(self: *const KnowledgeGuidance, generated: []const u32) TokenSupport {
        var support = TokenSupport{};
        for (self.entries[0..self.count]) |entry| {
            if (std.mem.indexOf(u32, generated, entry.tokens) != null) continue;
            var matched = @min(generated.len, entry.tokens.len - 1);
            while (matched > 0) : (matched -= 1) {
                if (std.mem.eql(u32, generated[generated.len - matched ..], entry.tokens[0..matched])) break;
            }
            const strength: f64 = if (entry.direct) (if (matched == 0) 1.0 else 2.0) else (if (matched == 0) 0.18 else 0.30);
            support.entries[support.count] = .{
                .token = entry.tokens[matched],
                .bonus = strength * entry.confidence,
            };
            support.count += 1;
        }
        return support;
    }
};

const LoadedInferenceState = struct {
    allocator: Allocator,
    model: ?ModelFormat = null,
    ssi: ?SSI = null,
    frozen_target: ?[]f32 = null,
    contextual: bool = false,
    streaming: bool = false,
    modern: bool = false,
    causal: bool = false,
    cursor: ?checkpoint_schema.TrainingCursor = null,
    embedding: ?LearnedEmbedding = null,
    nsir_graph: ?SelfSimilarRelationalGraph = null,
    chaos_kernel: ?ChaosCoreKernel = null,
    esso: ?EntangledStochasticSymmetryOptimizer = null,
    surprise_memory: ?SurpriseMemoryManager = null,
    temporal_graph: ?TemporalGraph = null,
    signal_engine: ?SignalPropagationEngine = null,
    z_runtime: ?*ZRuntime = null,
    fractal_lpu: ?FractalLPU = null,
    r_gpu: ?RelationalGraphProcessingUnit = null,
    vpu: ?VPU = null,
    fnds_manager: ?FNDSManager = null,
    crev_pipeline: ?CREVPipeline = null,

    fn deinit(self: *LoadedInferenceState) void {
        if (self.model) |*model| {
            model.deinit();
            self.model = null;
        }
        if (self.ssi) |*ssi| {
            ssi.deinit();
            self.ssi = null;
        }
        if (self.frozen_target) |weights| {
            self.allocator.free(weights);
            self.frozen_target = null;
        }
        if (self.embedding) |*embedding| {
            embedding.deinit();
            self.embedding = null;
        }
        if (self.crev_pipeline) |*pipeline| {
            pipeline.deinit();
            self.crev_pipeline = null;
        }
        if (self.fnds_manager) |*manager| {
            manager.deinit();
            self.fnds_manager = null;
        }
        if (self.vpu) |*vpu| {
            vpu.deinit();
            self.vpu = null;
        }
        if (self.signal_engine) |*engine| {
            engine.deinit();
            self.signal_engine = null;
        }
        if (self.temporal_graph) |*graph| {
            graph.deinit();
            self.temporal_graph = null;
        }
        if (self.surprise_memory) |*memory| {
            memory.deinit();
            self.surprise_memory = null;
        }
        if (self.esso) |*esso| {
            esso.deinit();
            self.esso = null;
        }
        if (self.chaos_kernel) |*kernel| {
            kernel.deinit();
            self.chaos_kernel = null;
        }
        if (self.nsir_graph) |*graph| {
            graph.deinit();
            self.nsir_graph = null;
        }
        if (self.z_runtime) |runtime| {
            runtime.deinit();
            self.z_runtime = null;
        }
        if (self.fractal_lpu) |*lpu| {
            lpu.deinit();
            self.fractal_lpu = null;
        }
        if (self.r_gpu) |*gpu| {
            gpu.deinit();
            self.r_gpu = null;
        }
    }
};

pub const InferenceServer = struct {
    allocator: Allocator,
    config: ServerConfig,
    state: ?*LoadedInferenceState = null,
    request_count: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    inference_mutex: Thread.Mutex = .{},
    start_time: i64,
    running: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    rate_limiter: RateLimiter,
    api_key: ?[]const u8,
    active_connections: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    pub fn init(allocator: Allocator, config: ServerConfig) !InferenceServer {
        if (config.num_worker_threads == 0 or config.max_connections == 0 or
            config.rate_limit_per_minute == 0 or config.batch_size == 0 or
            config.max_request_size_bytes < 4 or config.request_timeout_ms == 0 or
            config.keep_alive_timeout_ms == 0)
        {
            return error.InvalidServerConfiguration;
        }

        const api_key = if (config.require_api_key) blk: {
            const key = std.posix.getenv("JAIDE_API_KEY") orelse return error.ApiKeyRequired;
            if (key.len == 0) return error.ApiKeyRequired;
            break :blk try allocator.dupe(u8, key);
        } else null;
        errdefer if (api_key) |key| allocator.free(key);

        var model_path_owned: ?[]const u8 = null;
        if (config.model_path) |mp| {
            model_path_owned = try allocator.dupe(u8, mp);
        } else if (std.posix.getenv("JAIDE_MODEL_PATH")) |env_path| {
            model_path_owned = try allocator.dupe(u8, env_path);
        }

        var effective_config = config;
        if (model_path_owned) |mp| {
            effective_config.model_path = mp;
        }

        return InferenceServer{
            .allocator = allocator,
            .config = effective_config,
            .start_time = std.time.milliTimestamp(),
            .rate_limiter = RateLimiter.init(allocator, config.rate_limit_per_minute),
            .api_key = api_key,
        };
    }

    pub fn deinit(self: *InferenceServer) void {
        if (self.state) |state| {
            state.deinit();
            self.allocator.destroy(state);
        }
        if (self.api_key) |key| self.allocator.free(key);
        if (self.config.model_path) |path| self.allocator.free(path);
        self.rate_limiter.deinit();
    }

    pub fn loadModel(self: *InferenceServer, path: []const u8) !void {
        const staged = try self.allocator.create(LoadedInferenceState);
        errdefer self.allocator.destroy(staged);
        staged.* = .{ .allocator = self.allocator };
        errdefer staged.deinit();

        staged.nsir_graph = try SelfSimilarRelationalGraph.init(self.allocator);
        staged.model = if (try isDistributedCheckpoint(path))
            try loadDistributedCheckpoint(self.allocator, path, &staged.frozen_target, &staged.contextual, &staged.streaming, &staged.nsir_graph.?, &staged.modern, &staged.causal, &staged.cursor)
        else
            try importModel(path, self.allocator);

        staged.embedding = staged.model.?.embedding orelse return error.MissingModelEmbedding;
        staged.model.?.embedding = null;

        staged.ssi = SSI.init(self.allocator);

        const base_rsf = staged.model.?.rsf orelse return error.MissingRSFControl;
        const dim = (base_rsf.ctrl orelse return error.MissingRSFControl).dim;

        const tokenizer = staged.model.?.mgt orelse return error.MissingModelTokenizer;
        const source_vocab_size = tokenizer.vocabSize();
        if (source_vocab_size <= RESERVED_TOKEN_COUNT) return error.InvalidModelVocabulary;

        if (staged.embedding.?.vocab_size != source_vocab_size or staged.embedding.?.dim != dim * 2) return error.ModelEmbeddingShapeMismatch;
        tokenizer.allow_dynamic_tokens = false;

        staged.chaos_kernel = ChaosCoreKernel.init(self.allocator);
        staged.esso = EntangledStochasticSymmetryOptimizer.init(
            self.allocator,
            self.config.esso_initial_temp,
            self.config.esso_cooling_rate,
            self.config.esso_max_iterations,
        );
        staged.surprise_memory = SurpriseMemoryManager.init(self.allocator, &staged.chaos_kernel.?.storage, &staged.chaos_kernel.?.flow_analyzer);
        staged.temporal_graph = TemporalGraph.init(self.allocator);
        staged.signal_engine = SignalPropagationEngine.init(self.allocator, &staged.nsir_graph.?, &staged.chaos_kernel.?.flow_analyzer);

        staged.z_runtime = try ZRuntime.init(self.allocator);

        staged.fractal_lpu = FractalLPU.init(self.allocator, 65536, 1.5) catch null;
        staged.r_gpu = RelationalGraphProcessingUnit.init(self.allocator, 4, 4) catch null;

        staged.vpu = VPU.init(self.allocator) catch null;
        staged.fnds_manager = FNDSManager.init(self.allocator) catch null;
        staged.crev_pipeline = try CREVPipeline.init(self.allocator, &staged.chaos_kernel.?);
        try staged.crev_pipeline.?.attachGraph(&staged.nsir_graph.?);

        const model_path = try fs.cwd().realpathAlloc(self.allocator, path);
        defer self.allocator.free(model_path);
        const default_store_path = try std.fmt.allocPrint(self.allocator, "{s}.crev.json", .{model_path});
        defer self.allocator.free(default_store_path);
        const store_path = std.posix.getenv("JAIDE_CREV_STORE") orelse default_store_path;

        self.inference_mutex.lock();
        defer self.inference_mutex.unlock();

        const previous_pipeline = if (self.state) |state|
            if (state.crev_pipeline) |*pipeline| pipeline else null
        else
            null;
        if (previous_pipeline) |pipeline| {
            try pipeline.syncKnowledgeStore();
            try staged.crev_pipeline.?.inference_hooks.appendSlice(pipeline.inference_hooks.items);
        }
        try staged.crev_pipeline.?.openKnowledgeStore(store_path, previous_pipeline);

        if (self.state) |previous| {
            previous.deinit();
            self.allocator.destroy(previous);
        }
        self.state = staged;
    }

    pub fn start(self: *InferenceServer) !void {
        const address = try net.Address.parseIp(self.config.host, self.config.port);
        var server = address.listen(.{
            .reuse_address = true,
        }) catch |err| {
            std.debug.print("Failed to listen: {}\n", .{err});
            return err;
        };
        defer server.deinit();

        var pool: Thread.Pool = undefined;
        try pool.init(.{
            .allocator = self.allocator,
            .n_jobs = @intCast(self.config.num_worker_threads),
        });
        defer pool.deinit();
        self.running.store(true, .release);
        defer self.running.store(false, .release);

        std.debug.print("Security configuration:\n", .{});
        std.debug.print("   - API key auth: {s}\n", .{if (self.api_key != null) "ENABLED" else "DISABLED"});
        std.debug.print("   - Rate limiting: {d} requests/min per IP\n", .{self.config.rate_limit_per_minute});
        std.debug.print("   - Max request size: {d} bytes\n", .{self.config.max_request_size_bytes});
        std.debug.print("   - Worker threads: {d}\n", .{self.config.num_worker_threads});
        std.debug.print("\n", .{});
        std.debug.print("Inference server listening on {s}:{d}\n", .{ self.config.host, self.config.port });

        while (self.running.load(.acquire)) {
            var poll_fds = [_]std.posix.pollfd{.{
                .fd = server.stream.handle,
                .events = std.posix.POLL.IN,
                .revents = 0,
            }};
            if (try std.posix.poll(&poll_fds, 250) == 0) continue;
            if (!self.running.load(.acquire)) break;
            if (poll_fds[0].revents & std.posix.POLL.IN == 0) return error.ListenerFailed;
            const connection = try server.accept();

            if (self.active_connections.load(.monotonic) >= self.config.max_connections) {
                connection.stream.close();
                continue;
            }

            const ctx = self.allocator.create(ConnectionContext) catch {
                connection.stream.close();
                continue;
            };
            ctx.* = .{
                .server = self,
                .stream = connection.stream,
                .client_addr = connection.address,
            };

            _ = self.active_connections.fetchAdd(1, .monotonic);

            pool.spawn(handleConnectionWork, .{ctx}) catch {
                self.allocator.destroy(ctx);
                connection.stream.close();
                _ = self.active_connections.fetchSub(1, .monotonic);
                continue;
            };
        }
    }

    fn handleConnectionWork(ctx: *ConnectionContext) void {
        const server = ctx.server;
        defer {
            server.allocator.destroy(ctx);
            _ = server.active_connections.fetchSub(1, .monotonic);
        }

        server.handleStreamConnection(ctx.stream, ctx.client_addr) catch {};
    }

    pub fn stop(self: *InferenceServer) void {
        self.running.store(false, .seq_cst);
    }

    fn setReadTimeout(stream: net.Stream, timeout_ms: u64) !void {
        const tv = std.posix.timeval{
            .sec = @intCast(timeout_ms / 1000),
            .usec = @intCast((timeout_ms % 1000) * 1000),
        };
        try std.posix.setsockopt(stream.handle, std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, mem.asBytes(&tv));
    }

    fn handleStreamConnection(self: *InferenceServer, stream: net.Stream, client_addr: net.Address) !void {
        defer stream.close();

        var ip_addr = client_addr;
        ip_addr.setPort(0);
        var ip_buf: [128]u8 = undefined;
        const ip = try std.fmt.bufPrint(&ip_buf, "{}", .{ip_addr});

        var read_buf: [16 * 1024 + 1]u8 = undefined;
        var http_server = std.http.Server.init(.{ .stream = stream, .address = client_addr }, &read_buf);
        const timeout_ms = self.config.request_timeout_ms;
        const write_timeout = std.posix.timeval{
            .sec = @intCast(timeout_ms / 1000),
            .usec = @intCast((timeout_ms % 1000) * 1000),
        };
        try std.posix.setsockopt(stream.handle, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, mem.asBytes(&write_timeout));
        try setReadTimeout(stream, timeout_ms);

        while (self.running.load(.acquire)) {
            var request = http_server.receiveHead() catch |err| switch (err) {
                error.HttpConnectionClosing, error.HttpHeadersUnreadable => return,
                error.HttpHeadersOversize => {
                    try stream.writeAll("HTTP/1.1 431 Request Header Fields Too Large\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
                    return;
                },
                else => {
                    try stream.writeAll("HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
                    return;
                },
            };
            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const allocator = arena.allocator();

            const headers_len = request.head_end;
            const size_limit = self.config.max_request_size_bytes;
            const content_length = request.head.content_length orelse 0;
            if (headers_len >= read_buf.len or headers_len > size_limit or content_length > size_limit - headers_len) {
                try sendError(&request, allocator, "Request too large", .payload_too_large);
                return;
            }
            if (request.head.transfer_encoding != .none or request.head.transfer_compression != .identity) {
                try sendError(&request, allocator, "Unsupported request encoding", .bad_request);
                return;
            }
            if (request.head.expect) |expect| {
                if (!std.ascii.eqlIgnoreCase(expect, "100-continue")) {
                    try sendError(&request, allocator, "Unsupported expectation", .expectation_failed);
                    return;
                }
                request.head.expect = "100-continue";
            }

            const is_health = request.head.method == .GET and mem.eql(u8, request.head.target, "/v1/health");
            const is_inference = request.head.method == .POST and mem.eql(u8, request.head.target, "/v1/inference");
            const is_batch = request.head.method == .POST and mem.eql(u8, request.head.target, "/v1/batch_inference");
            if (!is_health and !is_inference and !is_batch) {
                try sendError(&request, allocator, "Endpoint not found", .not_found);
                return;
            }
            if (!is_health) {
                if (self.api_key) |expected| {
                    if (!checkAuthorization(&request, expected)) {
                        try sendError(&request, allocator, "Invalid or missing API key", .unauthorized);
                        return;
                    }
                }
                if (!try self.rate_limiter.checkAndRecord(ip)) {
                    try sendError(&request, allocator, "Rate limit exceeded", .too_many_requests);
                    return;
                }
            }

            try setReadTimeout(stream, timeout_ms);
            const reader = try request.reader();
            const body = try allocator.alloc(u8, @intCast(content_length));
            const body_read = reader.readAll(body) catch 0;
            if (body_read != body.len) {
                try sendError(&request, allocator, "Incomplete request body", .bad_request);
                return;
            }
            if (body.len == 0) {
                var empty: [1]u8 = undefined;
                _ = try reader.read(&empty);
            }

            if (is_health) {
                try self.handleHealth(&request, allocator);
            } else if (is_inference) {
                try self.handleInference(&request, body, allocator);
            } else {
                try self.handleBatchInference(&request, body, allocator);
            }
            if (!request.head.keep_alive or http_server.state != .ready) return;
            try setReadTimeout(stream, self.config.keep_alive_timeout_ms);
        }
    }

    fn constantTimeEqual(left: []const u8, right: []const u8) bool {
        if (left.len != right.len) return false;
        var difference: u8 = 0;
        var index: usize = 0;
        while (index < left.len) : (index += 1) {
            difference |= left[index] ^ right[index];
        }
        return difference == 0;
    }

    fn checkAuthorization(request: *std.http.Server.Request, expected_key: []const u8) bool {
        var headers = request.iterateHeaders();
        var authenticated = false;
        var found = false;
        while (headers.next()) |header| {
            if (!std.ascii.eqlIgnoreCase(header.name, "authorization")) continue;
            if (found) return false;
            found = true;
            const value = header.value;
            if (value.len <= 7 or !std.ascii.eqlIgnoreCase(value[0..6], "bearer")) continue;
            if (value[6] != ' ' and value[6] != '\t') continue;
            authenticated = constantTimeEqual(mem.trim(u8, value[7..], " \t"), expected_key);
        }
        return authenticated;
    }

    fn handleHealth(self: *InferenceServer, http: *std.http.Server.Request, allocator: Allocator) !void {
        const start_ms = self.start_time;
        const now_ms = std.time.milliTimestamp();
        const uptime_ms = now_ms - start_ms;
        const uptime_seconds: u64 = if (uptime_ms >= 0) @intCast(@divTrunc(uptime_ms, 1000)) else 0;

        self.inference_mutex.lock();
        const model_loaded = self.state != null;
        self.inference_mutex.unlock();

        const response = HealthResponse{
            .uptime_seconds = uptime_seconds,
            .model_loaded = model_loaded,
        };

        const json = try response.toJson(allocator);
        defer allocator.free(json);

        try sendJson(http, json, .ok, true);
    }

    fn handleInference(self: *InferenceServer, http: *std.http.Server.Request, body: []const u8, allocator: Allocator) !void {
        self.inference_mutex.lock();
        defer self.inference_mutex.unlock();

        if (self.state == null) {
            try sendError(http, allocator, "Model not loaded", .service_unavailable);
            return;
        }

        const start_time = std.time.milliTimestamp();

        var request = InferenceRequest.fromJson(allocator, body) catch {
            try sendError(http, allocator, "Invalid JSON request", .bad_request);
            return;
        };
        defer request.deinit(allocator);

        const max_new_tokens = request.max_tokens orelse 32;
        if (max_new_tokens > self.config.max_generated_tokens) {
            try sendError(http, allocator, "Requested token count exceeds server limit", .bad_request);
            return;
        }

        var tokens = std.ArrayList(u32).init(allocator);
        defer tokens.deinit();
        self.state.?.model.?.mgt.?.encode(request.text, &tokens) catch {
            try sendError(http, allocator, "Encoding failed", .internal_server_error);
            return;
        };

        const final_tokens = tokens.items;
        if (final_tokens.len == 0) {
            try sendError(http, allocator, "Input must contain at least one token", .bad_request);
            return;
        }

        self.processCrev(request.text) catch |err| {
            crev_log.warn("Inference knowledge ingestion failed: {s}", .{@errorName(err)});
            try sendError(http, allocator, "Knowledge ingestion failed", .internal_server_error);
            return;
        };

        var embeddings: ?[]f32 = null;
        defer if (embeddings) |emb| allocator.free(emb);

        if (self.state.?.model.?.rsf != null) {
            const dim = (self.state.?.model.?.rsf.?.ctrl orelse {
                try sendError(http, allocator, "RSF not initialized", .internal_server_error);
                return;
            }).dim;

            const last_token = final_tokens[final_tokens.len - 1 ..];
            var input_tensor = try self.state.?.embedding.?.forward(allocator, last_token, 1);
            defer input_tensor.deinit();

            self.state.?.model.?.rsf.?.forward(&input_tensor) catch {
                try sendError(http, allocator, "Forward pass failed", .internal_server_error);
                return;
            };

            if (self.state.?.ssi) |*ssi_idx| {
                if (self.state.?.model.?.rsf) |base_model| {
                    var latent_state = RSFLatentState.init(allocator, base_model, 1) catch null;
                    if (latent_state) |*state| {
                        defer state.deinit();
                        if (input_tensor.data.len >= dim * 2) {
                            for (0..dim) |d| {
                                state.data.data[d * 2] = input_tensor.data[d];
                                state.data.data[d * 2 + 1] = input_tensor.data[dim + d];
                            }
                            const is_anchor = (self.request_count.load(.monotonic) % 10 == 0);
                            ssi_idx.addLatent(base_model, state, final_tokens, self.request_count.load(.monotonic), is_anchor) catch {};
                        }
                    }
                }
            }

            if (self.state.?.nsir_graph) |*graph| {
                const tensor_bytes = std.mem.sliceAsBytes(input_tensor.data);
                _ = graph.encodeInformation(tensor_bytes) catch {};
            }

            if (self.state.?.fractal_lpu) |*fl| {
                if (self.state.?.nsir_graph) |*graph| {
                    var node_iter = graph.nodes.iterator();
                    while (node_iter.next()) |entry| {
                        const node = entry.value_ptr;
                        var hasher = std.hash.Wyhash.init(0);
                        hasher.update(node.id);
                        const node_hash = hasher.final();
                        fl.mapNode(node_hash, 1.0) catch {};
                    }
                    fl.balanceAllTiles();
                }
            }

            if (self.state.?.r_gpu) |*rg| {
                if (self.state.?.nsir_graph) |*graph| {
                    rg.distributeGraph(graph) catch {};
                }
            }

            if (self.state.?.esso) |*esso_opt| {
                if (self.state.?.nsir_graph) |*graph| {
                    if (self.state.?.chaos_kernel) |*kernel| {
                        var orchestrator = ReasoningOrchestrator.init(self.allocator, graph, esso_opt, kernel);
                        defer orchestrator.deinit();
                        var reasoning_cycles: usize = 1;
                        if (std.posix.getenv("JAIDE_REASONING_CYCLES")) |cycles_str| {
                            reasoning_cycles = std.fmt.parseInt(usize, cycles_str, 10) catch 1;
                        }
                        _ = orchestrator.runHierarchicalReasoning(reasoning_cycles) catch {};
                    }
                }
            }

            if (self.state.?.surprise_memory) |*sm| {
                const tensor_bytes = std.mem.sliceAsBytes(input_tensor.data);
                _ = sm.storeWithSurprise(tensor_bytes, null) catch {};
            }

            if (self.state.?.temporal_graph) |*tg| {
                const now_ns: i64 = @truncate(std.time.nanoTimestamp());
                if (self.state.?.nsir_graph) |*graph| {
                    var node_iter = graph.nodes.iterator();
                    while (node_iter.next()) |entry| {
                        const node = entry.value_ptr;
                        const qs = QuantumState.init(
                            node.qubit.a.re,
                            node.qubit.a.im,
                            node.qubit.b.re,
                            node.qubit.b.im,
                            node.phase,
                            0.0,
                        );
                        tg.addNodeAtTime(node.id, qs, now_ns) catch {};
                    }
                }
                const after_ns: i64 = @truncate(std.time.nanoTimestamp());
                tg.advanceTime(after_ns - now_ns);
            }

            if (self.state.?.signal_engine) |*se| {
                se.propagateStep() catch {};
            }

            if (self.state.?.z_runtime) |zr| {
                var name_buf: [64]u8 = undefined;
                const req_count = self.request_count.load(.monotonic);
                const var_name = std.fmt.bufPrint(&name_buf, "inf_{}", .{req_count}) catch "inf";
                _ = zr.createVariable(var_name, null) catch {};
            }

            if (self.state.?.vpu) |*v| {
                if (self.state.?.nsir_graph) |*graph| {
                    var graph_embeddings_opt = v.computeGraphEmbeddings(graph) catch null;
                    if (graph_embeddings_opt) |*embs| {
                        defer embs.deinit();
                        if (embs.items.len > 0) {
                            const req_count = self.request_count.load(.monotonic);
                            const theta: f64 = @as(f64, @floatFromInt(req_count % 314)) / 100.0;
                            const phi: f64 = @as(f64, @floatFromInt(req_count % 628)) / 100.0;
                            v.quantumVectorOps(embs.items, theta, phi);
                            if (embs.items.len >= 2) {
                                var sim_matrix_opt = v.computeSimilarityMatrix(embs.items) catch null;
                                if (sim_matrix_opt) |*sm| {
                                    defer {
                                        for (sm.items) |*row| row.deinit();
                                        sm.deinit();
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (self.state.?.fnds_manager) |*fm| {
                const tree_id_opt = fm.createTree(4, 3) catch null;
                if (tree_id_opt) |tid| {
                    const req_bytes = std.mem.sliceAsBytes(input_tensor.data);
                    var node_id_buf: [64]u8 = undefined;
                    const req_count = self.request_count.load(.monotonic);
                    const node_id = std.fmt.bufPrint(&node_id_buf, "inf_{d}", .{req_count}) catch "inf_node";
                    _ = fm.insertIntoTree(tid, node_id, req_bytes, 0) catch {};
                    fm.createIndex("inference_patterns") catch {};
                    const pattern_len = @min(req_bytes.len, 32);
                    if (pattern_len > 0) {
                        var loc = PatternLocation.init(
                            self.allocator,
                            tid,
                            0,
                            node_id,
                            0,
                            pattern_len,
                            1.0,
                        ) catch null;
                        if (loc) |*loc_val| {
                            var loc_added = false;
                            defer if (!loc_added) loc_val.deinit();
                            fm.addPatternToIndex("inference_patterns", req_bytes[0..pattern_len], loc_val.*) catch {};
                            loc_added = true;
                        }
                    }
                }
            }
        }

        var guidance = self.collectCrevGuidance(request.text, allocator) catch |err| {
            crev_log.warn("Inference knowledge lookup failed: {s}", .{@errorName(err)});
            try sendError(http, allocator, "Knowledge lookup failed", .internal_server_error);
            return;
        };
        defer guidance.deinit(allocator);
        const generated_tokens = self.generateTokens(allocator, final_tokens, max_new_tokens, request.no_repeat_ngram_size, &guidance, request.sampling, if (request.return_embeddings) &embeddings else null) catch {
            try sendError(http, allocator, "Generation failed", .internal_server_error);
            return;
        };
        defer allocator.free(generated_tokens);
        const generated_text = try self.decodeGeneratedText(allocator, generated_tokens);
        defer if (generated_text) |value| allocator.free(value);
        const input_tokens_copy = try allocator.dupe(u32, final_tokens);
        defer allocator.free(input_tokens_copy);
        _ = self.request_count.fetchAdd(1, .monotonic);

        const end_time = std.time.milliTimestamp();
        const processing_time = @as(f64, @floatFromInt(end_time - start_time));

        const response = InferenceResponse{
            .tokens = generated_tokens,
            .text = generated_text,
            .input_tokens = input_tokens_copy,
            .embeddings = embeddings,
            .processing_time_ms = processing_time,
        };
        const json = try response.toJson(allocator);
        defer allocator.free(json);

        try sendJson(http, json, .ok, true);
    }

    fn handleBatchInference(self: *InferenceServer, http: *std.http.Server.Request, body: []const u8, allocator: Allocator) !void {
        self.inference_mutex.lock();
        defer self.inference_mutex.unlock();

        if (self.state == null) {
            try sendError(http, allocator, "Model not loaded", .service_unavailable);
            return;
        }

        var batch_req = BatchInferenceRequest.fromJson(allocator, body) catch {
            try sendError(http, allocator, "Invalid JSON request", .bad_request);
            return;
        };
        defer batch_req.deinit(allocator);

        const max_gen_tokens = batch_req.max_tokens orelse 32;
        if (batch_req.texts.len == 0 or batch_req.texts.len > self.config.batch_size or
            max_gen_tokens > self.config.max_generated_tokens)
        {
            try sendError(http, allocator, "Batch size or token count is outside server limits", .bad_request);
            return;
        }

        var list = std.ArrayList(u8).init(allocator);
        errdefer list.deinit();
        var writer = list.writer();

        try writer.writeAll("{\"results\":[");

        var ti: usize = 0;
        while (ti < batch_req.texts.len) : (ti += 1) {
            if (ti > 0) try writer.writeAll(",");

            const batch_start_time = std.time.milliTimestamp();

            var tokens = std.ArrayList(u32).init(allocator);
            defer tokens.deinit();
            self.state.?.model.?.mgt.?.encode(batch_req.texts[ti], &tokens) catch {
                try writer.writeAll("{\"error\":\"Encoding failed\"}");
                continue;
            };

            if (tokens.items.len == 0) {
                try writer.writeAll("{\"error\":\"Input must contain at least one token\"}");
                continue;
            }

            self.processCrev(batch_req.texts[ti]) catch |err| {
                crev_log.warn("Batch knowledge ingestion failed: {s}", .{@errorName(err)});
                try writer.writeAll("{\"error\":\"Knowledge ingestion failed\"}");
                continue;
            };

            var embeddings: ?[]f32 = null;
            defer if (embeddings) |values| allocator.free(values);
            {
                const rsf_model = self.state.?.model.?.rsf.?;
                const dim = rsf_model.ctrl.?.dim;
                const last_token = tokens.items[tokens.items.len - 1 ..];
                var input_tensor = try self.state.?.embedding.?.forward(allocator, last_token, 1);
                defer input_tensor.deinit();
                rsf_model.forward(&input_tensor) catch {
                    try writer.writeAll("{\"error\":\"Forward pass failed\"}");
                    continue;
                };

                if (self.state.?.ssi) |*ssi_idx| {
                    if (self.state.?.model.?.rsf) |base_model| {
                        var latent_state = RSFLatentState.init(allocator, base_model, 1) catch null;
                        if (latent_state) |*state| {
                            defer state.deinit();
                            if (input_tensor.data.len >= dim * 2) {
                                for (0..dim) |d| {
                                    state.data.data[d * 2] = input_tensor.data[d];
                                    state.data.data[d * 2 + 1] = input_tensor.data[dim + d];
                                }
                                const is_anchor = (self.request_count.load(.monotonic) % 10 == 0);
                                ssi_idx.addLatent(base_model, state, tokens.items, self.request_count.load(.monotonic), is_anchor) catch {};
                            }
                        }
                    }
                }

                if (self.state.?.nsir_graph) |*graph| {
                    const tensor_bytes = std.mem.sliceAsBytes(input_tensor.data);
                    _ = graph.encodeInformation(tensor_bytes) catch {};
                }

                if (self.state.?.vpu) |*v| {
                    if (self.state.?.nsir_graph) |*graph| {
                        var graph_embeddings_opt = v.computeGraphEmbeddings(graph) catch null;
                        if (graph_embeddings_opt) |*embs| {
                            defer embs.deinit();
                            if (embs.items.len > 0) {
                                const req_count = self.request_count.load(.monotonic);
                                const theta: f64 = @as(f64, @floatFromInt(req_count % 314)) / 100.0;
                                const phi: f64 = @as(f64, @floatFromInt(req_count % 628)) / 100.0;
                                v.quantumVectorOps(embs.items, theta, phi);
                                if (embs.items.len >= 2) {
                                    var sim_matrix_opt = v.computeSimilarityMatrix(embs.items) catch null;
                                    if (sim_matrix_opt) |*sm| {
                                        defer {
                                            for (sm.items) |*row| row.deinit();
                                            sm.deinit();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (self.state.?.fnds_manager) |*fm| {
                    const tree_id_opt = fm.createTree(4, 3) catch null;
                    if (tree_id_opt) |tid| {
                        const req_bytes = std.mem.sliceAsBytes(input_tensor.data);
                        var node_id_buf: [64]u8 = undefined;
                        const req_count = self.request_count.load(.monotonic);
                        const node_id = std.fmt.bufPrint(&node_id_buf, "batch_{d}_{d}", .{ req_count, ti }) catch "batch_node";
                        _ = fm.insertIntoTree(tid, node_id, req_bytes, 0) catch {};
                        fm.createIndex("batch_inference_patterns") catch {};
                        const pattern_len = @min(req_bytes.len, 32);
                        if (pattern_len > 0) {
                            var loc = PatternLocation.init(
                                self.allocator,
                                tid,
                                0,
                                node_id,
                                0,
                                pattern_len,
                                1.0,
                            ) catch null;
                            if (loc) |*loc_val| {
                                var loc_added = false;
                                defer if (!loc_added) loc_val.deinit();
                                fm.addPatternToIndex("batch_inference_patterns", req_bytes[0..pattern_len], loc_val.*) catch {};
                                loc_added = true;
                            }
                        }
                    }
                }
            }

            var guidance = self.collectCrevGuidance(batch_req.texts[ti], allocator) catch |err| {
                crev_log.warn("Batch knowledge lookup failed: {s}", .{@errorName(err)});
                try writer.writeAll("{\"error\":\"Knowledge lookup failed\"}");
                continue;
            };
            defer guidance.deinit(allocator);
            const generated_tokens = self.generateTokens(allocator, tokens.items, max_gen_tokens, batch_req.no_repeat_ngram_size, &guidance, batch_req.sampling, if (batch_req.return_embeddings) &embeddings else null) catch {
                try writer.writeAll("{\"error\":\"Generation failed\"}");
                continue;
            };
            defer allocator.free(generated_tokens);
            const generated_text = try self.decodeGeneratedText(allocator, generated_tokens);
            defer if (generated_text) |value| allocator.free(value);
            _ = self.request_count.fetchAdd(1, .monotonic);

            const response = InferenceResponse{
                .tokens = generated_tokens,
                .input_tokens = tokens.items,
                .text = generated_text,
                .embeddings = embeddings,
                .processing_time_ms = @floatFromInt(std.time.milliTimestamp() - batch_start_time),
            };
            try std.json.stringify(response, .{ .emit_null_optional_fields = false }, writer);
        }

        try writer.writeAll("]}");

        const json = try list.toOwnedSlice();
        defer allocator.free(json);

        try sendJson(http, json, .ok, true);
    }

    pub fn registerInferenceHook(self: *InferenceServer, hook: crev.InferenceHook) !void {
        self.inference_mutex.lock();
        defer self.inference_mutex.unlock();
        const state = self.state orelse return error.ModelNotLoaded;
        const pipeline = if (state.crev_pipeline) |*value| value else return error.KnowledgePipelineUnavailable;
        try pipeline.registerInferenceHook(hook);
    }

    fn processCrev(self: *InferenceServer, text: []const u8) !void {
        const state = self.state orelse return error.ModelNotLoaded;
        const pipeline = if (state.crev_pipeline) |*value| value else return error.KnowledgePipelineUnavailable;
        const result = try pipeline.processInferenceText(text);
        crev_log.debug("Integrated {d} of {d} extracted relations; resolved {d} conflicts", .{
            result.triplets_integrated, result.triplets_extracted, result.conflicts_resolved,
        });
    }

    fn collectCrevGuidance(self: *InferenceServer, text: []const u8, allocator: Allocator) !KnowledgeGuidance {
        const state = self.state orelse return error.ModelNotLoaded;
        const pipeline = if (state.crev_pipeline) |*value| value else return error.KnowledgePipelineUnavailable;
        var cue_buffer: [MAX_KNOWLEDGE_CUES]crev.InferenceCue = undefined;
        const cues = try pipeline.findInferenceCues(text, &cue_buffer);

        var guidance = KnowledgeGuidance{};
        errdefer guidance.deinit(allocator);
        for (cues) |cue| {
            var tokens = std.ArrayList(u32).init(allocator);
            defer tokens.deinit();
            try state.model.?.mgt.?.encode(cue.text, &tokens);
            if (tokens.items.len == 0) continue;
            for (tokens.items) |token| {
                if (token < RESERVED_TOKEN_COUNT or token >= state.embedding.?.vocab_size) break;
            } else {
                guidance.entries[guidance.count] = .{
                    .tokens = try tokens.toOwnedSlice(),
                    .confidence = cue.confidence,
                    .direct = cue.direct,
                };
                guidance.count += 1;
            }
        }
        return guidance;
    }

    pub const PredictionCursor = struct {
        const Stream = @import("../core/stream_context.zig").Stream;
        const Decoder = @import("../processor/rsf.zig").CausalDecoder;
        server: *InferenceServer,
        allocator: Allocator,
        stream: ?Stream,
        decoder: ?Decoder,
        tensor: Tensor,
        original: []f32,
        position: usize = 0,

        pub fn init(server: *InferenceServer, allocator: Allocator) !PredictionCursor {
            const state = server.state orelse return error.ModelNotLoaded;
            const dim = state.embedding.?.dim;
            var tensor = try Tensor.init(allocator, &.{ 1, dim });
            errdefer tensor.deinit();
            var stream: ?Stream = if (state.streaming) try Stream.init(allocator) else null;
            errdefer if (stream) |*s| s.deinit();
            if (stream) |*s| s.legacy = !state.modern;
            var decoder: ?Decoder = if (state.causal) try Decoder.init(allocator, state.model.?.rsf.?) else null;
            errdefer if (decoder) |*d| d.deinit();
            return .{ .server = server, .allocator = allocator, .stream = stream, .decoder = decoder, .tensor = tensor, .original = try allocator.alloc(f32, dim) };
        }

        pub fn deinit(self: *PredictionCursor) void {
            self.allocator.free(self.original);
            if (self.decoder) |*d| d.deinit();
            if (self.stream) |*s| s.deinit();
            self.tensor.deinit();
        }

        pub fn advance(self: *PredictionCursor, prefix: []const u32) ![]const f32 {
            if (prefix.len <= self.position) return error.InvalidPredictionPrefix;
            const state = self.server.state.?;
            const embedding = &state.embedding.?;
            while (self.position < prefix.len) {
                const token = prefix[self.position];
                if (token >= embedding.vocab_size) return error.InvalidInferenceToken;
                self.position += 1;
                if (self.stream) |*s| try s.push(token);
                if (self.decoder == null and self.position != prefix.len) continue;
                if (self.stream) |*s| {
                    try latent_recall.Recall.gather(s, prefix[0..self.position], embedding, self.original);
                } else if (state.contextual) {
                    try context_embedding.gatherVersion(self.original, embedding.weight.data, prefix, !state.modern);
                } else {
                    @memcpy(self.original, embedding.weight.data[@as(usize, token) * embedding.dim ..][0..embedding.dim]);
                }
                if (self.decoder) |*d| {
                    try d.advance(self.original, self.tensor.data);
                } else {
                    @memcpy(self.tensor.data, self.original);
                    try state.model.?.rsf.?.forward(&self.tensor);
                    if (!self.server.inversionDriftPasses(self.allocator, self.original, embedding.dim, embedding.dim, self.tensor.data)) return error.InferenceInversionDrift;
                }
            }
            return self.tensor.data;
        }
    };

    fn generateTokens(
        self: *InferenceServer,
        allocator: Allocator,
        prompt_tokens: []const u32,
        max_count: usize,
        no_repeat_ngram_size: usize,
        guidance: *const KnowledgeGuidance,
        sampling: Sampling,
        embedding_out: ?*?[]f32,
    ) ![]u32 {
        const state = self.state.?;
        const embedding = &state.embedding.?;
        var prediction = try PredictionCursor.init(self, allocator);
        defer prediction.deinit();
        var generated = std.ArrayList(u32).init(allocator);
        errdefer generated.deinit();
        if (prompt_tokens.len == 0) return error.InvalidInferenceToken;
        var history = std.ArrayList(u32).init(allocator);
        defer history.deinit();
        try history.ensureTotalCapacity(try std.math.add(usize, try std.math.add(usize, prompt_tokens.len, 1), max_count));
        if (state.modern and prompt_tokens[0] != MGT.SPECIAL_TOKENS.BOS) history.appendAssumeCapacity(MGT.SPECIAL_TOKENS.BOS);
        history.appendSliceAssumeCapacity(prompt_tokens);
        var random = std.Random.DefaultPrng.init(sampling.seed);
        const candidates = try allocator.alloc(Candidate, sampling.top_k);
        defer allocator.free(candidates);
        const filter_active = no_repeat_ngram_size > 0;
        const blocked = try allocator.alloc(bool, if (filter_active) embedding.vocab_size else 0);
        defer allocator.free(blocked);
        for (0..max_count) |index| {
            const flow = try prediction.advance(history.items);
            if (index == 0) {
                if (embedding_out) |out| out.* = try allocator.dupe(f32, flow);
            }
            const support = guidance.nextTokenSupport(generated.items);
            if (filter_active) ngram_filter.mark(blocked, if (sampling.include_prompt) history.items else generated.items, no_repeat_ngram_size);
            const next_token = try self.selectTokenFromFlowState(flow, &support, blocked, candidates, sampling.temperature, random.random());
            if (next_token == MGT.SPECIAL_TOKENS.EOS) break;
            if (next_token == 0) {
                if (filter_active and std.mem.allEqual(bool, blocked[RESERVED_TOKEN_COUNT..], true)) break;
                return error.NoValidTokenCandidate;
            }
            try generated.append(next_token);
            if (guidance.completedAnswer(generated.items)) break;
            history.appendAssumeCapacity(next_token);
        }
        return generated.toOwnedSlice();
    }

    fn decodeGeneratedText(self: *InferenceServer, allocator: Allocator, tokens: []const u32) !?[]const u8 {
        if (tokens.len == 0) return null;
        var decoded = std.ArrayList(u8).init(allocator);
        defer decoded.deinit();
        try self.state.?.model.?.mgt.?.decode(tokens, &decoded);
        if (std.unicode.utf8ValidateSlice(decoded.items)) return try decoded.toOwnedSlice();

        var text = std.ArrayList(u8).init(allocator);
        errdefer text.deinit();
        var offset: usize = 0;
        while (offset < decoded.items.len) {
            const remaining = decoded.items[offset..];
            const width = std.unicode.utf8ByteSequenceLength(remaining[0]) catch 0;
            if (width > 0 and width <= remaining.len and std.unicode.utf8ValidateSlice(remaining[0..width])) {
                try text.appendSlice(remaining[0..width]);
                offset += width;
            } else {
                try text.appendSlice("\u{FFFD}");
                offset += 1;
            }
        }
        return try text.toOwnedSlice();
    }

    fn inversionDriftPasses(
        self: *InferenceServer,
        allocator: Allocator,
        source_row: []const f32,
        copy_len: usize,
        flow_width: usize,
        output: []const f32,
    ) bool {
        if (flow_width == 0 or output.len < flow_width) return false;
        const model = if (self.state.?.model) |*m| m else return false;
        const rsf = if (model.rsf) |*r| r else return false;
        var check = Tensor.init(allocator, &.{ 1, flow_width }) catch return false;
        defer check.deinit();
        if (check.data.len < flow_width) return false;
        @memcpy(check.data[0..flow_width], output[0..flow_width]);
        rsf.*.inverse(&check) catch return false;
        var max_drift: f64 = 0.0;
        var ref_square_sum: f64 = 0.0;
        var error_sq: f64 = 0;
        var peak: f64 = 0;
        var index: usize = 0;
        while (index < flow_width) : (index += 1) {
            const expected: f32 = if (index < copy_len and index < source_row.len) source_row[index] else 0.0;
            const observed: f32 = check.data[index];
            if (!std.math.isFinite(observed) or !std.math.isFinite(expected)) return false;
            const delta = @as(f64, observed) - @as(f64, expected);
            const magnitude = @abs(delta);
            error_sq += delta * delta;
            peak = @max(peak, @abs(expected));
            if (magnitude > max_drift) max_drift = magnitude;
            ref_square_sum += @as(f64, expected) * @as(f64, expected);
        }
        const rms_reference = @sqrt(ref_square_sum / @as(f64, @floatFromInt(flow_width)));
        const rms_error = @sqrt(error_sq / @as(f64, @floatFromInt(flow_width)));
        const relative: f64 = if (rsf.*.isGPUAvailable()) 0.005 else 0.0005;
        if (max_drift > 1e-6 + relative * peak or rms_error > 1e-7 + relative * rms_reference) return false;
        if (ref_square_sum > 0 and @sqrt(error_sq / ref_square_sum) > relative * 2) return false;
        for (check.data[0..flow_width], 0..) |observed, channel| {
            const expected = if (channel < copy_len and channel < source_row.len) source_row[channel] else 0;
            if (@abs(@as(f64, observed) - expected) > 1e-7 + relative * (@abs(expected) + rms_reference)) return false;
        }
        return true;
    }

    pub const Candidate = struct { token: u32, score: f64 };
    fn selectTokenFromFlowState(self: *InferenceServer, flow_state: []const f32, support: *const TokenSupport, blocked: []const bool, candidates: []Candidate, temperature: f64, random: std.Random) !u32 {
        const count = try self.rankTokens(flow_state, support, blocked, candidates);
        if (count == 0) return 0;
        if (count == 1) return candidates[0].token;
        const maximum = candidates[0].score;
        var sum: f64 = 0;
        for (candidates[0..count]) |*v| {
            v.score = @exp((v.score - maximum) / temperature);
            sum += v.score;
        }
        var draw = random.float(f64) * sum;
        for (candidates[0..count]) |v| {
            if (draw < v.score) return v.token;
            draw -= v.score;
        }
        return candidates[count - 1].token;
    }

    pub fn topPredictions(self: *InferenceServer, flow: []const f32, candidates: []Candidate) ![]const Candidate {
        if (self.state == null) return error.ModelNotLoaded;
        const count = try self.rankTokens(flow, &.{}, &.{}, candidates);
        return candidates[0..count];
    }

    fn rankTokens(self: *InferenceServer, flow_state: []const f32, support: *const TokenSupport, blocked: []const bool, candidates: []Candidate) !usize {
        if (self.state.?.embedding == null or candidates.len == 0) return 0;
        const source = &self.state.?.embedding.?;
        const width = source.dim;
        if (width == 0 or flow_state.len < width) return 0;
        if (source.vocab_size <= RESERVED_TOKEN_COUNT) return 0;

        const state_row = flow_state[0..width];
        var state_norm_sq: f64 = 0.0;
        for (state_row) |value| {
            if (!std.math.isFinite(value)) return 0;
            state_norm_sq += @as(f64, value) * @as(f64, value);
        }
        if (!(state_norm_sq > 0.0)) return 0;
        const state_norm = @sqrt(state_norm_sq);

        var count: usize = 0;
        var token_index: usize = if (self.state.?.modern) MGT.SPECIAL_TOKENS.EOS else RESERVED_TOKEN_COUNT;
        while (token_index < source.vocab_size) : (token_index += 1) {
            if (blocked.len != 0 and blocked[token_index]) continue;
            const row_start = token_index * width;
            const row_end = row_start + width;
            const weights = self.state.?.frozen_target orelse source.weight.data;
            if (row_end > weights.len) return error.InvalidModelEmbedding;
            const candidate_row = weights[row_start..row_end];

            var dot: f64 = 0.0;
            var candidate_norm_sq: f64 = 0.0;
            var row_finite = true;
            const vec_len = candidate_row.len - (candidate_row.len % 4);
            var dot_vec: @Vector(4, f64) = @splat(0.0);
            var norm_vec: @Vector(4, f64) = @splat(0.0);
            var scan: usize = 0;
            while (scan < vec_len) : (scan += 4) {
                const block_f32: @Vector(4, f32) = candidate_row[scan..][0..4].*;
                const state_f32: @Vector(4, f32) = state_row[scan..][0..4].*;
                const block: @Vector(4, f64) = @floatCast(block_f32);
                const state_block: @Vector(4, f64) = @floatCast(state_f32);
                dot_vec += block * state_block;
                norm_vec += block * block;
            }
            dot += @reduce(.Add, dot_vec);
            candidate_norm_sq += @reduce(.Add, norm_vec);
            while (scan < candidate_row.len) : (scan += 1) {
                const promoted: f64 = @floatCast(candidate_row[scan]);
                dot += promoted * @as(f64, state_row[scan]);
                candidate_norm_sq += promoted * promoted;
            }
            for (candidate_row) |value| {
                if (!std.math.isFinite(value)) {
                    row_finite = false;
                    break;
                }
            }
            if (!row_finite) continue;
            if (!(candidate_norm_sq > 0.0)) continue;

            const similarity = dot / (state_norm * @sqrt(candidate_norm_sq));
            if (!std.math.isFinite(similarity)) continue;
            const token: u32 = @intCast(token_index);
            const score = similarity + support.get(token);
            if (!std.math.isFinite(score)) return error.InvalidTokenScore;
            if (count == candidates.len and score <= candidates[count - 1].score) continue;
            var at = @min(count, candidates.len - 1);
            while (at > 0 and score > candidates[at - 1].score) : (at -= 1) candidates[at] = candidates[at - 1];
            candidates[at] = .{ .token = token, .score = score };
            count = @min(count + 1, candidates.len);
        }
        return count;
    }

    fn sendJson(http: *std.http.Server.Request, json: []const u8, status: std.http.Status, keep_alive: bool) !void {
        try http.respond(json, .{
            .status = status,
            .keep_alive = keep_alive,
            .extra_headers = &.{
                .{ .name = "Content-Type", .value = "application/json" },
                .{ .name = "Cache-Control", .value = "no-cache" },
                .{ .name = "Access-Control-Allow-Origin", .value = "*" },
            },
        });
    }

    fn sendError(http: *std.http.Server.Request, allocator: Allocator, message: []const u8, status: std.http.Status) !void {
        const json = try std.json.stringifyAlloc(allocator, .{ .@"error" = message }, .{});
        defer allocator.free(json);
        http.head.expect = null;
        try sendJson(http, json, status, false);
        http.server.state = .closing;
    }
};

pub const BatchInferenceRequest = struct {
    texts: [][]const u8,
    max_tokens: ?usize = null,
    no_repeat_ngram_size: usize = ngram_filter.default_size,
    sampling: Sampling = .{},
    return_embeddings: bool = false,

    pub fn fromJson(allocator: Allocator, json: []const u8) !BatchInferenceRequest {
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch return error.InvalidJson;
        defer parsed.deinit();

        const root = parsed.value;
        if (root != .object) return error.InvalidJson;

        const texts_array = root.object.get("texts") orelse return error.MissingTextsField;
        if (texts_array != .array) return error.InvalidTextsField;

        var texts = try allocator.alloc([]const u8, texts_array.array.items.len);
        var n: usize = 0;
        errdefer {
            var ci: usize = 0;
            while (ci < n) : (ci += 1) {
                allocator.free(texts[ci]);
            }
            allocator.free(texts);
        }
        while (n < texts_array.array.items.len) : (n += 1) {
            if (texts_array.array.items[n] != .string) {
                return error.InvalidTextsField;
            }
            texts[n] = try allocator.dupe(u8, texts_array.array.items[n].string);
        }

        const no_repeat_ngram_size = try ngram_filter.parse(root);
        var max_tokens: ?usize = null;
        if (root.object.get("max_tokens")) |mt| {
            if (mt != .null) {
                if (mt != .integer or mt.integer < 0) return error.InvalidMaxTokens;
                max_tokens = std.math.cast(usize, mt.integer) orelse return error.InvalidMaxTokens;
            }
        }

        var return_embeddings = false;
        if (root.object.get("return_embeddings")) |re| {
            if (re != .bool) return error.InvalidReturnEmbeddings;
            return_embeddings = re.bool;
        }

        return BatchInferenceRequest{
            .texts = texts,
            .max_tokens = max_tokens,
            .no_repeat_ngram_size = no_repeat_ngram_size,
            .sampling = try Sampling.parse(root),
            .return_embeddings = return_embeddings,
        };
    }

    pub fn deinit(self: *BatchInferenceRequest, allocator: Allocator) void {
        for (self.texts) |text| {
            allocator.free(text);
        }
        allocator.free(self.texts);
    }
};
