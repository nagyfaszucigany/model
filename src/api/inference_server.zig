const std = @import("std");
const net = std.net;
const mem = std.mem;
const fs = std.fs;
const Thread = std.Thread;
const Allocator = mem.Allocator;
const RSF = @import("../processor/rsf.zig").RSF;
const RSFLatentState = @import("../processor/rsf.zig").RSFLatentState;
const RSFLayer = @import("../processor/rsf.zig").RSFLayer;
const RSFSequenceMask = @import("../core/types.zig").RSFSequenceMask;
const Ranker = @import("../ranker/ranker.zig").Ranker;
const MGT = @import("../tokenizer/mgt.zig").MGT;
const SSI = @import("../index/ssi.zig").SSI;
const Tensor = @import("../core/tensor.zig").Tensor;
const ModelFormat = @import("../core/model_io.zig").ModelFormat;
const importModel = @import("../core/model_io.zig").importModel;
const LearnedEmbedding = @import("../core/learned_embedding.zig").LearnedEmbedding;
const OFTB = @import("../processor/oftb.zig").OFTB;
const core_relational = @import("../core_relational/mod.zig");
const ChaosCoreKernel = core_relational.ChaosCoreKernel;
const CREVPipeline = core_relational.CREVPipeline;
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
const QuantumTaskAdapter = core_relational.QuantumTaskAdapter;
const QuantumSubgraph = core_relational.QuantumSubgraph;
const checkpoint_schema = @import("../distributed/checkpoint_envelope.zig");

const RESERVED_TOKEN_COUNT: usize = 4;
const SCATTER_FLOW_GATE_THRESHOLD: f32 = 0.0;
const DISTRIBUTED_CHECKPOINT_MAGIC = checkpoint_schema.MAGIC;
const DISTRIBUTED_CHECKPOINT_VERSION = checkpoint_schema.VERSION;
const MAX_DISTRIBUTED_CHECKPOINT_FILE_SIZE: u64 = 1 << 40;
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

        fn readNoEof(self: *Self, buffer: []u8) !void {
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
    var bytes: [16 * 1024]u8 = undefined;
    var offset: usize = 0;
    while (offset < destination.len) {
        const count = @min(bytes.len / @sizeOf(f32), destination.len - offset);
        try reader.readNoEof(bytes[0 .. count * @sizeOf(f32)]);
        var index: usize = 0;
        while (index < count) : (index += 1) {
            const value: f32 = @bitCast(mem.readInt(u32, bytes[index * 4 ..][0..4], .little));
            if (!std.math.isFinite(value) or (nonnegative and value < 0.0)) return error.InvalidCheckpointValue;
            destination[offset + index] = value;
        }
        offset += count;
    }
}

fn checkpointValidateExpectedF32Array(reader: anytype, expected_length: usize, nonnegative: bool) !void {
    const length = try reader.readInt(u64, .little);
    if (length != expected_length) return error.InvalidCheckpointWeights;
    var bytes: [16 * 1024]u8 = undefined;
    var offset: usize = 0;
    while (offset < expected_length) {
        const count = @min(bytes.len / @sizeOf(f32), expected_length - offset);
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

fn checkpointSkipGraph(reader: anytype) !void {
    const node_count = try reader.readInt(u32, .little);
    if (node_count > MAX_DISTRIBUTED_GRAPH_NODES) return error.InvalidCheckpointStructure;

    var node_index: u32 = 0;
    while (node_index < node_count) : (node_index += 1) {
        const id_length = try checkpointReadBoundedLength(reader, MAX_DISTRIBUTED_ID_LENGTH);
        try reader.skip(id_length);
        const data_length = try checkpointReadBoundedLength(reader, MAX_DISTRIBUTED_NODE_DATA_LENGTH);
        try reader.skip(data_length);
        _ = try checkpointReadF64(reader);
        _ = try checkpointReadF64(reader);
        _ = try checkpointReadF64(reader);
        _ = try checkpointReadF64(reader);
        _ = try checkpointReadF64(reader);
    }

    const edge_group_count = try reader.readInt(u32, .little);
    if (edge_group_count > MAX_DISTRIBUTED_GRAPH_EDGES) return error.InvalidCheckpointStructure;

    var total_edges: u64 = 0;
    var group_index: u32 = 0;
    while (group_index < edge_group_count) : (group_index += 1) {
        const source_length = try checkpointReadBoundedLength(reader, MAX_DISTRIBUTED_ID_LENGTH);
        try reader.skip(source_length);
        const target_length = try checkpointReadBoundedLength(reader, MAX_DISTRIBUTED_ID_LENGTH);
        try reader.skip(target_length);
        const edge_count = try reader.readInt(u32, .little);
        total_edges = std.math.add(u64, total_edges, edge_count) catch return error.InvalidCheckpointStructure;
        if (total_edges > MAX_DISTRIBUTED_GRAPH_EDGES) return error.InvalidCheckpointStructure;

        var edge_index: u32 = 0;
        while (edge_index < edge_count) : (edge_index += 1) {
            _ = try checkpointReadF64(reader);
            const quality = try reader.readByte();
            if (quality > 4) return error.InvalidCheckpointStructure;
            _ = try checkpointReadF64(reader);
            _ = try checkpointReadF64(reader);
            _ = try checkpointReadF64(reader);
        }
    }
}

fn checkpointWriteTokenizerFile(allocator: Allocator, data: []const u8) ![]u8 {
    const path = try std.fmt.allocPrint(allocator, ".jaide-inference-tokenizer-{d}.vocab", .{std.time.nanoTimestamp()});
    errdefer allocator.free(path);
    const file = try fs.cwd().createFile(path, .{ .truncate = true });
    errdefer fs.cwd().deleteFile(path) catch {};
    defer file.close();
    try file.writeAll(data);
    try file.sync();
    return path;
}

fn loadDistributedCheckpoint(allocator: Allocator, path: []const u8) !ModelFormat {
    const file = try checkpointOpenReadFile(path);
    defer file.close();

    const stat = try file.stat();
    if (stat.size < 8 + @sizeOf(u32) * 4) return error.InvalidCheckpointStructure;
    if (stat.size > MAX_DISTRIBUTED_CHECKPOINT_FILE_SIZE) return error.CheckpointTooLarge;

    var buffered_reader = std.io.bufferedReader(file.reader());
    const base_reader = buffered_reader.reader();
    var reader = CheckpointReader(@TypeOf(base_reader)){ .inner = base_reader };

    var magic: [8]u8 = undefined;
    try reader.readNoEof(&magic);
    if (!mem.eql(u8, magic[0..], DISTRIBUTED_CHECKPOINT_MAGIC[0..])) return error.InvalidCheckpointMagic;
    if (try reader.readInt(u32, .little) != DISTRIBUTED_CHECKPOINT_VERSION) return error.UnsupportedCheckpointVersion;
    if (try reader.readInt(u32, .little) != checkpoint_schema.ENDIAN_MARKER) return error.InvalidCheckpointStructure;

    const metadata = checkpoint_schema.readMetadata(&reader) catch |err| switch (err) {
        error.InvalidFloat, error.InvalidBoolean => return error.InvalidCheckpointStructure,
        else => return err,
    };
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
    const rsf_dim = model_dim / 2;
    const columns: usize = 2;
    const matrix_length = std.math.mul(usize, rsf_dim, columns) catch return error.InvalidCheckpointModel;
    const stack_length = std.math.mul(usize, matrix_length, layer_count) catch return error.InvalidCheckpointModel;
    const stack_state_bytes = std.math.mul(usize, stack_length, @sizeOf(f32) * 7) catch return error.InvalidCheckpointModel;
    if (stack_state_bytes > stat.size) return error.InvalidCheckpointStructure;
    const fisher_per_layer = std.math.mul(usize, rsf_dim, 3) catch return error.InvalidCheckpointModel;
    const fisher_state_length = std.math.mul(usize, fisher_per_layer, layer_count) catch return error.InvalidCheckpointModel;

    const master_s = try allocator.alloc(f32, stack_length);
    defer allocator.free(master_s);
    const master_t = try allocator.alloc(f32, stack_length);
    defer allocator.free(master_t);
    try checkpointReadExpectedF32Array(&reader, master_s, false);
    try checkpointReadExpectedF32Array(&reader, master_t, false);
    try checkpointValidateExpectedF32Array(&reader, stack_length, false);
    try checkpointValidateExpectedF32Array(&reader, stack_length, false);
    try checkpointValidateExpectedF32Array(&reader, fisher_state_length, false);
    try checkpointValidateExpectedF32Array(&reader, fisher_state_length, false);

    var model = try ModelFormat.init(allocator, "JAIDE Distributed Checkpoint", "Distributed trainer checkpoint");
    errdefer model.deinit();
    const rsf_ptr = try allocator.create(RSF);
    var rsf_committed = false;
    errdefer if (!rsf_committed) allocator.destroy(rsf_ptr);
    rsf_ptr.* = try RSF.initWithConfig(allocator, rsf_dim, layer_count, .{});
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
    _ = try reader.readInt(u64, .little);
    if (embedding_vocab_u64 != vocab_size_u64 or embedding_dim_u64 != model_dim_u64) return error.InvalidCheckpointEmbedding;
    const embedding_elements = std.math.mul(usize, vocab_size, model_dim) catch return error.InvalidCheckpointEmbedding;
    const embedding_state_bytes = std.math.mul(usize, embedding_elements, @sizeOf(f32) * 3) catch return error.InvalidCheckpointEmbedding;
    if (embedding_state_bytes > stat.size) return error.InvalidCheckpointStructure;
    const embedding_weights = try allocator.alloc(f32, embedding_elements);
    defer allocator.free(embedding_weights);
    try checkpointReadExpectedF32Array(&reader, embedding_weights, false);
    for (embedding_weights) |*weight| weight.* = checkpointForwardShadow(weight.*);
    try checkpointValidateExpectedF32Array(&reader, embedding_elements, false);
    try checkpointValidateExpectedF32Array(&reader, embedding_elements, true);
    model.embedding = try LearnedEmbedding.initWithWeights(allocator, vocab_size, model_dim, embedding_weights);

    const has_target_source = try reader.readByte();
    if (has_target_source > 1) return error.InvalidCheckpointEmbedding;
    if (has_target_source == 1) {
        const target_vocab = try reader.readInt(u64, .little);
        const target_dim = try reader.readInt(u64, .little);
        if (target_vocab != vocab_size_u64 or target_dim != model_dim_u64) return error.InvalidCheckpointEmbedding;
        try checkpointValidateExpectedF32Array(&reader, embedding_elements, false);
    }

    var nonce: [32]u8 = undefined;
    try reader.readNoEof(&nonce);
    try checkpointSkipGraph(&reader);
    try checkpointSkipGraph(&reader);

    const tokenizer_length_u64 = try reader.readInt(u64, .little);
    const tokenizer_length = std.math.cast(usize, tokenizer_length_u64) orelse return error.InvalidCheckpointTokenizer;
    if (tokenizer_length == 0 or tokenizer_length_u64 > stat.size) return error.InvalidCheckpointTokenizer;
    const tokenizer_data = try allocator.alloc(u8, tokenizer_length);
    defer allocator.free(tokenizer_data);
    try reader.readNoEof(tokenizer_data);

    const tokenizer_path = try checkpointWriteTokenizerFile(allocator, tokenizer_data);
    defer {
        fs.cwd().deleteFile(tokenizer_path) catch {};
        allocator.free(tokenizer_path);
    }
    const tokenizer_ptr = try allocator.create(MGT);
    errdefer allocator.destroy(tokenizer_ptr);
    tokenizer_ptr.* = try MGT.init(allocator, &.{}, &.{}, null, .english);
    errdefer tokenizer_ptr.deinit();
    try tokenizer_ptr.loadVocab(tokenizer_path);
    if (tokenizer_ptr.vocabSize() != vocab_size) return error.InvalidCheckpointVocabulary;
    if (try reader.readInt(u32, .little) != checkpoint_schema.TRAILER) return error.InvalidCheckpointTrailer;
    if (reader.crc.final() != try reader.inner.readInt(u32, .little)) return error.CheckpointChecksumMismatch;
    _ = reader.inner.readByte() catch |err| {
        if (err != error.EndOfStream) return err;
        model.setMGT(tokenizer_ptr);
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
    const RequestLog = struct {
        timestamps: std.ArrayList(i64),
        mutex: Thread.Mutex,
    };

    logs: std.StringHashMap(RequestLog),
    key_storage: std.ArrayList([]u8),
    allocator: Allocator,
    mutex: Thread.Mutex,
    window_seconds: u64,
    max_requests: u32,

    pub fn init(allocator: Allocator, max_requests_per_minute: u32) RateLimiter {
        return RateLimiter{
            .logs = std.StringHashMap(RequestLog).init(allocator),
            .key_storage = std.ArrayList([]u8).init(allocator),
            .allocator = allocator,
            .mutex = Thread.Mutex{},
            .window_seconds = 60,
            .max_requests = max_requests_per_minute,
        };
    }

    pub fn deinit(self: *RateLimiter) void {
        self.mutex.lock();
        defer self.mutex.unlock();

        var iter = self.logs.iterator();
        while (iter.next()) |entry| {
            entry.value_ptr.timestamps.deinit();
        }
        self.logs.deinit();

        for (self.key_storage.items) |key| {
            self.allocator.free(key);
        }
        self.key_storage.deinit();
    }

    pub fn checkAndRecord(self: *RateLimiter, ip_address: []const u8) !bool {
        const now = std.time.timestamp();
        const cutoff = now - @as(i64, @intCast(self.window_seconds));

        self.mutex.lock();
        defer self.mutex.unlock();

        const result = self.logs.getOrPut(ip_address) catch return error.OutOfMemory;
        if (!result.found_existing) {
            const owned_key = self.allocator.dupe(u8, ip_address) catch return error.OutOfMemory;
            self.key_storage.append(owned_key) catch {
                self.allocator.free(owned_key);
                return error.OutOfMemory;
            };
            result.key_ptr.* = owned_key;
            result.value_ptr.* = RequestLog{
                .timestamps = std.ArrayList(i64).init(self.allocator),
                .mutex = Thread.Mutex{},
            };
        }

        var log = result.value_ptr;
        log.mutex.lock();
        defer log.mutex.unlock();

        var i: usize = 0;
        while (i < log.timestamps.items.len) {
            if (log.timestamps.items[i] < cutoff) {
                _ = log.timestamps.orderedRemove(i);
            } else {
                i += 1;
            }
        }

        if (log.timestamps.items.len >= self.max_requests) {
            return false;
        }

        log.timestamps.append(now) catch return error.OutOfMemory;
        return true;
    }
};

pub const InferenceRequest = struct {
    text: []const u8,
    max_tokens: ?usize = null,
    return_embeddings: bool = false,

    pub fn fromJson(allocator: Allocator, json: []const u8) !InferenceRequest {
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch return error.InvalidJson;
        defer parsed.deinit();

        const root = parsed.value;
        if (root != .object) return error.InvalidJson;

        const text_val = root.object.get("text") orelse return error.MissingTextField;
        if (text_val != .string) return error.InvalidTextField;

        var max_tokens: ?usize = null;
        if (root.object.get("max_tokens")) |mt| {
            if (mt == .integer) {
                if (mt.integer < 0) return error.InvalidMaxTokens;
                if (mt.integer > 1000000) return error.MaxTokensTooLarge;
                max_tokens = @intCast(mt.integer);
            }
        }

        var return_embeddings = false;
        if (root.object.get("return_embeddings")) |re| {
            if (re == .bool) {
                return_embeddings = re.bool;
            }
        }

        return InferenceRequest{
            .text = try allocator.dupe(u8, text_val.string),
            .max_tokens = max_tokens,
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
        var list = std.ArrayList(u8).init(allocator);
        errdefer list.deinit();
        var writer = list.writer();

        try writer.writeAll("{\"tokens\":[");
        var i: usize = 0;
        while (i < self.tokens.len) : (i += 1) {
            if (i > 0) try writer.writeAll(",");
            try writer.print("{d}", .{self.tokens[i]});
        }
        try writer.writeAll("]");

        if (self.text) |t| {
            try writer.writeAll(",\"text\":\"");
            var ci: usize = 0;
            while (ci < t.len) : (ci += 1) {
                const c = t[ci];
                switch (c) {
                    '"' => try writer.writeAll("\\\""),
                    '\\' => try writer.writeAll("\\\\"),
                    '\n' => try writer.writeAll("\\n"),
                    '\r' => try writer.writeAll("\\r"),
                    '\t' => try writer.writeAll("\\t"),
                    else => {
                        if (c >= 0x20 and c < 0x7f) {
                            try writer.writeByte(c);
                        } else {
                            try writer.print("\\u{d:0>4}", .{@as(u16, @intCast(c))});
                        }
                    },
                }
            }
            try writer.writeAll("\"");
        }

        if (self.input_tokens) |it| {
            try writer.writeAll(",\"input_tokens\":[");
            var j: usize = 0;
            while (j < it.len) : (j += 1) {
                if (j > 0) try writer.writeAll(",");
                try writer.print("{d}", .{it[j]});
            }
            try writer.writeAll("]");
        }

        if (self.embeddings) |emb| {
            try writer.writeAll(",\"embeddings\":[");
            var j: usize = 0;
            while (j < emb.len) : (j += 1) {
                if (j > 0) try writer.writeAll(",");
                try writer.print("{d:.6}", .{emb[j]});
            }
            try writer.writeAll("]");
        }

        try writer.print(",\"processing_time_ms\":{d:.2}", .{self.processing_time_ms});
        try writer.writeAll("}");

        return try list.toOwnedSlice();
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

fn boostAboveMean(data: []f32) void {
    if (data.len == 0) return;
    var mean: f64 = 0.0;
    for (data) |v| {
        mean += @as(f64, v);
    }
    mean /= @as(f64, @floatFromInt(data.len));
    const mean_f32: f32 = @floatCast(mean);
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        if (data[i] > mean_f32) {
            data[i] *= 1.05;
        }
    }
}

const ConnectionContext = struct {
    server: *InferenceServer,
    stream: net.Stream,
    client_addr: net.Address,
};

const LoadedInferenceState = struct {
    allocator: Allocator,
    model: ?ModelFormat = null,
    ssi: ?SSI = null,
    ranker: ?Ranker = null,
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
    quantum_adapter: ?QuantumTaskAdapter = null,

    fn deinit(self: *LoadedInferenceState) void {
        if (self.model) |*model| {
            model.deinit();
            self.model = null;
        }
        if (self.ssi) |*ssi| {
            ssi.deinit();
            self.ssi = null;
        }
        if (self.ranker) |*ranker| {
            ranker.deinit();
            self.ranker = null;
        }
        if (self.embedding) |*embedding| {
            embedding.deinit();
            self.embedding = null;
        }
        if (self.quantum_adapter) |*adapter| {
            adapter.deinit();
            self.quantum_adapter = null;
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
    model: ?ModelFormat = null,
    ssi: ?SSI = null,
    ranker: ?Ranker = null,
    request_count: std.atomic.Value(u64),
    inference_mutex: Thread.Mutex,
    start_time: i64,
    running: std.atomic.Value(bool),
    embedding: ?LearnedEmbedding,
    nsir_graph: ?SelfSimilarRelationalGraph,
    chaos_kernel: ?ChaosCoreKernel,
    esso: ?EntangledStochasticSymmetryOptimizer,
    surprise_memory: ?SurpriseMemoryManager,
    temporal_graph: ?TemporalGraph,
    signal_engine: ?SignalPropagationEngine,
    z_runtime: ?*ZRuntime,
    rate_limiter: RateLimiter,
    api_key: ?[]const u8,
    fractal_lpu: ?FractalLPU,
    r_gpu: ?RelationalGraphProcessingUnit,
    active_connections: std.atomic.Value(u32),
    thread_pool: ?*Thread.Pool,
    vpu: ?VPU,
    fnds_manager: ?FNDSManager,
    crev_pipeline: ?CREVPipeline,
    quantum_adapter: ?QuantumTaskAdapter,

    pub fn init(allocator: Allocator, config: ServerConfig) !InferenceServer {
        var api_key: ?[]const u8 = null;
        if (config.require_api_key) {
            if (std.posix.getenv("JAIDE_API_KEY")) |env_key| {
                api_key = try allocator.dupe(u8, env_key);
            } else {
                return error.ApiKeyRequired;
            }
        }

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
            .embedding = null,
            .nsir_graph = null,
            .chaos_kernel = null,
            .esso = null,
            .surprise_memory = null,
            .temporal_graph = null,
            .signal_engine = null,
            .z_runtime = null,
            .request_count = std.atomic.Value(u64).init(0),
            .inference_mutex = Thread.Mutex{},
            .start_time = std.time.milliTimestamp(),
            .running = std.atomic.Value(bool).init(false),
            .rate_limiter = RateLimiter.init(allocator, config.rate_limit_per_minute),
            .api_key = api_key,
            .fractal_lpu = null,
            .r_gpu = null,
            .active_connections = std.atomic.Value(u32).init(0),
            .thread_pool = null,
            .vpu = null,
            .fnds_manager = null,
            .crev_pipeline = null,
            .quantum_adapter = null,
        };
    }

    pub fn deinit(self: *InferenceServer) void {
        if (self.model) |*model| {
            model.deinit();
        }
        if (self.ssi) |*ssi| {
            ssi.deinit();
        }
        if (self.ranker) |*r| {
            r.deinit();
        }
        if (self.embedding) |*emb| {
            emb.deinit();
        }
        if (self.quantum_adapter) |*qa| {
            qa.deinit();
        }
        if (self.crev_pipeline) |*cp| {
            cp.deinit();
        }
        if (self.fnds_manager) |*fm| {
            fm.deinit();
        }
        if (self.vpu) |*v| {
            v.deinit();
        }
        if (self.signal_engine) |*se| {
            se.deinit();
        }
        if (self.temporal_graph) |*tg| {
            tg.deinit();
        }
        if (self.surprise_memory) |*sm| {
            sm.deinit();
        }
        if (self.esso) |*esso_opt| {
            esso_opt.deinit();
        }
        if (self.chaos_kernel) |*kernel| {
            kernel.deinit();
        }
        if (self.nsir_graph) |*graph| {
            graph.deinit();
        }
        if (self.z_runtime) |zr| {
            zr.deinit();
        }
        if (self.api_key) |key| {
            self.allocator.free(key);
        }
        if (self.config.model_path) |mp| {
            self.allocator.free(mp);
        }
        if (self.fractal_lpu) |*fl| {
            fl.deinit();
        }
        if (self.r_gpu) |*rg| {
            rg.deinit();
        }
        if (self.thread_pool) |pool| {
            pool.deinit();
            self.allocator.destroy(pool);
        }
        self.rate_limiter.deinit();
    }

    pub fn loadModel(self: *InferenceServer, path: []const u8) !void {
        var staged = LoadedInferenceState{ .allocator = self.allocator };
        errdefer staged.deinit();

        staged.model = if (try isDistributedCheckpoint(path))
            try loadDistributedCheckpoint(self.allocator, path)
        else
            try importModel(path, self.allocator);

        staged.embedding = staged.model.?.embedding orelse return error.MissingModelEmbedding;
        staged.model.?.embedding = null;

        staged.ssi = SSI.init(self.allocator);

        const base_rsf = staged.model.?.rsf orelse return error.MissingRSFControl;
        staged.ranker = try Ranker.init(self.allocator, 3, 8, 42, base_rsf);
        const dim = (base_rsf.ctrl orelse return error.MissingRSFControl).dim;

        const source_vocab_size: usize = blk: {
            if (staged.model.?.mgt) |mgt| {
                const tokenizer_vocab = mgt.vocabSize();
                if (tokenizer_vocab > 0) break :blk tokenizer_vocab;
            }
            const metadata_vocab = staged.model.?.metadata.mgt_vocab_size;
            if (metadata_vocab > 0) break :blk metadata_vocab;
            break :blk 50000;
        };

        if (staged.embedding.?.vocab_size != source_vocab_size or staged.embedding.?.dim != dim * 2) return error.ModelEmbeddingShapeMismatch;

        staged.nsir_graph = try SelfSimilarRelationalGraph.init(self.allocator);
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
        if (staged.chaos_kernel) |*chaos_kernel| {
            staged.crev_pipeline = CREVPipeline.init(self.allocator, chaos_kernel) catch null;
        }
        if (staged.nsir_graph) |*graph| {
            staged.quantum_adapter = QuantumTaskAdapter.init(self.allocator, graph);
        }

        self.inference_mutex.lock();
        defer self.inference_mutex.unlock();

        var previous = LoadedInferenceState{
            .allocator = self.allocator,
            .model = self.model,
            .ssi = self.ssi,
            .ranker = self.ranker,
            .embedding = self.embedding,
            .nsir_graph = self.nsir_graph,
            .chaos_kernel = self.chaos_kernel,
            .esso = self.esso,
            .surprise_memory = self.surprise_memory,
            .temporal_graph = self.temporal_graph,
            .signal_engine = self.signal_engine,
            .z_runtime = self.z_runtime,
            .fractal_lpu = self.fractal_lpu,
            .r_gpu = self.r_gpu,
            .vpu = self.vpu,
            .fnds_manager = self.fnds_manager,
            .crev_pipeline = self.crev_pipeline,
            .quantum_adapter = self.quantum_adapter,
        };

        self.model = staged.model;
        self.ssi = staged.ssi;
        self.ranker = staged.ranker;
        self.embedding = staged.embedding;
        self.nsir_graph = staged.nsir_graph;
        self.chaos_kernel = staged.chaos_kernel;
        self.esso = staged.esso;
        self.surprise_memory = staged.surprise_memory;
        self.temporal_graph = staged.temporal_graph;
        self.signal_engine = staged.signal_engine;
        self.z_runtime = staged.z_runtime;
        self.fractal_lpu = staged.fractal_lpu;
        self.r_gpu = staged.r_gpu;
        self.vpu = staged.vpu;
        self.fnds_manager = staged.fnds_manager;
        self.crev_pipeline = staged.crev_pipeline;
        self.quantum_adapter = staged.quantum_adapter;

        staged.model = null;
        staged.ssi = null;
        staged.ranker = null;
        staged.embedding = null;
        staged.nsir_graph = null;
        staged.chaos_kernel = null;
        staged.esso = null;
        staged.surprise_memory = null;
        staged.temporal_graph = null;
        staged.signal_engine = null;
        staged.z_runtime = null;
        staged.fractal_lpu = null;
        staged.r_gpu = null;
        staged.vpu = null;
        staged.fnds_manager = null;
        staged.crev_pipeline = null;
        staged.quantum_adapter = null;

        previous.deinit();
    }

    fn isModelLoaded(self: *const InferenceServer) bool {
        if (self.model == null) return false;
        if (self.model.?.mgt == null) return false;
        if (self.model.?.rsf == null) return false;
        if (self.model.?.rsf.?.ctrl == null) return false;
        if (self.embedding == null) return false;
        if (self.ssi == null) return false;
        if (self.ranker == null) return false;
        return true;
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

        const pool = try self.allocator.create(Thread.Pool);
        errdefer self.allocator.destroy(pool);
        try pool.init(.{
            .allocator = self.allocator,
            .n_jobs = @intCast(self.config.num_worker_threads),
        });
        self.thread_pool = pool;
        self.running.store(true, .seq_cst);

        std.debug.print("Security configuration:\n", .{});
        std.debug.print("   - API key auth: {s}\n", .{if (self.api_key != null) "ENABLED" else "DISABLED"});
        std.debug.print("   - Rate limiting: {d} requests/min per IP\n", .{self.config.rate_limit_per_minute});
        std.debug.print("   - Max request size: {d} bytes\n", .{self.config.max_request_size_bytes});
        std.debug.print("   - Worker threads: {d}\n", .{self.config.num_worker_threads});
        std.debug.print("\n", .{});
        std.debug.print("Inference server listening on {s}:{d}\n", .{ self.config.host, self.config.port });

        while (self.running.load(.seq_cst)) {
            const connection = server.accept() catch |err| {
                std.debug.print("Failed to accept connection: {}\n", .{err});
                continue;
            };

            const active = self.active_connections.load(.monotonic);
            if (active >= self.config.max_connections) {
                _ = connection.stream.writeAll("HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 39\r\n\r\n{\"error\":\"Too many connections\"}") catch {};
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

            self.thread_pool.?.spawn(handleConnectionWork, .{ctx}) catch {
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

    fn setSocketTimeout(stream: net.Stream, timeout_ms: u64) void {
        const sec: i64 = @intCast(timeout_ms / 1000);
        const usec: i64 = @intCast((timeout_ms % 1000) * 1000);
        var tv = std.posix.timeval{ .sec = sec, .usec = usec };
        const optval = std.mem.asBytes(&tv);
        _ = std.posix.setsockopt(stream.handle, std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, optval) catch {};
    }

    fn handleStreamConnection(self: *InferenceServer, stream: net.Stream, client_addr: net.Address) !void {
        defer stream.close();

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const temp_allocator = arena.allocator();

        var ip_buf: [128]u8 = undefined;
        const ip_len = std.fmt.bufPrint(&ip_buf, "{}", .{client_addr}) catch return;
        const ip_str = try temp_allocator.dupe(u8, ip_len);

        var request_buf = std.ArrayList(u8).init(self.allocator);
        defer request_buf.deinit();

        var tmp_buf = try self.allocator.alloc(u8, 8192);
        defer self.allocator.free(tmp_buf);

        var is_first_request = true;

        while (true) {
            request_buf.clearRetainingCapacity();

            if (is_first_request) {
                setSocketTimeout(stream, self.config.request_timeout_ms);
            } else {
                setSocketTimeout(stream, self.config.keep_alive_timeout_ms);
            }
            is_first_request = false;

            var headers_found = false;
            var total_read: usize = 0;
            while (total_read < self.config.max_request_size_bytes) {
                const bytes_read = stream.read(tmp_buf) catch break;
                if (bytes_read == 0) return;
                try request_buf.appendSlice(tmp_buf[0..bytes_read]);
                total_read += bytes_read;

                if (mem.indexOf(u8, request_buf.items, "\r\n\r\n")) |_| {
                    headers_found = true;
                    break;
                }
            }

            if (!headers_found or request_buf.items.len == 0) return;

            if (request_buf.items.len >= self.config.max_request_size_bytes) {
                try self.sendError(stream, "Request too large", 413);
                return;
            }

            const request_data = request_buf.items;

            const method_end = mem.indexOf(u8, request_data, " ") orelse return error.InvalidRequest;
            const path_start = method_end + 1;
            const path_end = mem.indexOfPos(u8, request_data, path_start, " ") orelse return error.InvalidRequest;
            const headers_end = mem.indexOf(u8, request_data, "\r\n\r\n") orelse return error.InvalidRequest;
            const body_start = headers_end + 4;

            var content_length: usize = 0;
            {
                const header_view = request_data[0..headers_end];
                var header_lines = mem.splitSequence(u8, header_view, "\r\n");
                while (header_lines.next()) |line| {
                    if (line.len >= 16) {
                        var lower_buf: [64]u8 = undefined;
                        const prefix = line[0..@min(line.len, 15)];
                        var pi: usize = 0;
                        while (pi < prefix.len) : (pi += 1) {
                            lower_buf[pi] = std.ascii.toLower(prefix[pi]);
                        }
                        if (mem.eql(u8, lower_buf[0..15], "content-length:")) {
                            const colon_idx = mem.indexOf(u8, line, ":") orelse continue;
                            const val = mem.trim(u8, line[colon_idx + 1 ..], " \t");
                            content_length = std.fmt.parseInt(usize, val, 10) catch 0;
                        }
                    }
                }
            }

            const initial_body_len: usize = if (body_start < request_data.len) request_data.len - body_start else 0;

            if (initial_body_len < content_length and content_length <= self.config.max_request_size_bytes) {
                var total_body_read: usize = initial_body_len;
                while (total_body_read < content_length) {
                    const remaining = content_length - total_body_read;
                    const to_read = @min(remaining, tmp_buf.len);
                    const bytes_read = stream.read(tmp_buf[0..to_read]) catch break;
                    if (bytes_read == 0) break;
                    try request_buf.appendSlice(tmp_buf[0..bytes_read]);
                    total_body_read += bytes_read;
                }
            }

            const final_data = request_buf.items;
            const method = final_data[0..method_end];
            const path = final_data[path_start..path_end];
            const headers = final_data[0..headers_end];
            const body = if (body_start < final_data.len) final_data[body_start..] else "";

            var connection_keep_alive = false;
            var conn_header_lines = mem.splitSequence(u8, headers, "\r\n");
            while (conn_header_lines.next()) |line| {
                if (line.len >= 12) {
                    var lower_buf2: [64]u8 = undefined;
                    const prefix2 = line[0..@min(line.len, 11)];
                    var pi2: usize = 0;
                    while (pi2 < prefix2.len) : (pi2 += 1) {
                        lower_buf2[pi2] = std.ascii.toLower(prefix2[pi2]);
                    }
                    if (mem.eql(u8, lower_buf2[0..11], "connection:")) {
                        const colon_idx2 = mem.indexOf(u8, line, ":") orelse continue;
                        const val2 = mem.trim(u8, line[colon_idx2 + 1 ..], " \t");
                        var lower_val: [32]u8 = undefined;
                        var vi: usize = 0;
                        while (vi < @min(val2.len, 31)) : (vi += 1) {
                            lower_val[vi] = std.ascii.toLower(val2[vi]);
                        }
                        if (mem.indexOf(u8, lower_val[0..vi], "keep-alive") != null) {
                            connection_keep_alive = true;
                        }
                    }
                }
            }

            if (mem.eql(u8, method, "GET") and mem.eql(u8, path, "/v1/health")) {
                try self.handleHealth(stream, temp_allocator, connection_keep_alive);
            } else if (mem.eql(u8, method, "POST") and mem.eql(u8, path, "/v1/inference")) {
                const rate_allowed = self.rate_limiter.checkAndRecord(ip_str) catch false;
                if (!rate_allowed) {
                    try self.sendError(stream, "Rate limit exceeded", 429);
                    return;
                }

                if (self.api_key) |expected_key| {
                    const auth_valid = self.checkAuthorization(headers, expected_key);
                    if (!auth_valid) {
                        try self.sendError(stream, "Unauthorized - Invalid or missing API key", 401);
                        return;
                    }
                }

                try self.handleInference(stream, body, temp_allocator, connection_keep_alive);
            } else if (mem.eql(u8, method, "POST") and mem.eql(u8, path, "/v1/batch_inference")) {
                const rate_allowed = self.rate_limiter.checkAndRecord(ip_str) catch false;
                if (!rate_allowed) {
                    try self.sendError(stream, "Rate limit exceeded", 429);
                    return;
                }

                if (self.api_key) |expected_key| {
                    const auth_valid = self.checkAuthorization(headers, expected_key);
                    if (!auth_valid) {
                        try self.sendError(stream, "Unauthorized - Invalid or missing API key", 401);
                        return;
                    }
                }

                try self.handleBatchInference(stream, body, temp_allocator, connection_keep_alive);
            } else {
                try self.sendNotFound(stream);
                return;
            }

            if (!connection_keep_alive) return;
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

    fn checkAuthorization(self: *InferenceServer, headers: []const u8, expected_key: []const u8) bool {
        _ = self;

        const header_name = "authorization:";
        var lines = mem.splitSequence(u8, headers, "\r\n");
        while (lines.next()) |line| {
            if (line.len < header_name.len) continue;

            var lower_buf: [header_name.len]u8 = undefined;
            var pi: usize = 0;
            while (pi < header_name.len) : (pi += 1) {
                lower_buf[pi] = std.ascii.toLower(line[pi]);
            }

            if (mem.eql(u8, &lower_buf, header_name)) {
                const value = mem.trim(u8, line[header_name.len..], " \t");

                if (value.len > 7) {
                    var prefix_lower: [6]u8 = undefined;
                    var bi: usize = 0;
                    while (bi < 6) : (bi += 1) {
                        prefix_lower[bi] = std.ascii.toLower(value[bi]);
                    }
                    if (mem.eql(u8, &prefix_lower, "bearer") and (value[6] == ' ' or value[6] == '\t')) {
                        const token = mem.trim(u8, value[7..], " \t");
                        return constantTimeEqual(token, expected_key);
                    }
                }
            }
        }

        return false;
    }

    fn handleHealth(self: *InferenceServer, stream: net.Stream, allocator: Allocator, keep_alive: bool) !void {
        const start_ms = self.start_time;
        const now_ms = std.time.milliTimestamp();
        const uptime_ms = now_ms - start_ms;
        const uptime_seconds: u64 = if (uptime_ms >= 0) @intCast(@divTrunc(uptime_ms, 1000)) else 0;

        const response = HealthResponse{
            .uptime_seconds = uptime_seconds,
            .model_loaded = self.isModelLoaded(),
        };

        const json = try response.toJson(allocator);
        defer allocator.free(json);

        var response_buf = std.ArrayList(u8).init(allocator);
        defer response_buf.deinit();
        var writer = response_buf.writer();

        try writer.writeAll("HTTP/1.1 200 OK\r\n");
        try writer.writeAll("Content-Type: application/json\r\n");
        try writer.writeAll("Cache-Control: no-cache\r\n");
        try writer.writeAll("Access-Control-Allow-Origin: *\r\n");
        if (keep_alive) {
            try writer.writeAll("Connection: keep-alive\r\n");
        } else {
            try writer.writeAll("Connection: close\r\n");
        }
        try writer.print("Content-Length: {d}\r\n", .{json.len});
        try writer.writeAll("\r\n");
        try writer.writeAll(json);

        _ = stream.writeAll(response_buf.items) catch {};
    }

    fn handleInference(self: *InferenceServer, stream: net.Stream, body: []const u8, allocator: Allocator, keep_alive: bool) !void {
        if (!self.isModelLoaded()) {
            try self.sendError(stream, "Model not loaded", 503);
            return;
        }

        const start_time = std.time.milliTimestamp();

        var request = InferenceRequest.fromJson(allocator, body) catch {
            try self.sendError(stream, "Invalid JSON request", 400);
            return;
        };
        defer request.deinit(allocator);

        var tokens = std.ArrayList(u32).init(allocator);
        defer tokens.deinit();
        self.model.?.mgt.?.encode(request.text, &tokens) catch {
            try self.sendError(stream, "Encoding failed", 500);
            return;
        };

        const max_tokens = request.max_tokens orelse tokens.items.len;
        const final_tokens = if (tokens.items.len > max_tokens)
            tokens.items[0..max_tokens]
        else
            tokens.items;

        var embeddings: ?[]f32 = null;
        errdefer if (embeddings) |emb| allocator.free(emb);

        self.inference_mutex.lock();
        defer self.inference_mutex.unlock();

        if (self.model.?.rsf != null) {
            const dim = (self.model.?.rsf.?.ctrl orelse {
                try self.sendError(stream, "RSF not initialized", 500);
                return;
            }).dim;
            const flow_width = dim * 2;
            const row_count = @max(final_tokens.len, 1);

            var emb_tensor = if (self.embedding) |*emb|
                emb.forward(allocator, final_tokens, final_tokens.len) catch null
            else
                null;
            defer if (emb_tensor) |*t| t.deinit();

            var prompt_input = if (emb_tensor) |et| blk: {
                var t = try Tensor.init(allocator, &.{ row_count, flow_width });
                const total = row_count * flow_width;
                const copy_len = @min(et.data.len, total);
                @memcpy(t.data[0..copy_len], et.data[0..copy_len]);
                if (copy_len < t.data.len) @memset(t.data[copy_len..], 0.0);
                break :blk t;
            } else blk: {
                var t = try Tensor.init(allocator, &.{ row_count, flow_width });
                var row: usize = 0;
                while (row < row_count) : (row += 1) {
                    const token_value: f32 = if (row < final_tokens.len)
                        @as(f32, @floatFromInt(final_tokens[row])) / 1000.0
                    else
                        0.0;
                    var c: usize = 0;
                    while (c < flow_width) : (c += 1) {
                        t.data[row * flow_width + c] = token_value;
                    }
                }
                break :blk t;
            };
            defer prompt_input.deinit();

            var graph_pass = try self.runGenerationGraphPass(allocator, final_tokens, row_count);
            defer graph_pass.deinit(allocator);

            var prompt_output = try Tensor.init(allocator, &.{ row_count, flow_width });
            defer prompt_output.deinit();
            @memcpy(prompt_output.data, prompt_input.data);

            self.model.?.rsf.?.forwardSequence(&prompt_output, &graph_pass.mask) catch {
                try self.sendError(stream, "Forward pass failed", 500);
                return;
            };

            const last_row_start = (row_count - 1) * flow_width;
            const last_row = prompt_output.data[last_row_start .. last_row_start + flow_width];
            if (graph_pass.latents) |*latents| {
                self.refineFlowRowWithScatterFlow(allocator, last_row, latents.items) catch {};
            }
            boostAboveMean(last_row);

            embeddings = try allocator.alloc(f32, @min(dim, 128));
            var m: usize = 0;
            while (m < embeddings.?.len) : (m += 1) {
                embeddings.?[m] = if (m < last_row.len) last_row[m] else 0.0;
            }
        }
        _ = self.request_count.fetchAdd(1, .monotonic);

        var owned_embeddings: ?[]f32 = embeddings;
        var owned_input_tokens: ?[]u32 = null;
        var owned_generated_text: ?[]const u8 = null;
        var owned_generated_tokens: ?[]u32 = null;
        errdefer {
            if (owned_embeddings) |emb| allocator.free(emb);
            if (owned_input_tokens) |it| allocator.free(it);
            if (owned_generated_text) |gt| allocator.free(gt);
            if (owned_generated_tokens) |tk| allocator.free(tk);
        }

        const input_tokens_copy = try allocator.dupe(u32, final_tokens);
        owned_input_tokens = input_tokens_copy;

        var generated = std.ArrayList(u32).init(allocator);
        defer generated.deinit();
        try generated.appendSlice(final_tokens);

        const max_new_tokens = request.max_tokens orelse 32;
        var gen_step: usize = 0;
        while (gen_step < max_new_tokens) : (gen_step += 1) {
            var next_token: u32 = 0;

            if (self.model.?.rsf != null and self.embedding != null) {
                const dim = (self.model.?.rsf.?.ctrl orelse break).dim;
                const flow_width = dim * 2;

                var context_emb = self.embedding.?.forward(allocator, generated.items, generated.items.len) catch null;
                defer if (context_emb) |*t| t.deinit();

                if (context_emb) |et| {
                    const ctx_len = @max(generated.items.len, 1);
                    var context_input = Tensor.init(allocator, &.{ ctx_len, flow_width }) catch break;
                    defer context_input.deinit();
                    const total = ctx_len * flow_width;
                    const copy_len = @min(et.data.len, total);
                    @memcpy(context_input.data[0..copy_len], et.data[0..copy_len]);
                    if (copy_len < context_input.data.len) @memset(context_input.data[copy_len..], 0.0);

                    var step_pass = self.runGenerationGraphPass(allocator, generated.items, ctx_len) catch break;
                    defer step_pass.deinit(allocator);

                    var context_output = Tensor.init(allocator, &.{ ctx_len, flow_width }) catch break;
                    defer context_output.deinit();
                    @memcpy(context_output.data, context_input.data);

                    const forward_ok = if (self.model.?.rsf.?.forwardSequence(&context_output, &step_pass.mask)) |_| true else |_| false;

                    if (forward_ok) {
                        const inversion_consistent = self.model.?.rsf.?.verifySequenceInvertible(
                            &context_input,
                            &step_pass.mask,
                            0.05,
                            0.05,
                        ) catch false;
                        if (inversion_consistent) {
                            const last_start = (ctx_len - 1) * flow_width;
                            const last_row = context_output.data[last_start .. last_start + flow_width];
                            if (step_pass.latents) |*latents| {
                                self.refineFlowRowWithScatterFlow(allocator, last_row, latents.items) catch {};
                            }
                            next_token = self.selectTokenFromFlowState(last_row) catch 0;
                        }
                    }
                }
            }

            if (next_token == 0) {
                if (self.ssi) |*ssi_idx| {
                    if (generated.items.len > final_tokens.len) {
                        const start_idx = if (generated.items.len > 4) generated.items.len - 4 else 0;
                        const recent = generated.items[start_idx..];
                        const candidates = ssi_idx.retrieveTopK(recent, 5, allocator) catch null;
                        if (candidates) |cands| {
                            defer {
                                for (cands) |*c| {
                                    c.deinit(allocator);
                                }
                                allocator.free(cands);
                            }
                            if (cands.len > 0) {
                                var best_score: f64 = -std.math.inf(f64);
                                var best_token: u32 = 0;
                                for (cands) |cand| {
                                    if (cand.tokens.len > 0 and cand.score > best_score) {
                                        best_score = cand.score;
                                        best_token = cand.tokens[0];
                                    }
                                }
                                if (best_token != 0) {
                                    next_token = best_token;
                                }
                            }
                        }
                    }
                }
            }

            if (next_token == 0) break;

            try generated.append(next_token);
        }

        var generated_text: ?[]const u8 = null;
        if (generated.items.len > final_tokens.len) {
            const new_tokens = generated.items[final_tokens.len..];
            var text_buf = std.ArrayList(u8).init(allocator);
            self.model.?.mgt.?.decode(new_tokens, &text_buf) catch {};
            generated_text = try text_buf.toOwnedSlice();
        }
        owned_generated_text = generated_text;

        const generated_tokens_slice = if (generated.items.len > final_tokens.len)
            try allocator.dupe(u32, generated.items[final_tokens.len..])
        else
            try allocator.alloc(u32, 0);
        owned_generated_tokens = generated_tokens_slice;

        const end_time = std.time.milliTimestamp();
        const processing_time = @as(f64, @floatFromInt(end_time - start_time));

        var response = InferenceResponse{
            .tokens = generated_tokens_slice,
            .text = generated_text,
            .input_tokens = input_tokens_copy,
            .embeddings = embeddings,
            .processing_time_ms = processing_time,
        };
        owned_embeddings = null;
        owned_input_tokens = null;
        owned_generated_text = null;
        owned_generated_tokens = null;
        defer response.deinit(allocator);

        const json = try response.toJson(allocator);
        defer allocator.free(json);

        var response_buf = std.ArrayList(u8).init(allocator);
        defer response_buf.deinit();
        var writer = response_buf.writer();

        try writer.writeAll("HTTP/1.1 200 OK\r\n");
        try writer.writeAll("Content-Type: application/json\r\n");
        try writer.writeAll("Cache-Control: no-cache\r\n");
        try writer.writeAll("Access-Control-Allow-Origin: *\r\n");
        if (keep_alive) {
            try writer.writeAll("Connection: keep-alive\r\n");
        } else {
            try writer.writeAll("Connection: close\r\n");
        }
        try writer.print("Content-Length: {d}\r\n", .{json.len});
        try writer.writeAll("\r\n");
        try writer.writeAll(json);

        _ = stream.writeAll(response_buf.items) catch {};
    }

    fn handleBatchInference(self: *InferenceServer, stream: net.Stream, body: []const u8, allocator: Allocator, keep_alive: bool) !void {
        if (!self.isModelLoaded()) {
            try self.sendError(stream, "Model not loaded", 503);
            return;
        }

        var batch_req = BatchInferenceRequest.fromJson(allocator, body) catch {
            try self.sendError(stream, "Invalid JSON request", 400);
            return;
        };
        defer batch_req.deinit(allocator);

        var results = std.ArrayList([]u8).init(allocator);
        defer {
            for (results.items) |r| {
                allocator.free(r);
            }
            results.deinit();
        }

        var list = std.ArrayList(u8).init(allocator);
        errdefer list.deinit();
        var writer = list.writer();

        try writer.writeAll("{\"results\":[");

        self.inference_mutex.lock();
        defer self.inference_mutex.unlock();

        var ti: usize = 0;
        while (ti < batch_req.texts.len) : (ti += 1) {
            if (ti > 0) try writer.writeAll(",");

            const batch_start_time = std.time.milliTimestamp();

            var tokens = std.ArrayList(u32).init(allocator);
            defer tokens.deinit();
            self.model.?.mgt.?.encode(batch_req.texts[ti], &tokens) catch {
                try writer.writeAll("{\"error\":\"Encoding failed\"}");
                continue;
            };

            const max_gen_tokens = batch_req.max_tokens orelse 32;

            if (self.model.?.rsf != null) {
                const dim = (self.model.?.rsf.?.ctrl orelse {
                    try writer.writeAll("{\"error\":\"RSF not initialized\"}");
                    continue;
                }).dim;
                const flow_width = dim * 2;
                const row_count = @max(tokens.items.len, 1);

                var emb_tensor = if (self.embedding) |*emb|
                    emb.forward(allocator, tokens.items, tokens.items.len) catch null
                else
                    null;
                defer if (emb_tensor) |*t| t.deinit();

                var prompt_input = if (emb_tensor) |et| blk: {
                    var t = try Tensor.init(allocator, &.{ row_count, flow_width });
                    const total = row_count * flow_width;
                    const copy_len = @min(et.data.len, total);
                    @memcpy(t.data[0..copy_len], et.data[0..copy_len]);
                    if (copy_len < t.data.len) @memset(t.data[copy_len..], 0.0);
                    break :blk t;
                } else blk: {
                    var t = try Tensor.init(allocator, &.{ row_count, flow_width });
                    var row: usize = 0;
                    while (row < row_count) : (row += 1) {
                        const token_value: f32 = if (row < tokens.items.len)
                            @as(f32, @floatFromInt(tokens.items[row])) / 1000.0
                        else
                            0.0;
                        var c: usize = 0;
                        while (c < flow_width) : (c += 1) {
                            t.data[row * flow_width + c] = token_value;
                        }
                    }
                    break :blk t;
                };
                defer prompt_input.deinit();

                var graph_pass = self.runGenerationGraphPass(allocator, tokens.items, row_count) catch {
                    try writer.writeAll("{\"error\":\"Forward failed\"}");
                    continue;
                };
                defer graph_pass.deinit(allocator);

                var prompt_output = try Tensor.init(allocator, &.{ row_count, flow_width });
                defer prompt_output.deinit();
                @memcpy(prompt_output.data, prompt_input.data);

                _ = self.model.?.rsf.?.forwardSequence(&prompt_output, &graph_pass.mask) catch {};
            }

            var generated = std.ArrayList(u32).init(allocator);
            defer generated.deinit();
            try generated.appendSlice(tokens.items);

            var gen_step: usize = 0;
            while (gen_step < max_gen_tokens) : (gen_step += 1) {
                var next_token: u32 = 0;

                if (self.model.?.rsf != null and self.embedding != null) {
                    const dim = (self.model.?.rsf.?.ctrl orelse break).dim;
                    const flow_width = dim * 2;

                    var context_emb = self.embedding.?.forward(allocator, generated.items, generated.items.len) catch null;
                    defer if (context_emb) |*t| t.deinit();

                    if (context_emb) |et| {
                        const ctx_len = @max(generated.items.len, 1);
                        var context_input = Tensor.init(allocator, &.{ ctx_len, flow_width }) catch break;
                        defer context_input.deinit();
                        const total = ctx_len * flow_width;
                        const copy_len = @min(et.data.len, total);
                        @memcpy(context_input.data[0..copy_len], et.data[0..copy_len]);
                        if (copy_len < context_input.data.len) @memset(context_input.data[copy_len..], 0.0);

                        var step_pass = self.runGenerationGraphPass(allocator, generated.items, ctx_len) catch break;
                        defer step_pass.deinit(allocator);

                        var context_output = Tensor.init(allocator, &.{ ctx_len, flow_width }) catch break;
                        defer context_output.deinit();
                        @memcpy(context_output.data, context_input.data);

                        const forward_ok = if (self.model.?.rsf.?.forwardSequence(&context_output, &step_pass.mask)) |_| true else |_| false;

                        if (forward_ok) {
                            const inversion_consistent = self.model.?.rsf.?.verifySequenceInvertible(
                                &context_input,
                                &step_pass.mask,
                                0.05,
                                0.05,
                            ) catch false;
                            if (inversion_consistent) {
                                const last_start = (ctx_len - 1) * flow_width;
                                const last_row = context_output.data[last_start .. last_start + flow_width];
                                if (step_pass.latents) |*latents| {
                                    self.refineFlowRowWithScatterFlow(allocator, last_row, latents.items) catch {};
                                }
                                next_token = self.selectTokenFromFlowState(last_row) catch 0;
                            }
                        }
                    }
                }

                if (next_token == 0) {
                    if (self.ssi) |*ssi_idx| {
                        if (generated.items.len > tokens.items.len) {
                            const start_idx = if (generated.items.len > 4) generated.items.len - 4 else 0;
                            const recent = generated.items[start_idx..];
                            const candidates = ssi_idx.retrieveTopK(recent, 5, allocator) catch null;
                            if (candidates) |cands| {
                                defer {
                                    for (cands) |*c| {
                                        c.deinit(allocator);
                                    }
                                    allocator.free(cands);
                                }
                                if (cands.len > 0) {
                                    var best_score: f64 = -std.math.inf(f64);
                                    var best_token: u32 = 0;
                                    for (cands) |cand| {
                                        if (cand.tokens.len > 0 and cand.score > best_score) {
                                            best_score = cand.score;
                                            best_token = cand.tokens[0];
                                        }
                                    }
                                    if (best_token != 0) {
                                        next_token = best_token;
                                    }
                                }
                            }
                        }
                    }
                }

                if (next_token == 0) break;
                try generated.append(next_token);
            }

            _ = self.request_count.fetchAdd(1, .monotonic);

            var generated_text: ?[]const u8 = null;
            if (generated.items.len > tokens.items.len) {
                const new_tokens = generated.items[tokens.items.len..];
                var text_buf = std.ArrayList(u8).init(allocator);
                self.model.?.mgt.?.decode(new_tokens, &text_buf) catch {};
                generated_text = try text_buf.toOwnedSlice();
            }
            defer if (generated_text) |gt| allocator.free(gt);

            const batch_end_time = std.time.milliTimestamp();
            const processing_time = @as(f64, @floatFromInt(batch_end_time - batch_start_time));

            try writer.writeAll("{\"tokens\":[");
            var gi: usize = 0;
            while (gi < generated.items.len) : (gi += 1) {
                if (gi > 0) try writer.writeAll(",");
                try writer.print("{d}", .{generated.items[gi]});
            }
            try writer.writeAll("]");
            if (generated_text) |gt| {
                try writer.writeAll(",\"text\":\"");
                var ci: usize = 0;
                while (ci < gt.len) : (ci += 1) {
                    const c = gt[ci];
                    switch (c) {
                        '"' => try writer.writeAll("\\\""),
                        '\\' => try writer.writeAll("\\\\"),
                        '\n' => try writer.writeAll("\\n"),
                        '\r' => try writer.writeAll("\\r"),
                        '\t' => try writer.writeAll("\\t"),
                        else => {
                            if (c >= 0x20 and c < 0x7f) {
                                try writer.writeByte(c);
                            }
                        },
                    }
                }
                try writer.writeAll("\"");
            }
            try writer.print(",\"processing_time_ms\":{d:.2}", .{processing_time});
            try writer.writeByte('}');
        }

        try writer.writeAll("]}");

        const json = try list.toOwnedSlice();
        defer allocator.free(json);

        var response_buf = std.ArrayList(u8).init(allocator);
        defer response_buf.deinit();
        var rwriter = response_buf.writer();

        try rwriter.writeAll("HTTP/1.1 200 OK\r\n");
        try rwriter.writeAll("Content-Type: application/json\r\n");
        try rwriter.writeAll("Cache-Control: no-cache\r\n");
        try rwriter.writeAll("Access-Control-Allow-Origin: *\r\n");
        if (keep_alive) {
            try rwriter.writeAll("Connection: keep-alive\r\n");
        } else {
            try rwriter.writeAll("Connection: close\r\n");
        }
        try rwriter.print("Content-Length: {d}\r\n", .{json.len});
        try rwriter.writeAll("\r\n");
        try rwriter.writeAll(json);

        _ = stream.writeAll(response_buf.items) catch {};
    }

    fn symplecticInversionDriftPasses(
        self: *InferenceServer,
        allocator: Allocator,
        source_row: []const f32,
        copy_len: usize,
        flow_width: usize,
        output: []const f32,
    ) bool {
        if (flow_width == 0 or output.len < flow_width) return false;
        const model = if (self.model) |*m| m else return false;
        const rsf = if (model.rsf) |*r| r else return false;
        var check = Tensor.init(allocator, &.{ 1, flow_width }) catch return false;
        defer check.deinit();
        if (check.data.len < flow_width) return false;
        @memcpy(check.data[0..flow_width], output[0..flow_width]);
        rsf.*.inverse(&check) catch return false;
        var max_drift: f64 = 0.0;
        var ref_square_sum: f64 = 0.0;
        var index: usize = 0;
        while (index < flow_width) : (index += 1) {
            const expected: f32 = if (index < copy_len and index < source_row.len) source_row[index] else 0.0;
            const observed: f32 = check.data[index];
            if (!std.math.isFinite(observed) or !std.math.isFinite(expected)) return false;
            const delta = @as(f64, observed) - @as(f64, expected);
            const magnitude = @abs(delta);
            if (magnitude > max_drift) max_drift = magnitude;
            ref_square_sum += @as(f64, expected) * @as(f64, expected);
        }
        const rms_reference = @sqrt(ref_square_sum / @as(f64, @floatFromInt(flow_width)));
        const tolerance = 0.05 * @max(rms_reference, 1.0);
        return max_drift <= tolerance;
    }

    const GenerationGraphPass = struct {
        mask: RSFSequenceMask,
        latents: ?std.ArrayList(RSFLatentState),

        fn deinit(self: *GenerationGraphPass, allocator: Allocator) void {
            self.mask.deinit();
            if (self.latents) |*latents| {
                for (latents.items) |*latent| latent.deinit();
                latents.deinit();
            }
        }
    };

    fn rsfNativeGraphPass(
        self: *InferenceServer,
        allocator: Allocator,
        vpu: *VPU,
        graph: *SelfSimilarRelationalGraph,
        rsf: *RSF,
        tokens: []const u32,
        seq_len: usize,
    ) !GenerationGraphPass {
        _ = self;
        try graph.clear();

        var node_ids = std.ArrayList([]const u8).init(allocator);
        defer {
            for (node_ids.items) |id| allocator.free(id);
            node_ids.deinit();
        }
        var first_seen = std.AutoHashMap(u32, usize).init(allocator);
        defer first_seen.deinit();

        for (tokens, 0..) |tok, pos| {
            const id = try std.fmt.allocPrint(allocator, "p{d:0>6}", .{pos});
            node_ids.append(id) catch |err| {
                allocator.free(id);
                return err;
            };
            var payload: [4]u8 = undefined;
            std.mem.writeInt(u32, &payload, tok, .little);
            const node = try core_relational.Node.init(
                allocator,
                id,
                &payload,
                core_relational.nsir_core.Qubit.initBasis0(),
                0.0,
            );
            try graph.addNode(node);
            if (first_seen.get(tok)) |first| {
                const prev = node_ids.items[first];
                const skip_edge = try core_relational.Edge.init(
                    allocator,
                    prev,
                    id,
                    .coherent,
                    1.0,
                    core_relational.Complex(f64).init(1.0, 0.0),
                    0.0,
                );
                try graph.addEdge(prev, id, skip_edge);
            } else {
                try first_seen.put(tok, pos);
            }
            if (pos > 0) {
                const prev = node_ids.items[pos - 1];
                const chain_edge = try core_relational.Edge.init(
                    allocator,
                    prev,
                    id,
                    .coherent,
                    1.0,
                    core_relational.Complex(f64).init(1.0, 0.0),
                    0.0,
                );
                try graph.addEdge(prev, id, chain_edge);
            }
        }

        var latents = try vpu.computeGraphLatents(graph, rsf, allocator);
        errdefer {
            for (latents.items) |*latent| latent.deinit();
            latents.deinit();
        }

        var mask = try vpu.buildRelationalCausalMask(allocator, graph, node_ids.items);
        if (mask.nnz == 0) {
            mask.deinit();
            return .{ .mask = try RSFSequenceMask.initCausal(allocator, seq_len), .latents = latents };
        }
        return .{ .mask = mask, .latents = latents };
    }

    /// Mirrors `tokens` into the NSIR graph (one node per position, chain plus
    /// first-occurrence edges) and runs the VPU's RSF-native path over it:
    /// `computeGraphLatents` re-weights every edge by the measured latent
    /// cosine, and `buildRelationalCausalMask` turns the graph into the causal
    /// mask consumed by `forwardSequence`. Any failure degrades to a plain
    /// causal mask with no latents. The caller owns the returned pass and must
    /// call `deinit`.
    fn runGenerationGraphPass(
        self: *InferenceServer,
        allocator: Allocator,
        tokens: []const u32,
        seq_len: usize,
    ) !GenerationGraphPass {
        const Fallback = struct {
            fn causal(alloc: Allocator, n: usize) !GenerationGraphPass {
                return .{ .mask = try RSFSequenceMask.initCausal(alloc, n), .latents = null };
            }
        };

        if (seq_len == 0 or tokens.len != seq_len) return try Fallback.causal(allocator, seq_len);
        const rsf = if (self.model) |*model| model.rsf else null;
        const vpu = if (self.vpu) |*unit| unit else null;
        const graph = if (self.nsir_graph) |*g| g else null;
        if (rsf == null or vpu == null or graph == null) return try Fallback.causal(allocator, seq_len);

        if (self.rsfNativeGraphPass(allocator, vpu.?, graph.?, rsf.?, tokens, seq_len)) |pass| {
            return pass;
        } else |_| {
            return try Fallback.causal(allocator, seq_len);
        }
    }

    /// Scatters the current flow row through the RSF coupling stack with the
    /// VPU's `scatterFlowPropagate`, gated per channel by the measured
    /// sparsity of the graph latents (row = last position, matching the flow
    /// row's position). Writes the refined values back into `row` in place.
    fn refineFlowRowWithScatterFlow(
        self: *InferenceServer,
        allocator: Allocator,
        row: []f32,
        latents: []RSFLatentState,
    ) !void {
        const rsf = if (self.model) |*model| model.rsf else null;
        const vpu = if (self.vpu) |*unit| unit else null;
        const rsf_ptr = rsf orelse return;
        const vpu_ptr = vpu orelse return;
        if (latents.len == 0) return;
        const dim = try rsf_ptr.dim();
        if (row.len != dim * 2) return;

        var state = try RSFLatentState.init(allocator, rsf_ptr, 1);
        defer state.deinit();
        {
            const even = try state.evenView();
            const odd = try state.oddView();
            try even.copyRowFrom(0, row[0..dim]);
            try odd.copyRowFrom(0, row[dim .. dim * 2]);
        }

        var gate = try vpu_ptr.latentChannelMask(latents, SCATTER_FLOW_GATE_THRESHOLD, allocator);
        defer gate.deinit();
        const layers = try rsf_ptr.layerCount();
        try vpu_ptr.scatterFlowPropagate(&state, &gate, latents.len - 1, rsf_ptr, layers);

        const even = try state.evenView();
        const odd = try state.oddView();
        var d: usize = 0;
        while (d < dim) : (d += 1) {
            row[d] = try even.get(0, d);
            row[dim + d] = try odd.get(0, d);
        }
    }

    fn selectTokenFromFlowState(self: *InferenceServer, flow_state: []const f32) !u32 {
        if (self.embedding == null) return 0;
        const source = &self.embedding.?;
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

        var best_token: u32 = 0;
        var best_similarity: f64 = -std.math.inf(f64);
        var found_candidate = false;

        var token_index: usize = RESERVED_TOKEN_COUNT;
        while (token_index < source.vocab_size) : (token_index += 1) {
            const row_start = token_index * width;
            const row_end = row_start + width;
            if (row_end > source.weight.data.len) break;
            const candidate_row = source.weight.data[row_start..row_end];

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
            if (similarity > best_similarity) {
                best_similarity = similarity;
                best_token = @intCast(token_index);
                found_candidate = true;
            }
        }

        if (!found_candidate) return 0;
        return best_token;
    }

    fn sendError(self: *InferenceServer, stream: net.Stream, message: []const u8, status_code: u16) !void {
        var json_list = std.ArrayList(u8).init(self.allocator);
        defer json_list.deinit();
        var jwriter = json_list.writer();

        try jwriter.writeAll("{\"error\":\"");
        var mi: usize = 0;
        while (mi < message.len) : (mi += 1) {
            const c = message[mi];
            switch (c) {
                '"' => try jwriter.writeAll("\\\""),
                '\\' => try jwriter.writeAll("\\\\"),
                else => try jwriter.writeByte(c),
            }
        }
        try jwriter.writeAll("\"}");

        const json = json_list.items;

        const status_text = switch (status_code) {
            400 => "Bad Request",
            401 => "Unauthorized",
            404 => "Not Found",
            413 => "Payload Too Large",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            else => "Error",
        };

        var resp_list = std.ArrayList(u8).init(self.allocator);
        defer resp_list.deinit();
        var rwriter = resp_list.writer();

        try rwriter.writeAll("HTTP/1.1 ");
        try rwriter.print("{d} {s}\r\n", .{ status_code, status_text });
        try rwriter.writeAll("Content-Type: application/json\r\n");
        try rwriter.writeAll("Cache-Control: no-cache\r\n");
        try rwriter.writeAll("Access-Control-Allow-Origin: *\r\n");
        try rwriter.writeAll("Connection: close\r\n");
        try rwriter.print("Content-Length: {d}\r\n", .{json.len});
        try rwriter.writeAll("\r\n");
        try rwriter.writeAll(json);

        _ = stream.writeAll(resp_list.items) catch {};
    }

    fn sendNotFound(self: *InferenceServer, stream: net.Stream) !void {
        try self.sendError(stream, "Endpoint not found", 404);
    }
};

pub const BatchInferenceRequest = struct {
    texts: [][]const u8,
    max_tokens: ?usize = null,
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

        var max_tokens: ?usize = null;
        if (root.object.get("max_tokens")) |mt| {
            if (mt == .integer) {
                if (mt.integer < 0) return error.InvalidMaxTokens;
                if (mt.integer > 1000000) return error.MaxTokensTooLarge;
                max_tokens = @intCast(mt.integer);
            }
        }

        var return_embeddings = false;
        if (root.object.get("return_embeddings")) |re| {
            if (re == .bool) {
                return_embeddings = re.bool;
            }
        }

        return BatchInferenceRequest{
            .texts = texts,
            .max_tokens = max_tokens,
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
