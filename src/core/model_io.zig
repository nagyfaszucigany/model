const std = @import("std");
const mem = std.mem;
const fs = std.fs;
const Allocator = mem.Allocator;
const RSF = @import("../processor/rsf.zig").RSF;
const Ranker = @import("../ranker/ranker.zig").Ranker;
const MGT = @import("../tokenizer/mgt.zig").MGT;
const sfd = @import("../optimizer/sfd.zig");
const nsir = @import("../core_relational/nsir_core.zig");
const LearnedEmbedding = @import("learned_embedding.zig").LearnedEmbedding;

pub const ModelError = error{
    InvalidMagicHeader,
    UnsupportedVersion,
    CorruptedData,
    ChecksumMismatch,
    InvalidMetadata,
    MissingComponent,
    InvalidUtf8,
};

pub const MAGIC_HEADER = "JAIDE40\x00";
pub const CURRENT_VERSION: u32 = 2;
const LEGACY_VERSION: u32 = 1;

const MAX_METADATA_SIZE = 10 * 1024 * 1024;

pub const ModelMetadata = struct {
    model_name: []const u8,
    version: u32,
    created_timestamp: i64,
    rsf_layers: usize,
    rsf_dim: usize,
    ranker_ngrams: usize,
    ranker_lsh_tables: usize,
    mgt_vocab_size: usize,
    description: []const u8,

    fn writeJsonEscapedString(writer: anytype, str: []const u8) !void {
        try writer.writeByte('"');
        for (str) |c| {
            switch (c) {
                '"' => try writer.writeAll("\\\""),
                '\\' => try writer.writeAll("\\\\"),
                '\n' => try writer.writeAll("\\n"),
                '\r' => try writer.writeAll("\\r"),
                '\t' => try writer.writeAll("\\t"),
                0x00...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                    try writer.print("\\u{x:0>4}", .{c});
                },
                else => try writer.writeByte(c),
            }
        }
        try writer.writeByte('"');
    }

    pub fn toJson(self: *const ModelMetadata, allocator: Allocator) ![]u8 {
        if (!std.unicode.utf8ValidateSlice(self.model_name) or !std.unicode.utf8ValidateSlice(self.description)) {
            return error.InvalidUtf8;
        }

        var list = std.ArrayList(u8).init(allocator);
        errdefer list.deinit();
        var writer = list.writer();

        try writer.writeAll("{\"model_name\":");
        try writeJsonEscapedString(writer, self.model_name);
        try writer.print(",\"version\":{},", .{self.version});
        try writer.print("\"created_timestamp\":{},", .{self.created_timestamp});
        try writer.print("\"rsf_layers\":{},", .{self.rsf_layers});
        try writer.print("\"rsf_dim\":{},", .{self.rsf_dim});
        try writer.print("\"ranker_ngrams\":{},", .{self.ranker_ngrams});
        try writer.print("\"ranker_lsh_tables\":{},", .{self.ranker_lsh_tables});
        try writer.print("\"mgt_vocab_size\":{},", .{self.mgt_vocab_size});
        try writer.writeAll("\"description\":");
        try writeJsonEscapedString(writer, self.description);
        try writer.writeAll("}");

        return try list.toOwnedSlice();
    }

    pub fn fromJson(allocator: Allocator, json: []const u8) !ModelMetadata {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();

        const root = parsed.value;
        if (root != .object) return ModelError.InvalidMetadata;
        const obj = root.object;

        const model_name_val = obj.get("model_name") orelse return ModelError.InvalidMetadata;
        const version_val = obj.get("version") orelse return ModelError.InvalidMetadata;
        const created_val = obj.get("created_timestamp") orelse return ModelError.InvalidMetadata;
        const rsf_layers_val = obj.get("rsf_layers") orelse return ModelError.InvalidMetadata;
        const rsf_dim_val = obj.get("rsf_dim") orelse return ModelError.InvalidMetadata;
        const ranker_ngrams_val = obj.get("ranker_ngrams") orelse return ModelError.InvalidMetadata;
        const ranker_lsh_val = obj.get("ranker_lsh_tables") orelse return ModelError.InvalidMetadata;
        const mgt_vocab_val = obj.get("mgt_vocab_size") orelse return ModelError.InvalidMetadata;
        const description_val = obj.get("description") orelse return ModelError.InvalidMetadata;

        const model_name = switch (model_name_val) {
            .string => |s| s,
            else => return ModelError.InvalidMetadata,
        };
        const version = switch (version_val) {
            .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @as(u32, @intCast(i)) else return ModelError.InvalidMetadata,
            else => return ModelError.InvalidMetadata,
        };
        const created = switch (created_val) {
            .integer => |i| i,
            else => return ModelError.InvalidMetadata,
        };
        const rsf_layers_raw = switch (rsf_layers_val) {
            .integer => |i| if (i >= 0 and i <= std.math.maxInt(usize)) i else return ModelError.InvalidMetadata,
            else => return ModelError.InvalidMetadata,
        };
        const rsf_dim_raw = switch (rsf_dim_val) {
            .integer => |i| if (i >= 0 and i <= std.math.maxInt(usize)) i else return ModelError.InvalidMetadata,
            else => return ModelError.InvalidMetadata,
        };
        const ranker_ngrams_raw = switch (ranker_ngrams_val) {
            .integer => |i| if (i >= 0 and i <= std.math.maxInt(usize)) i else return ModelError.InvalidMetadata,
            else => return ModelError.InvalidMetadata,
        };
        const ranker_lsh_raw = switch (ranker_lsh_val) {
            .integer => |i| if (i >= 0 and i <= std.math.maxInt(usize)) i else return ModelError.InvalidMetadata,
            else => return ModelError.InvalidMetadata,
        };
        const mgt_vocab_raw = switch (mgt_vocab_val) {
            .integer => |i| if (i >= 0 and i <= std.math.maxInt(usize)) i else return ModelError.InvalidMetadata,
            else => return ModelError.InvalidMetadata,
        };
        const description = switch (description_val) {
            .string => |s| s,
            else => return ModelError.InvalidMetadata,
        };

        const model_name_duped = try allocator.dupe(u8, model_name);
        errdefer allocator.free(model_name_duped);
        const description_duped = try allocator.dupe(u8, description);
        errdefer allocator.free(description_duped);

        return ModelMetadata{
            .model_name = model_name_duped,
            .version = version,
            .created_timestamp = created,
            .rsf_layers = @intCast(rsf_layers_raw),
            .rsf_dim = @intCast(rsf_dim_raw),
            .ranker_ngrams = @intCast(ranker_ngrams_raw),
            .ranker_lsh_tables = @intCast(ranker_lsh_raw),
            .mgt_vocab_size = @intCast(mgt_vocab_raw),
            .description = description_duped,
        };
    }

    pub fn deinit(self: *ModelMetadata, allocator: Allocator) void {
        allocator.free(self.model_name);
        allocator.free(self.description);
    }
};

pub const ModelFormat = struct {
    metadata: ModelMetadata,
    rsf: ?*RSF = null,
    ranker: ?*Ranker = null,
    mgt: ?*MGT = null,
    embedding: ?LearnedEmbedding = null,
    allocator: Allocator,

    pub fn init(allocator: Allocator, name: []const u8, description: []const u8) !ModelFormat {
        const timestamp = std.time.timestamp();
        const name_duped = try allocator.dupe(u8, name);
        errdefer allocator.free(name_duped);
        const desc_duped = try allocator.dupe(u8, description);
        errdefer allocator.free(desc_duped);

        return ModelFormat{
            .metadata = ModelMetadata{
                .model_name = name_duped,
                .version = CURRENT_VERSION,
                .created_timestamp = timestamp,
                .rsf_layers = 0,
                .rsf_dim = 0,
                .ranker_ngrams = 0,
                .ranker_lsh_tables = 0,
                .mgt_vocab_size = 0,
                .description = desc_duped,
            },
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *ModelFormat) void {
        if (self.rsf) |rsf| {
            rsf.deinit();
            self.allocator.destroy(rsf);
            self.rsf = null;
        }
        if (self.ranker) |ranker| {
            ranker.deinit();
            self.allocator.destroy(ranker);
            self.ranker = null;
        }
        if (self.mgt) |mgt| {
            mgt.deinit();
            self.allocator.destroy(mgt);
            self.mgt = null;
        }
        if (self.embedding) |*emb| {
            emb.deinit();
        }
        self.metadata.deinit(self.allocator);
    }

    pub fn setRSF(self: *ModelFormat, rsf: *RSF) void {
        self.rsf = rsf;
        if (rsf.ctrl) |c| {
            self.metadata.rsf_layers = c.num_layers;
            self.metadata.rsf_dim = c.dim;
        }
    }

    pub fn setRanker(self: *ModelFormat, ranker: *Ranker) void {
        self.ranker = ranker;
        self.metadata.ranker_ngrams = ranker.num_ngrams;
        self.metadata.ranker_lsh_tables = ranker.num_hash_functions;
    }

    pub fn setMGT(self: *ModelFormat, mgt: *MGT) void {
        self.mgt = mgt;
        self.metadata.mgt_vocab_size = mgt.vocabSize();
    }
};

fn startComponent(buffered: anytype, file: fs.File, present: bool) !?u64 {
    const writer = buffered.writer();
    try writer.writeByte(@intFromBool(present));
    if (!present) return null;
    try buffered.flush();
    const length_offset = try file.getPos();
    try writer.writeInt(u64, 0, .little);
    return length_offset;
}

fn finishComponent(buffered: anytype, file: fs.File, offset: u64) !void {
    try buffered.flush();
    const end = try file.getPos();
    var length: [8]u8 = undefined;
    mem.writeInt(u64, &length, end - offset - length.len, .little);
    try file.pwriteAll(&length, offset);
}

fn checksumFile(file: fs.File, length: u64) ![32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buffer: [64 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (offset < length) {
        const chunk = buffer[0..@min(buffer.len, length - offset)];
        if (try file.preadAll(chunk, offset) != chunk.len) return error.EndOfStream;
        hasher.update(chunk);
        offset += chunk.len;
    }
    return hasher.finalResult();
}

pub fn exportModel(model: *ModelFormat, path: []const u8) !void {
    var atomic = try fs.cwd().atomicFile(path, .{});
    defer atomic.deinit();
    const file = atomic.file;
    var buffered = std.io.bufferedWriter(file.writer());
    const writer = buffered.writer();
    var metadata = model.metadata;
    metadata.version = CURRENT_VERSION;
    if (model.rsf) |rsf| {
        metadata.rsf_layers = try rsf.layerCount();
        metadata.rsf_dim = try rsf.dim();
    } else {
        metadata.rsf_layers = 0;
        metadata.rsf_dim = 0;
    }
    if (model.ranker) |ranker| {
        const rsf = model.rsf orelse return ModelError.MissingComponent;
        if (ranker.model_id != rsf.id) return ModelError.CorruptedData;
        metadata.ranker_ngrams = ranker.num_ngrams;
        metadata.ranker_lsh_tables = ranker.num_hash_functions;
    } else {
        metadata.ranker_ngrams = 0;
        metadata.ranker_lsh_tables = 0;
    }
    metadata.mgt_vocab_size = if (model.mgt) |mgt| mgt.vocabSize() else 0;

    const json = try metadata.toJson(model.allocator);
    defer model.allocator.free(json);
    if (json.len > MAX_METADATA_SIZE) return ModelError.CorruptedData;
    try writer.writeAll(MAGIC_HEADER);
    try writer.writeInt(u32, CURRENT_VERSION, .little);
    try writer.writeInt(u32, @intCast(json.len), .little);
    try writer.writeAll(json);
    if (try startComponent(&buffered, file, model.rsf != null)) |offset| {
        try model.rsf.?.writeTo(writer);
        try finishComponent(&buffered, file, offset);
    }
    if (try startComponent(&buffered, file, model.ranker != null)) |offset| {
        try model.ranker.?.writeTo(writer);
        try finishComponent(&buffered, file, offset);
    }
    if (try startComponent(&buffered, file, model.mgt != null)) |offset| {
        const mgt = model.mgt.?;
        try writer.writeByte(@intFromEnum(mgt.language));
        try writer.writeByte(@intFromBool(mgt.allow_dynamic_tokens));
        try writer.writeByte(@intFromBool(mgt.max_vocab_size != null));
        if (mgt.max_vocab_size) |limit| try writer.writeInt(u32, limit, .little);
        try writer.writeInt(u64, mgt.root_min_frequency, .little);
        try writer.writeInt(u64, @intCast(mgt.root_capacity_divisor), .little);
        try writer.writeByte(@intFromEnum(mgt.root_evidence));
        try mgt.writeVocab(writer);
        try finishComponent(&buffered, file, offset);
    }
    if (try startComponent(&buffered, file, model.embedding != null)) |offset| {
        try model.embedding.?.writeTo(writer, true);
        try finishComponent(&buffered, file, offset);
    }
    try buffered.flush();

    const payload_size = try file.getPos();
    const checksum = checksum: {
        const reader_file = try atomic.dir.openFile(&atomic.tmp_path_buf, .{});
        defer reader_file.close();
        break :checksum try checksumFile(reader_file, payload_size);
    };
    try file.writeAll(&checksum);
    try file.sync();
    try atomic.finish();
    model.metadata = metadata;
}

fn BoundedReader(comptime ReaderType: type) type {
    return struct {
        const Self = @This();
        const Reader = std.io.GenericReader(*Self, ReaderType.Error, read);
        inner: ReaderType,
        remaining: u64,

        fn read(self: *Self, bytes: []u8) ReaderType.Error!usize {
            const count = try self.inner.read(bytes[0..@min(bytes.len, self.remaining)]);
            self.remaining -= count;
            return count;
        }

        fn reader(self: *Self) Reader {
            return .{ .context = self };
        }

        pub fn readByte(self: *Self) !u8 {
            var bytes: [1]u8 = undefined;
            try self.readNoEof(&bytes);
            return bytes[0];
        }

        pub fn readInt(self: *Self, comptime T: type, endian: std.builtin.Endian) !T {
            var bytes: [@sizeOf(T)]u8 = undefined;
            try self.readNoEof(&bytes);
            return mem.readInt(T, &bytes, endian);
        }

        pub fn readNoEof(self: *Self, bytes: []u8) !void {
            if (bytes.len > self.remaining) return error.EndOfStream;
            try self.inner.readNoEof(bytes);
            self.remaining -= bytes.len;
        }
    };
}

fn readBool(reader: anytype) !bool {
    return switch (try reader.readByte()) {
        0 => false,
        1 => true,
        else => ModelError.CorruptedData,
    };
}

fn componentLength(reader: anytype, version: u32) !?u64 {
    if (!try readBool(reader)) return null;
    const length: u64 = if (version == LEGACY_VERSION)
        try reader.readInt(u32, .little)
    else
        try reader.readInt(u64, .little);
    if (length == 0 or length > reader.remaining) return ModelError.CorruptedData;
    return length;
}

fn readLegacyRSF(allocator: Allocator, reader: anytype) !RSF {
    const layer_count = try reader.readInt(u64, .little);
    const dim = try reader.readInt(u64, .little);
    if (layer_count == 0 or dim == 0) return ModelError.CorruptedData;
    const per_layer_bytes = try std.math.add(u64, 48, try std.math.mul(u64, dim, 16));
    if (reader.remaining != try std.math.mul(u64, layer_count, per_layer_bytes)) return ModelError.CorruptedData;
    const model_dim = std.math.cast(usize, dim) orelse return ModelError.CorruptedData;
    const num_layers = std.math.cast(usize, layer_count) orelse return ModelError.CorruptedData;
    var rsf = try RSF.init(allocator, model_dim, num_layers);
    errdefer rsf.deinit();
    const width = try std.math.mul(usize, model_dim, 2);
    const scale = try allocator.alloc(f32, width);
    defer allocator.free(scale);
    const translate = try allocator.alloc(f32, width);
    defer allocator.free(translate);
    for (0..num_layers) |layer| {
        for ([_][]f32{ scale, translate }) |values| {
            if ((try reader.readInt(u64, .little)) != 2 or
                (try reader.readInt(u64, .little)) != dim or
                (try reader.readInt(u64, .little)) != 2)
                return ModelError.CorruptedData;
            for (values) |*value| {
                value.* = @bitCast(try reader.readInt(u32, .little));
                if (!std.math.isFinite(value.*)) return ModelError.CorruptedData;
            }
        }
        try rsf.writeLayerWeights(layer, scale, translate);
    }
    return rsf;
}

fn readLegacyRanker(allocator: Allocator, reader: anytype, rsf: *const RSF) !Ranker {
    if ((try reader.readByte()) != 1) return ModelError.UnsupportedVersion;
    const ngrams = try reader.readInt(u64, .little);
    const RankerConfig = @import("../ranker/ranker.zig").RankerConfig;
    if (ngrams == 0 or ngrams > RankerConfig.MAX_NGRAM_ORDER) return ModelError.CorruptedData;
    var weights: [RankerConfig.MAX_NGRAM_ORDER]f32 = undefined;
    for (weights[0..@intCast(ngrams)]) |*value| {
        value.* = @bitCast(try reader.readInt(u32, .little));
        if (!std.math.isFinite(value.*)) return ModelError.CorruptedData;
    }
    const hashes = try reader.readInt(u64, .little);
    if (reader.remaining < 8 or hashes == 0 or hashes != (reader.remaining - 8) / 16 or
        (reader.remaining - 8) % 16 != 0)
        return ModelError.CorruptedData;
    const count = std.math.cast(usize, hashes) orelse return ModelError.CorruptedData;
    const params = try allocator.alloc(u64, try std.math.mul(usize, count, 2));
    defer allocator.free(params);
    for (params) |*param| param.* = try reader.readInt(u64, .little);
    const seed = try reader.readInt(u64, .little);
    const ranker = try Ranker.init(allocator, @intCast(ngrams), count, seed, rsf);
    @memcpy(ranker.ngram_weights, weights[0..ranker.num_ngrams]);
    @memcpy(ranker.lsh_hash_params, params);
    return ranker;
}

fn readLegacyVocab(allocator: Allocator, reader: anytype) !MGT {
    const vocab_size = try reader.readInt(u32, .little);
    if (vocab_size > reader.remaining / 4) return ModelError.CorruptedData;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const temp = arena.allocator();
    const words = try temp.alloc([]const u8, vocab_size);
    for (words) |*word| {
        const length = try reader.readInt(u32, .little);
        if (length > reader.remaining) return ModelError.CorruptedData;
        const bytes = try temp.alloc(u8, length);
        try reader.readNoEof(bytes);
        word.* = bytes;
    }
    return MGT.init(allocator, words, &.{}, null, .english);
}

fn readVocab(allocator: Allocator, reader: anytype) !MGT {
    const language = std.meta.intToEnum(MGT.Language, try reader.readByte()) catch return ModelError.CorruptedData;
    const dynamic = try readBool(reader);
    const max_size: ?u32 = if (try readBool(reader)) try reader.readInt(u32, .little) else null;
    const min_frequency = try reader.readInt(u64, .little);
    const capacity_divisor = std.math.cast(usize, try reader.readInt(u64, .little)) orelse return ModelError.CorruptedData;
    if (min_frequency == 0 or capacity_divisor == 0) return ModelError.CorruptedData;
    const evidence = std.meta.intToEnum(MGT.RootEvidence, try reader.readByte()) catch return ModelError.CorruptedData;
    var mgt = try MGT.init(allocator, &.{}, &.{}, max_size, language);
    errdefer mgt.deinit();
    mgt.root_min_frequency = min_frequency;
    mgt.root_capacity_divisor = capacity_divisor;
    mgt.root_evidence = evidence;
    try mgt.readVocab(reader.reader(), reader.remaining);
    mgt.allow_dynamic_tokens = dynamic;
    return mgt;
}

pub fn importModel(path: []const u8, allocator: Allocator) !ModelFormat {
    const file = try fs.cwd().openFile(path, .{});
    defer file.close();
    const file_size = try file.getEndPos();
    const checksum_size = 32;
    if (file_size < MAGIC_HEADER.len + 8 + checksum_size) return ModelError.InvalidMagicHeader;
    const payload_size = file_size - checksum_size;
    var checksum: [checksum_size]u8 = undefined;
    if (try file.preadAll(&checksum, payload_size) != checksum.len) return error.EndOfStream;
    const calculated = try checksumFile(file, payload_size);
    if (!mem.eql(u8, &calculated, &checksum)) return ModelError.ChecksumMismatch;

    var buffered = std.io.bufferedReader(file.reader());
    const reader = buffered.reader();
    var payload = BoundedReader(@TypeOf(reader)){ .inner = reader, .remaining = payload_size };
    var magic: [MAGIC_HEADER.len]u8 = undefined;
    try payload.readNoEof(&magic);
    if (!mem.eql(u8, &magic, MAGIC_HEADER)) return ModelError.InvalidMagicHeader;
    const version = try payload.readInt(u32, .little);
    if (version != CURRENT_VERSION and version != LEGACY_VERSION) return ModelError.UnsupportedVersion;
    const metadata_len = try payload.readInt(u32, .little);
    if (metadata_len > MAX_METADATA_SIZE or metadata_len > payload.remaining) return ModelError.CorruptedData;
    const json = try allocator.alloc(u8, metadata_len);
    defer allocator.free(json);
    try payload.readNoEof(json);
    var model = ModelFormat{
        .metadata = try ModelMetadata.fromJson(allocator, json),
        .allocator = allocator,
    };
    errdefer model.deinit();
    const payload_reader = payload.reader();
    const Component = BoundedReader(@TypeOf(payload_reader));

    if (try componentLength(&payload, version)) |length| {
        var component = Component{ .inner = payload_reader, .remaining = length };
        const rsf = try allocator.create(RSF);
        errdefer allocator.destroy(rsf);
        rsf.* = if (version == LEGACY_VERSION) try readLegacyRSF(allocator, &component) else try RSF.readFrom(allocator, &component, length, null);
        errdefer rsf.deinit();
        if (component.remaining != 0) return ModelError.CorruptedData;
        model.metadata.rsf_dim = try rsf.dim();
        model.metadata.rsf_layers = try rsf.layerCount();
        model.rsf = rsf;
    }

    if (try componentLength(&payload, version)) |length| {
        var component = Component{ .inner = payload_reader, .remaining = length };
        const rsf = model.rsf orelse return ModelError.MissingComponent;
        const ranker = try allocator.create(Ranker);
        errdefer allocator.destroy(ranker);
        if (version == LEGACY_VERSION) {
            ranker.* = try readLegacyRanker(allocator, &component, rsf);
        } else {
            ranker.* = try Ranker.init(allocator, 1, 1, 0, rsf);
            errdefer ranker.deinit();
            try ranker.readFrom(&component, length);
        }
        errdefer ranker.deinit();
        if (component.remaining != 0) return ModelError.CorruptedData;
        model.metadata.ranker_ngrams = ranker.num_ngrams;
        model.metadata.ranker_lsh_tables = ranker.num_hash_functions;
        model.ranker = ranker;
    }

    if (try componentLength(&payload, version)) |length| {
        var component = Component{ .inner = payload_reader, .remaining = length };
        const mgt = try allocator.create(MGT);
        errdefer allocator.destroy(mgt);
        mgt.* = if (version == LEGACY_VERSION) try readLegacyVocab(allocator, &component) else try readVocab(allocator, &component);
        errdefer mgt.deinit();
        if (component.remaining != 0) return ModelError.CorruptedData;
        model.metadata.mgt_vocab_size = mgt.vocabSize();
        model.mgt = mgt;
    }

    if (version == LEGACY_VERSION) {
        if (payload.remaining != 0) return ModelError.CorruptedData;
        const embedding_path = try std.fmt.allocPrint(allocator, "{s}.embedding", .{path});
        defer allocator.free(embedding_path);
        model.embedding = LearnedEmbedding.load(allocator, embedding_path) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
    } else if (try componentLength(&payload, version)) |length| {
        var component = Component{ .inner = payload_reader, .remaining = length };
        model.embedding = try LearnedEmbedding.readFrom(allocator, &component, length);
        if (component.remaining != 0) return ModelError.CorruptedData;
    }
    if (payload.remaining != 0) return ModelError.CorruptedData;
    return model;
}

pub fn saveSFDState(optimizer: *const sfd.SFD, path: []const u8) !void {
    try optimizer.saveState(path);
}

pub fn loadSFDState(optimizer: *sfd.SFD, path: []const u8) !void {
    try optimizer.loadState(path);
}

pub fn saveNSIRGraph(graph: *nsir.SelfSimilarRelationalGraph, path: []const u8) !void {
    var atomic = try fs.cwd().atomicFile(path, .{});
    defer atomic.deinit();

    var buffered = std.io.bufferedWriter(atomic.file.writer());
    var writer = buffered.writer();

    const node_count: u32 = @intCast(graph.nodes.count());
    try writer.writeInt(u32, node_count, .little);

    var node_it = graph.nodes.iterator();
    while (node_it.next()) |entry| {
        const node = entry.value_ptr.*;
        const id_len: u32 = @intCast(node.id.len);
        try writer.writeInt(u32, id_len, .little);
        try writer.writeAll(node.id);
        try writer.writeAll(mem.asBytes(&node.qubit.a.re));
        try writer.writeAll(mem.asBytes(&node.qubit.a.im));
        try writer.writeAll(mem.asBytes(&node.qubit.b.re));
        try writer.writeAll(mem.asBytes(&node.qubit.b.im));
    }

    const edge_key_count: u32 = @intCast(graph.edges.count());
    try writer.writeInt(u32, edge_key_count, .little);

    var edge_it = graph.edges.iterator();
    while (edge_it.next()) |entry| {
        const key = entry.key_ptr.*;
        const edge_list = entry.value_ptr.*;

        const src_len: u32 = @intCast(key.source.len);
        try writer.writeInt(u32, src_len, .little);
        try writer.writeAll(key.source);

        const tgt_len: u32 = @intCast(key.target.len);
        try writer.writeInt(u32, tgt_len, .little);
        try writer.writeAll(key.target);

        const count: u32 = @intCast(edge_list.items.len);
        try writer.writeInt(u32, count, .little);

        for (edge_list.items) |edge| {
            try writer.writeAll(mem.asBytes(&edge.weight));
            try writer.writeByte(@intFromEnum(edge.quality));
        }
    }

    try buffered.flush();
    try atomic.file.sync();
    try atomic.finish();
}

pub fn loadNSIRGraph(graph: *nsir.SelfSimilarRelationalGraph, path: []const u8, allocator: Allocator) !void {
    const file = try fs.cwd().openFile(path, .{});
    defer file.close();

    var buffered = std.io.bufferedReader(file.reader());
    const raw_reader = buffered.reader();
    var bounded = BoundedReader(@TypeOf(raw_reader)){ .inner = raw_reader, .remaining = try file.getEndPos() };
    const reader = &bounded;

    const node_count = try reader.readInt(u32, .little);

    var i: u32 = 0;
    while (i < node_count) : (i += 1) {
        const id_len = try reader.readInt(u32, .little);
        if (id_len > reader.remaining) return ModelError.CorruptedData;
        const id = try allocator.alloc(u8, id_len);
        defer allocator.free(id);
        try reader.readNoEof(id);

        var a_re: f64 = undefined;
        var a_im: f64 = undefined;
        var b_re: f64 = undefined;
        var b_im: f64 = undefined;
        try reader.readNoEof(mem.asBytes(&a_re));
        try reader.readNoEof(mem.asBytes(&a_im));
        try reader.readNoEof(mem.asBytes(&b_re));
        try reader.readNoEof(mem.asBytes(&b_im));

        const qubit = nsir.Qubit{
            .a = std.math.Complex(f64).init(a_re, a_im),
            .b = std.math.Complex(f64).init(b_re, b_im),
        };

        var node = try nsir.Node.init(graph.allocator, id, &.{}, qubit, 0.0);
        errdefer node.deinit();
        try graph.addNode(node);
    }

    const edge_key_count = try reader.readInt(u32, .little);

    var j: u32 = 0;
    while (j < edge_key_count) : (j += 1) {
        const src_len = try reader.readInt(u32, .little);
        if (src_len > reader.remaining) return ModelError.CorruptedData;
        const source = try allocator.alloc(u8, src_len);
        defer allocator.free(source);
        try reader.readNoEof(source);

        const tgt_len = try reader.readInt(u32, .little);
        if (tgt_len > reader.remaining) return ModelError.CorruptedData;
        const target = try allocator.alloc(u8, tgt_len);
        defer allocator.free(target);
        try reader.readNoEof(target);

        const count = try reader.readInt(u32, .little);

        var k: u32 = 0;
        while (k < count) : (k += 1) {
            var weight: f64 = undefined;
            try reader.readNoEof(mem.asBytes(&weight));
            const quality_byte = try reader.readByte();
            const quality = std.meta.intToEnum(nsir.EdgeQuality, quality_byte) catch return ModelError.CorruptedData;
            if (!std.math.isFinite(weight)) return ModelError.CorruptedData;

            const edge = try nsir.Edge.init(
                allocator,
                source,
                target,
                quality,
                weight,
                std.math.Complex(f64).init(0.0, 0.0),
                0.0,
            );
            try graph.addEdge(source, target, edge);
        }
    }
    if (reader.remaining != 0) return ModelError.CorruptedData;
}
