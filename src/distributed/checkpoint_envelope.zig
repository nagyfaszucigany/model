const std = @import("std");

pub const MAGIC = [8]u8{ 'J', 'A', 'I', 'D', 'E', 'C', 'K', 'P' };
pub const FORMAT_VERSION: u32 = 10;
pub const MAX_BYTES: u64 = 1 << 40;

pub const TrainingCursor = struct {
    epoch: u64 = 0,
    next_batch: u64 = 0,
    selected_windows: u64 = 0,
    world_size: u64 = 0,
    batches: u64 = 0,
    weighted_loss: f64 = 0,
    weight: f64 = 0,
    dataset: [32]u8 = @splat(0),
    tokenizer: [32]u8 = @splat(0),
    embedding_interval: u64 = 0,
    embedding_target: f32 = 1,
    embedding_lr_scale: f32 = 1,
    embedding_damping: f32 = 1e-8,
    embedding_trust_ratio: f32 = 0.1,
    rsf_enabled: bool = true,
    baseline_rms: f32 = 0,
    collapse_steps: u64 = 0,

    pub fn write(self: TrainingCursor, writer: anytype) !void {
        try writer.writeInt(u32, 2, .little);
        for ([_]u64{ self.epoch, self.next_batch, self.selected_windows, self.world_size, self.batches, @bitCast(self.weighted_loss), @bitCast(self.weight) }) |v| try writer.writeInt(u64, v, .little);
        try writer.writeAll(&self.dataset);
        try writer.writeAll(&self.tokenizer);
        try writer.writeInt(u64, self.embedding_interval, .little);
        try writeF32(writer, self.embedding_target);
        try writer.writeByte(@intFromBool(self.rsf_enabled));
        try writeF32(writer, self.baseline_rms);
        try writer.writeInt(u64, self.collapse_steps, .little);
        try writeF32(writer, self.embedding_lr_scale);
        try writeF32(writer, self.embedding_damping);
        try writeF32(writer, self.embedding_trust_ratio);
    }
    pub fn read(reader: anytype) !TrainingCursor {
        const schema = try reader.readInt(u32, .little);
        if (schema != 1 and schema != 2) return error.InvalidTrainingCursor;
        var c = TrainingCursor{};
        for ([_]*u64{ &c.epoch, &c.next_batch, &c.selected_windows, &c.world_size, &c.batches }) |v| v.* = try reader.readInt(u64, .little);
        c.weighted_loss = @bitCast(try reader.readInt(u64, .little));
        c.weight = @bitCast(try reader.readInt(u64, .little));
        try reader.readNoEof(&c.dataset);
        try reader.readNoEof(&c.tokenizer);
        c.embedding_interval = try reader.readInt(u64, .little);
        c.embedding_target = try readF32(reader);
        c.rsf_enabled = try readBool(reader);
        c.baseline_rms = try readF32(reader);
        c.collapse_steps = try reader.readInt(u64, .little);
        if (schema == 2) {
            c.embedding_lr_scale = try readF32(reader);
            c.embedding_damping = try readF32(reader);
            c.embedding_trust_ratio = try readF32(reader);
            if (c.embedding_lr_scale <= 0 or c.embedding_damping < 1e-12 or c.embedding_trust_ratio <= 0 or c.embedding_trust_ratio > 1) return error.InvalidTrainingCursor;
        }
        if (c.embedding_target <= 0 or c.baseline_rms < 0 or !std.math.isFinite(c.weighted_loss) or !std.math.isFinite(c.weight) or c.weight < 0 or (c.next_batch > 0 and c.next_batch >= c.batches)) return error.InvalidTrainingCursor;
        return c;
    }
};

pub const VERSION: u32 = 7;
pub const CONTEXT_VERSION: u32 = 8;
pub const STREAM_VERSION: u32 = 9;
pub const CAUSAL_VERSION: u32 = 11;

pub fn supportedVersion(version: u32) bool {
    return version == VERSION or (version == CONTEXT_VERSION or version == STREAM_VERSION or version == CAUSAL_VERSION);
}

pub fn validContext(version: u32, dim: u64, frozen: bool) bool {
    return version == VERSION or ((version == CONTEXT_VERSION or version == STREAM_VERSION or version == CAUSAL_VERSION) and dim % @import("../core/context_embedding.zig").order == 0 and frozen);
}

pub const ENDIAN_MARKER: u32 = 0x01020304;
pub const TRAILER: u32 = 0xDEADBEEF;

pub const RSF_FISHER_WIDTH: usize = 3;

pub fn validRsFFisherComponent(index: usize, value: f32) bool {
    return std.math.isFinite(value) and (index == 1 or value >= 0.0);
}

pub fn writeF32Array(writer: anytype, values: []const f32, require_nonnegative: bool) !void {
    for (values) |value| {
        if (!std.math.isFinite(value) or (require_nonnegative and value < 0.0)) return error.InvalidWeightValue;
    }

    try writer.writeInt(u64, values.len, .little);
    if (comptime @import("builtin").cpu.arch.endian() == .little) {
        try writer.writeAll(std.mem.sliceAsBytes(values));
    } else {
        for (values) |value| try writer.writeInt(u32, @bitCast(value), .little);
    }
}

pub fn readRsFFisher(reader: anytype, rows: usize, destination: ?[]f32) !void {
    const block_count = try std.math.mul(usize, rows, RSF_FISHER_WIDTH);
    const diagonal_count = try std.math.mul(usize, rows, 2);
    const length = try reader.readInt(u64, .little);
    if (length != block_count and length != diagonal_count) return error.InvalidFisherShape;
    if (destination) |values| {
        if (values.len != block_count) return error.InvalidFisherShape;
    }

    for (0..rows) |row| {
        const first: f32 = @bitCast(try reader.readInt(u32, .little));
        const covariance: f32 = if (length == block_count) @bitCast(try reader.readInt(u32, .little)) else 0.0;
        const second: f32 = @bitCast(try reader.readInt(u32, .little));
        const block = [_]f32{ first, covariance, second };
        for (block, 0..) |value, index| {
            if (!validRsFFisherComponent(index, value)) return error.InvalidFisherValue;
        }
        if (!@import("../core/tensor.zig").validCovarianceBlocks(&block)) return error.InvalidFisherValue;
        if (destination) |values| @memcpy(values[row * RSF_FISHER_WIDTH ..][0..RSF_FISHER_WIDTH], &block);
    }
}

pub const Error = error{
    Truncated,
    ChecksumMismatch,
    MagicMismatch,
    VersionMismatch,
    EndiannessMismatch,
};

pub fn validate(data: []const u8, expected_magic: [8]u8, expected_version: u32) Error![]const u8 {
    if (data.len < expected_magic.len + @sizeOf(u32) * 3) return Error.Truncated;
    const payload = data[0 .. data.len - @sizeOf(u32)];
    const stored_checksum = std.mem.readInt(u32, data[data.len - 4 ..][0..4], .little);
    var checksum = std.hash.Crc32.init();
    checksum.update(payload);
    if (checksum.final() != stored_checksum) return Error.ChecksumMismatch;
    if (!std.mem.eql(u8, payload[0..expected_magic.len], expected_magic[0..])) return Error.MagicMismatch;
    const version_offset = expected_magic.len;
    if (std.mem.readInt(u32, payload[version_offset..][0..4], .little) != expected_version) return Error.VersionMismatch;
    const endian_offset: usize = if (expected_version == FORMAT_VERSION) version_offset + 8 else version_offset + 4;
    if (payload.len < endian_offset + 4) return Error.Truncated;
    if (std.mem.readInt(u32, payload[endian_offset..][0..4], .little) != ENDIAN_MARKER) return Error.EndiannessMismatch;
    return payload;
}

pub const Metadata = struct {
    global_step: u64,
    model_dim: u64,
    layer_count: u64,
    vocab_size: u64,
    local_batch_size: u64,
    learning_rate: f32,
    momentum: f32,
    fisher_gamma: f32,
    fisher_epsilon: f32,
    trust_ratio: f32,
    weight_floor: f32,
    optimizer_warmup_steps: u64,
    spectral_interval: u64,
    spectral_target_norm: f32,
    spectral_iterations: u64,
    reconstruction_alpha: f32,
    phase_a_steps: u64,
    phase_b_steps: u64,
    logdet_weight: f32,
    gradient_clip_norm: f32,
    grad_mean: bool,
    use_normalized_gradient_flow: bool,
    embedding_seed: u64,
    default_max_seq_len: u64,
    reasoning_cycles: u64,
    relational_pass_interval: u64,
    shuffle_target_control: bool,
    target_source_frozen: bool,
    spectral_depth_compensation: bool,
    shuffle_control_state: u64,
    relational_fast_mode: bool,
    clip_min: f32,
    clip_max: f32,
    rsf_optimizer_step: u64,
};

fn writeF32(writer: anytype, value: f32) !void {
    if (!std.math.isFinite(value)) return error.InvalidFloat;
    try writer.writeInt(u32, @as(u32, @bitCast(value)), .little);
}

fn readF32(reader: anytype) !f32 {
    const value: f32 = @bitCast(try reader.readInt(u32, .little));
    if (!std.math.isFinite(value)) return error.InvalidFloat;
    return value;
}

fn readBool(reader: anytype) !bool {
    return switch (try reader.readByte()) {
        0 => false,
        1 => true,
        else => error.InvalidBoolean,
    };
}

pub fn writeMetadata(writer: anytype, metadata: Metadata) !void {
    try writer.writeInt(u64, metadata.global_step, .little);
    try writer.writeInt(u64, metadata.model_dim, .little);
    try writer.writeInt(u64, metadata.layer_count, .little);
    try writer.writeInt(u64, metadata.vocab_size, .little);
    try writer.writeInt(u64, metadata.local_batch_size, .little);
    try writeF32(writer, metadata.learning_rate);
    try writeF32(writer, metadata.momentum);
    try writeF32(writer, metadata.fisher_gamma);
    try writeF32(writer, metadata.fisher_epsilon);
    try writeF32(writer, metadata.trust_ratio);
    try writeF32(writer, metadata.weight_floor);
    try writer.writeInt(u64, metadata.optimizer_warmup_steps, .little);
    try writer.writeInt(u64, metadata.spectral_interval, .little);
    try writeF32(writer, metadata.spectral_target_norm);
    try writer.writeInt(u64, metadata.spectral_iterations, .little);
    try writeF32(writer, metadata.reconstruction_alpha);
    try writer.writeInt(u64, metadata.phase_a_steps, .little);
    try writer.writeInt(u64, metadata.phase_b_steps, .little);
    try writeF32(writer, metadata.logdet_weight);
    try writeF32(writer, metadata.gradient_clip_norm);
    try writer.writeByte(@intFromBool(metadata.grad_mean));
    try writer.writeByte(@intFromBool(metadata.use_normalized_gradient_flow));
    try writer.writeInt(u64, metadata.embedding_seed, .little);
    try writer.writeInt(u64, metadata.default_max_seq_len, .little);
    try writer.writeInt(u64, metadata.reasoning_cycles, .little);
    try writer.writeInt(u64, metadata.relational_pass_interval, .little);
    try writer.writeByte(@intFromBool(metadata.shuffle_target_control));
    try writer.writeByte(@intFromBool(metadata.target_source_frozen));
    try writer.writeByte(@intFromBool(metadata.spectral_depth_compensation));
    try writer.writeInt(u64, metadata.shuffle_control_state, .little);
    try writer.writeByte(@intFromBool(metadata.relational_fast_mode));
    try writeF32(writer, metadata.clip_min);
    try writeF32(writer, metadata.clip_max);
    try writer.writeInt(u64, metadata.rsf_optimizer_step, .little);
}

pub fn readMetadata(reader: anytype) !Metadata {
    return .{
        .global_step = try reader.readInt(u64, .little),
        .model_dim = try reader.readInt(u64, .little),
        .layer_count = try reader.readInt(u64, .little),
        .vocab_size = try reader.readInt(u64, .little),
        .local_batch_size = try reader.readInt(u64, .little),
        .learning_rate = try readF32(reader),
        .momentum = try readF32(reader),
        .fisher_gamma = try readF32(reader),
        .fisher_epsilon = try readF32(reader),
        .trust_ratio = try readF32(reader),
        .weight_floor = try readF32(reader),
        .optimizer_warmup_steps = try reader.readInt(u64, .little),
        .spectral_interval = try reader.readInt(u64, .little),
        .spectral_target_norm = try readF32(reader),
        .spectral_iterations = try reader.readInt(u64, .little),
        .reconstruction_alpha = try readF32(reader),
        .phase_a_steps = try reader.readInt(u64, .little),
        .phase_b_steps = try reader.readInt(u64, .little),
        .logdet_weight = try readF32(reader),
        .gradient_clip_norm = try readF32(reader),
        .grad_mean = try readBool(reader),
        .use_normalized_gradient_flow = try readBool(reader),
        .embedding_seed = try reader.readInt(u64, .little),
        .default_max_seq_len = try reader.readInt(u64, .little),
        .reasoning_cycles = try reader.readInt(u64, .little),
        .relational_pass_interval = try reader.readInt(u64, .little),
        .shuffle_target_control = try readBool(reader),
        .target_source_frozen = try readBool(reader),
        .spectral_depth_compensation = try readBool(reader),
        .shuffle_control_state = try reader.readInt(u64, .little),
        .relational_fast_mode = try readBool(reader),
        .clip_min = try readF32(reader),
        .clip_max = try readF32(reader),
        .rsf_optimizer_step = try reader.readInt(u64, .little),
    };
}

test "distributed checkpoint reads Fisher blocks and legacy diagonals" {
    for ([_]bool{ false, true }) |legacy| {
        var bytes: [64]u8 = undefined;
        var stream = std.io.fixedBufferStream(&bytes);
        const writer = stream.writer();
        const values: []const f32 = if (legacy) &.{ 0.5, 0.25, 1.0, 0.75 } else &.{ 0.5, -0.125, 0.25, 1.0, 0.5, 0.75 };
        try writer.writeInt(u64, values.len, .little);
        for (values) |value| try writer.writeInt(u32, @bitCast(value), .little);
        try stream.seekTo(0);

        var restored: [6]f32 = undefined;
        try readRsFFisher(stream.reader(), 2, &restored);
        const expected: []const f32 = if (legacy) &.{ 0.5, 0.0, 0.25, 1.0, 0.0, 0.75 } else values;
        try std.testing.expectEqualSlices(f32, expected, &restored);
    }
}

test "distributed checkpoint writes contiguous little-endian arrays" {
    const allocator = std.testing.allocator;
    const values = try allocator.alloc(f32, 16_387);
    defer allocator.free(values);
    for (values, 0..) |*value, index| value.* = @floatFromInt(index);

    var bytes = std.ArrayList(u8).init(allocator);
    defer bytes.deinit();
    try writeF32Array(bytes.writer(), values, true);

    var stream = std.io.fixedBufferStream(bytes.items);
    const reader = stream.reader();
    try std.testing.expectEqual(@as(u64, values.len), try reader.readInt(u64, .little));
    for (values) |value| {
        try std.testing.expectEqual(@as(u32, @bitCast(value)), try reader.readInt(u32, .little));
    }
    try std.testing.expectEqual(bytes.items.len, stream.pos);
}
