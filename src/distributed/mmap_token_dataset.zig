const std = @import("std");
const builtin = @import("builtin");
const partition = @import("dataset_partition.zig");

pub const magic = "JAIDETOK";
pub const version: u32 = 1;
pub const pad_token_id: u32 = 0;
pub const token_type_u32: u32 = 0;
pub const header_size: u64 = 64;

pub const Error = error{
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedTokenType,
    UnsupportedEndianness,
    InvalidHeaderSize,
    InvalidFileSize,
    InvalidTokenCount,
    InvalidVocabularySize,
    InvalidMaximumSequenceLength,
    TokenOutOfRange,
    InvalidWorldSize,
    InvalidRank,
    InvalidBatchIndex,
    InsufficientTokens,
    IntegerOverflow,
    EmptyDataset,
};

pub fn predictionLength(tokens: []const u32) Error!usize {
    const count = std.mem.indexOfScalar(u32, tokens, pad_token_id) orelse tokens.len;
    for (tokens[count..]) |id| if (id != pad_token_id) return Error.InvalidTokenCount;
    return count -| 1;
}

test "prediction length excludes padding and transitions into padding" {
    try std.testing.expectEqual(@as(usize, 2), try predictionLength(&.{ 8, 12, 31, 0, 0 }));
    try std.testing.expectEqual(@as(usize, 2), try predictionLength(&.{ 8, 12, 31 }));
    try std.testing.expectEqual(@as(usize, 0), try predictionLength(&.{ 8, 0 }));
    try std.testing.expectEqual(@as(usize, 0), try predictionLength(&.{ 0, 0 }));
    try std.testing.expectError(Error.InvalidTokenCount, predictionLength(&.{ 8, 0, 31 }));
}

pub const Header = struct {
    format_version: u32,
    token_type: u32,
    header_size: u64,
    total_token_count: u64,
    vocabulary_size: u64,
    maximum_sequence_length: u64,

    pub fn write(writer: anytype, value: Header) !void {
        try writer.writeAll(magic);
        try writer.writeInt(u32, value.format_version, .little);
        try writer.writeInt(u32, value.token_type, .little);
        try writer.writeInt(u64, value.header_size, .little);
        try writer.writeInt(u64, value.total_token_count, .little);
        try writer.writeInt(u64, value.vocabulary_size, .little);
        try writer.writeInt(u64, value.maximum_sequence_length, .little);
        try writer.writeInt(u64, 0, .little);
        try writer.writeInt(u64, 0, .little);
    }

    pub fn read(bytes: []const u8) Error!Header {
        if (bytes.len < header_size) return Error.InvalidHeaderSize;
        if (!std.mem.eql(u8, bytes[0..8], magic)) return Error.InvalidMagic;
        const result = Header{
            .format_version = std.mem.readInt(u32, bytes[8..12], .little),
            .token_type = std.mem.readInt(u32, bytes[12..16], .little),
            .header_size = std.mem.readInt(u64, bytes[16..24], .little),
            .total_token_count = std.mem.readInt(u64, bytes[24..32], .little),
            .vocabulary_size = std.mem.readInt(u64, bytes[32..40], .little),
            .maximum_sequence_length = std.mem.readInt(u64, bytes[40..48], .little),
        };
        if (result.format_version != version) return Error.UnsupportedVersion;
        if (result.token_type != token_type_u32) return Error.UnsupportedTokenType;
        if (result.header_size < header_size or result.header_size % 64 != 0) return Error.InvalidHeaderSize;
        if (result.vocabulary_size == 0 or result.vocabulary_size > @as(u64, std.math.maxInt(u32)) + 1) return Error.InvalidVocabularySize;
        if (result.maximum_sequence_length == 0 or result.maximum_sequence_length == std.math.maxInt(u64)) return Error.InvalidMaximumSequenceLength;
        if (result.total_token_count == 0 or result.total_token_count % (result.maximum_sequence_length + 1) != 0) return Error.InvalidTokenCount;
        return result;
    }
};

pub const Window = struct {
    tokens: []const u32,
    global_start: u64,
};

pub const MmapTokenDataset = struct {
    file: std.fs.File,
    mapping: []align(std.heap.page_size_min) u8,
    payload: []const u32,
    header: Header,
    digest: [32]u8,

    pub fn open(path: []const u8, expected_vocabulary_size: ?u64) !MmapTokenDataset {
        if (comptime builtin.cpu.arch.endian() != .little) return Error.UnsupportedEndianness;
        const file = if (std.fs.path.isAbsolute(path))
            try std.fs.openFileAbsolute(path, .{ .mode = .read_only })
        else
            try std.fs.cwd().openFile(path, .{ .mode = .read_only });
        errdefer file.close();
        const file_size = try file.getEndPos();
        const size = std.math.cast(usize, file_size) orelse return Error.InvalidFileSize;
        if (size < header_size) return Error.InvalidFileSize;
        const mapped = try std.posix.mmap(null, size, std.posix.PROT.READ, .{ .TYPE = .PRIVATE }, file.handle, 0);
        errdefer std.posix.munmap(mapped);
        const parsed = try Header.read(mapped);
        if (parsed.header_size > file_size) return Error.InvalidFileSize;
        const payload_bytes = std.math.mul(u64, parsed.total_token_count, @sizeOf(u32)) catch return Error.IntegerOverflow;
        const expected_size = std.math.add(u64, parsed.header_size, payload_bytes) catch return Error.IntegerOverflow;
        if (expected_size != file_size) return Error.InvalidFileSize;
        if (expected_vocabulary_size) |vocab| {
            if (parsed.vocabulary_size != vocab) return Error.InvalidVocabularySize;
        }
        const payload_offset = std.math.cast(usize, parsed.header_size) orelse return Error.InvalidFileSize;
        const token_count = std.math.cast(usize, parsed.total_token_count) orelse return Error.InvalidTokenCount;
        const payload_bytes_usize = std.math.mul(usize, token_count, @sizeOf(u32)) catch return Error.IntegerOverflow;
        const raw = mapped[payload_offset .. payload_offset + payload_bytes_usize];
        const mapped_tokens = @as([*]const u32, @ptrCast(@alignCast(raw.ptr)))[0..token_count];
        var digest: [32]u8 = undefined;
        std.crypto.hash.Blake3.hash(mapped, &digest, .{});
        return .{ .file = file, .mapping = mapped, .payload = mapped_tokens, .header = parsed, .digest = digest };
    }

    pub fn close(self: *MmapTokenDataset) void {
        std.posix.munmap(self.mapping);
        self.file.close();
        self.* = undefined;
    }

    pub fn tokens(self: *const MmapTokenDataset) []const u32 {
        return self.payload;
    }

    pub fn rankSlice(self: *const MmapTokenDataset, rank: usize, world_size: usize) ![]const u32 {
        const shard = partition.bounds(self.payload.len, world_size, rank) catch |err| return switch (err) {
            error.EmptyDataset => Error.EmptyDataset,
            error.InvalidWorldSize => Error.InvalidWorldSize,
            error.InvalidRank => Error.InvalidRank,
        };
        return self.payload[shard.start .. shard.start + shard.count];
    }

    pub fn window(self: *const MmapTokenDataset, start: usize, length: usize) ![]const u32 {
        const end = std.math.add(usize, start, length) catch return Error.IntegerOverflow;
        if (end > self.payload.len) return Error.InsufficientTokens;
        return self.payload[start..end];
    }

    pub fn batchWindow(self: *const MmapTokenDataset, epoch: u64, batch_index: u64, batch_size: usize, sequence_length: usize, rank: usize, world_size: usize) !Window {
        if (batch_size == 0) return Error.InvalidBatchIndex;
        if (sequence_length != self.header.maximum_sequence_length) return Error.InvalidMaximumSequenceLength;
        const sample_width = std.math.add(usize, sequence_length, 1) catch return Error.IntegerOverflow;
        const total_samples = self.payload.len / sample_width;
        const shard = partition.bounds(total_samples, world_size, rank) catch |err| return switch (err) {
            error.EmptyDataset => Error.EmptyDataset,
            error.InvalidWorldSize => Error.InvalidWorldSize,
            error.InvalidRank => Error.InvalidRank,
        };
        if (shard.count == 0) return Error.InsufficientTokens;
        const batch_count = 1 + (shard.count - 1) / batch_size;
        if (batch_index >= batch_count) return Error.InvalidBatchIndex;
        const epoch_offset = epoch % batch_count;
        const rotated_index = (@as(u128, batch_index) + epoch_offset) % batch_count;
        const sample_offset = @as(usize, @intCast(rotated_index)) * batch_size;
        const samples = @min(batch_size, shard.count - sample_offset);
        const start = (shard.start + sample_offset) * sample_width;
        const tokens_in_window = self.payload[start .. start + samples * sample_width];
        for (tokens_in_window) |token| {
            if (token >= self.header.vocabulary_size) return Error.TokenOutOfRange;
        }
        return .{ .tokens = tokens_in_window, .global_start = @intCast(start) };
    }
};

test "mapped batches preserve sample boundaries and disjoint rank ownership" {
    var temporary = std.testing.tmpDir(.{});
    defer temporary.cleanup();

    const header = Header{
        .format_version = version,
        .token_type = token_type_u32,
        .header_size = header_size,
        .total_token_count = 15,
        .vocabulary_size = 32,
        .maximum_sequence_length = 2,
    };
    {
        const file = try temporary.dir.createFile("tokens.bin", .{});
        defer file.close();
        try Header.write(file.writer(), header);
        for (0..15) |token| try file.writer().writeInt(u32, @intCast(token), .little);
    }
    const path = try temporary.dir.realpathAlloc(std.testing.allocator, "tokens.bin");
    defer std.testing.allocator.free(path);
    var dataset = try MmapTokenDataset.open(path, 32);
    defer dataset.close();

    const first = try dataset.batchWindow(0, 0, 2, 2, 0, 2);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5 }, first.tokens);
    const tail = try dataset.batchWindow(1, 0, 2, 2, 0, 2);
    try std.testing.expectEqual(@as(u64, 6), tail.global_start);
    try std.testing.expectEqualSlices(u32, &.{ 6, 7, 8 }, tail.tokens);
    const second_rank = try dataset.batchWindow(0, 0, 2, 2, 1, 2);
    try std.testing.expectEqualSlices(u32, &.{ 9, 10, 11, 12, 13, 14 }, second_rank.tokens);
    try std.testing.expectError(Error.InvalidBatchIndex, dataset.batchWindow(0, 1, 2, 2, 1, 2));
    try std.testing.expectError(Error.InvalidMaximumSequenceLength, dataset.batchWindow(0, 0, 2, 1, 0, 2));
    try std.testing.expectError(Error.InvalidRank, dataset.batchWindow(0, 0, 2, 2, 2, 2));
}

test "token dataset headers reject empty and incomplete samples" {
    var storage: [header_size]u8 = undefined;
    var stream = std.io.fixedBufferStream(&storage);
    var header = Header{
        .format_version = version,
        .token_type = token_type_u32,
        .header_size = header_size,
        .total_token_count = 0,
        .vocabulary_size = 32,
        .maximum_sequence_length = 2,
    };
    try Header.write(stream.writer(), header);
    try std.testing.expectError(Error.InvalidTokenCount, Header.read(&storage));
    stream.reset();
    header.total_token_count = 4;
    try Header.write(stream.writer(), header);
    try std.testing.expectError(Error.InvalidTokenCount, Header.read(&storage));
}
