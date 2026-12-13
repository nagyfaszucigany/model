const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_line_size: usize = 64 * 1024 * 1024;

pub const default_buffer_size: usize = 4 * 1024 * 1024;

pub const DatasetTextError = error{
    InvalidInput,
    InputTooLarge,
    InvalidPath,
};

pub fn openRead(path: []const u8) !std.fs.File {
    if (path.len == 0) return DatasetTextError.InvalidPath;
    if (std.fs.path.isAbsolute(path)) {
        return std.fs.openFileAbsolute(path, .{ .mode = .read_only });
    }
    return std.fs.cwd().openFile(path, .{ .mode = .read_only });
}

pub fn deleteFileIfPresent(path: []const u8) !void {
    std.fs.cwd().deleteFile(path) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}

pub fn ensureDistinct(output_path: []const u8, inputs: []const std.fs.File) !void {
    const output = openRead(output_path) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer output.close();
    if ((try output.stat()).kind != .file) return DatasetTextError.InvalidPath;
    for (inputs) |input| {
        if (try sameFile(input, output)) return DatasetTextError.InvalidPath;
    }
}

fn sameFile(left: std.fs.File, right: std.fs.File) !bool {
    if (@import("builtin").os.tag == .linux) {
        const left_stat = try std.posix.fstat(left.handle);
        const right_stat = try std.posix.fstat(right.handle);
        return left_stat.dev == right_stat.dev and left_stat.ino == right_stat.ino;
    }
    const left_stat = try left.stat();
    const right_stat = try right.stat();
    return left_stat.inode == right_stat.inode;
}

pub const LineReader = struct {
    file: std.fs.File,
    allocator: Allocator,
    buffer: []u8,
    start: usize,
    end: usize,
    eof: bool,

    pub fn init(allocator: Allocator, file: std.fs.File, buffer_size: usize) !LineReader {
        if (buffer_size == 0) return DatasetTextError.InvalidPath;
        return .{
            .file = file,
            .allocator = allocator,
            .buffer = try allocator.alloc(u8, buffer_size),
            .start = 0,
            .end = 0,
            .eof = false,
        };
    }

    pub fn deinit(self: *LineReader) void {
        self.allocator.free(self.buffer);
        self.* = undefined;
    }

    fn fill(self: *LineReader) !bool {
        if (self.eof) return false;
        self.start = 0;
        self.end = 0;
        self.end = try self.file.read(self.buffer);
        self.eof = self.end == 0;
        return !self.eof;
    }

    pub fn nextLine(self: *LineReader, out: *std.ArrayList(u8)) !bool {
        out.clearRetainingCapacity();

        while (true) {
            if (self.start == self.end) {
                if (!try self.fill()) {
                    return out.items.len > 0;
                }
            }

            const slice = self.buffer[self.start..self.end];
            const newline = std.mem.indexOfScalar(u8, slice, '\n');
            const segment = slice[0 .. newline orelse slice.len];
            if (segment.len > max_line_size - out.items.len) return DatasetTextError.InputTooLarge;
            try out.appendSlice(segment);
            if (newline) |offset| {
                self.start += offset + 1;
                return true;
            }
            self.start = self.end;
        }
    }
};

pub fn readNextRecord(reader: *LineReader, out: *std.ArrayList(u8)) !bool {
    while (try reader.nextLine(out)) {
        var length = out.items.len;
        while (length > 0 and (out.items[length - 1] == '\r' or out.items[length - 1] == ' ' or out.items[length - 1] == '\t')) {
            length -= 1;
        }
        var begin: usize = 0;
        while (begin < length and (out.items[begin] == ' ' or out.items[begin] == '\t')) : (begin += 1) {}

        if (begin == length) continue;

        if (begin > 0) std.mem.copyForwards(u8, out.items[0 .. length - begin], out.items[begin..length]);
        out.shrinkRetainingCapacity(length - begin);
        return true;
    }
    return false;
}

pub fn extractText(arena: Allocator, line: []const u8) ![]const u8 {
    if (line.len == 0) return DatasetTextError.InvalidInput;

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, line, .{
        .allocate = .alloc_always,
    }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return DatasetTextError.InvalidInput,
    };

    const object = switch (parsed) {
        .object => |value| value,
        else => return DatasetTextError.InvalidInput,
    };
    const text_value = object.get("text") orelse return DatasetTextError.InvalidInput;
    const text = switch (text_value) {
        .string => |value| value,
        else => return DatasetTextError.InvalidInput,
    };
    if (text.len == 0) return DatasetTextError.InvalidInput;
    return text;
}
