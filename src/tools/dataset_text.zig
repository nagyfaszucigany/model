const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const ByteList = std.ArrayList(u8);
const posix = if (@hasDecl(std, "posix")) std.posix else std.os;

pub const max_line_size: usize = 64 * 1024 * 1024;
pub const default_buffer_size: usize = 4 * 1024 * 1024;

pub const DatasetTextError = error{
    InvalidInput,
    InputTooLarge,
    InvalidPath,
};

fn validPath(path: []const u8) bool {
    return path.len != 0 and std.mem.indexOfScalar(u8, path, 0) == null;
}

pub fn openRead(path: []const u8) !std.fs.File {
    if (!validPath(path)) return DatasetTextError.InvalidPath;
    if (std.fs.path.isAbsolute(path)) {
        return std.fs.openFileAbsolute(path, .{ .mode = .read_only });
    }
    return std.fs.cwd().openFile(path, .{ .mode = .read_only });
}

pub fn openWrite(path: []const u8) !std.fs.File {
    if (!validPath(path)) return DatasetTextError.InvalidPath;
    const flags: std.fs.File.CreateFlags = .{ .truncate = true, .read = true };
    if (std.fs.path.isAbsolute(path)) {
        return std.fs.createFileAbsolute(path, flags);
    }
    return std.fs.cwd().createFile(path, flags);
}

pub fn deleteFile(path: []const u8) void {
    if (!validPath(path)) return;
    if (std.fs.path.isAbsolute(path)) {
        std.fs.deleteFileAbsolute(path) catch {};
    } else {
        std.fs.cwd().deleteFile(path) catch {};
    }
}

pub fn renameFile(old_path: []const u8, new_path: []const u8) !void {
    if (!validPath(old_path) or !validPath(new_path)) return DatasetTextError.InvalidPath;
    const absolute = std.fs.path.isAbsolute(old_path);
    if (absolute != std.fs.path.isAbsolute(new_path)) return DatasetTextError.InvalidPath;
    if (absolute) return std.fs.renameAbsolute(old_path, new_path);
    return std.fs.cwd().rename(old_path, new_path);
}

const WindowsFileId = extern struct {
    volume_serial: u64,
    file_id: [16]u8,

    const windows = std.os.windows;
    const file_id_info_class: c_int = 18;
    const calling_convention: std.builtin.CallingConvention = if (@hasDecl(std.builtin.CallingConvention, "winapi"))
        .winapi
    else
        windows.WINAPI;

    extern "kernel32" fn GetFileInformationByHandleEx(
        handle: windows.HANDLE,
        info_class: c_int,
        info: *anyopaque,
        size: u32,
    ) callconv(calling_convention) windows.BOOL;

    fn query(handle: windows.HANDLE) !WindowsFileId {
        var info: WindowsFileId = undefined;
        if (GetFileInformationByHandleEx(handle, file_id_info_class, &info, @sizeOf(WindowsFileId)) == 0) {
            return error.FileIdentityUnavailable;
        }
        return info;
    }
};

pub fn sameFile(left: *const std.fs.File, right: *const std.fs.File) !bool {
    if (builtin.os.tag == .windows) {
        const left_id = try WindowsFileId.query(left.handle);
        const right_id = try WindowsFileId.query(right.handle);
        return left_id.volume_serial == right_id.volume_serial and
            std.mem.eql(u8, &left_id.file_id, &right_id.file_id);
    }

    if (builtin.os.tag == .wasi and !builtin.link_libc) {
        const wasi = std.os.wasi;
        var left_info: wasi.filestat_t = undefined;
        var right_info: wasi.filestat_t = undefined;
        if (wasi.fd_filestat_get(left.handle, &left_info) != .SUCCESS or
            wasi.fd_filestat_get(right.handle, &right_info) != .SUCCESS)
        {
            return error.FileIdentityUnavailable;
        }
        return left_info.dev == right_info.dev and left_info.ino == right_info.ino;
    }

    const left_stat = try posix.fstat(left.handle);
    const right_stat = try posix.fstat(right.handle);
    return left_stat.dev == right_stat.dev and left_stat.ino == right_stat.ino;
}

pub const LineReader = struct {
    file: std.fs.File,
    allocator: Allocator,
    buffer: []u8,
    start: usize = 0,
    end: usize = 0,
    eof: bool = false,
    discarding: bool = false,

    pub fn init(allocator: Allocator, file: std.fs.File, buffer_size: usize) !LineReader {
        if (buffer_size == 0) return DatasetTextError.InvalidInput;
        return .{
            .file = file,
            .allocator = allocator,
            .buffer = try allocator.alloc(u8, buffer_size),
        };
    }

    pub fn deinit(self: *LineReader) void {
        self.allocator.free(self.buffer);
        self.* = undefined;
    }

    fn fill(self: *LineReader) !bool {
        if (self.eof) return false;
        const count = try self.file.read(self.buffer);
        self.start = 0;
        self.end = count;
        self.eof = count == 0;
        return !self.eof;
    }

    fn appendFragment(self: *const LineReader, out: *ByteList, fragment: []const u8) !void {
        if (fragment.len > max_line_size - out.items.len) return DatasetTextError.InputTooLarge;
        if (comptime @hasField(ByteList, "allocator")) {
            return out.appendSlice(fragment);
        } else {
            return out.appendSlice(self.allocator, fragment);
        }
    }

    pub fn nextLine(self: *LineReader, out: *ByteList) !bool {
        out.clearRetainingCapacity();
        errdefer out.clearRetainingCapacity();

        while (true) {
            if (self.start == self.end) {
                const available = self.fill() catch |err| {
                    if (out.items.len != 0) self.discarding = true;
                    return err;
                };
                if (!available) {
                    self.discarding = false;
                    return out.items.len != 0;
                }
            }

            const bytes = self.buffer[self.start..self.end];
            const newline = std.mem.indexOfScalar(u8, bytes, '\n');
            const length = newline orelse bytes.len;
            self.start += length;
            if (newline != null) self.start += 1;

            if (self.discarding) {
                if (newline != null) self.discarding = false;
                continue;
            }

            self.appendFragment(out, bytes[0..length]) catch |err| {
                self.discarding = newline == null;
                return err;
            };
            if (newline != null) return true;
        }
    }
};

pub fn readNextRecord(reader: *LineReader, out: *ByteList) !bool {
    while (try reader.nextLine(out)) {
        const record = std.mem.trim(u8, out.items, " \t\r");
        if (record.len == 0) continue;
        if (record.ptr != out.items.ptr) {
            std.mem.copyForwards(u8, out.items[0..record.len], record);
        }
        out.shrinkRetainingCapacity(record.len);
        return true;
    }
    return false;
}

pub fn extractText(arena: Allocator, line: []const u8) ![]const u8 {
    if (line.len == 0) return DatasetTextError.InvalidInput;
    if (line.len > max_line_size) return DatasetTextError.InputTooLarge;

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, line, .{
        .allocate = .alloc_always,
        .max_value_len = max_line_size,
    }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return DatasetTextError.InvalidInput,
    };

    const text_value = switch (parsed) {
        .object => |object| object.get("text") orelse return DatasetTextError.InvalidInput,
        else => return DatasetTextError.InvalidInput,
    };
    const text = switch (text_value) {
        .string => |value| value,
        else => return DatasetTextError.InvalidInput,
    };
    if (text.len == 0) return DatasetTextError.InvalidInput;
    return text;
}
