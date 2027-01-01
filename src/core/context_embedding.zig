const std = @import("std");

pub const order = 4;
pub const Rows = [order]usize;

pub fn rows(prefix: []const u32, vocab_size: usize) Rows {
    return addresses(prefix, vocab_size, false);
}

pub fn addresses(prefix: []const u32, vocab_size: usize, legacy: bool) Rows {
    std.debug.assert(prefix.len != 0 and vocab_size != 0);
    const keys = fingerprints(prefix, legacy);
    const reserved: usize = if (legacy or vocab_size <= 4) 0 else 4;
    var result = [_]usize{prefix[prefix.len - 1]} ** order;
    for (1..order) |depth| result[depth] = reserved + @as(usize, @intCast(keys[depth] % (vocab_size - reserved)));
    return result;
}

pub fn fingerprints(prefix: []const u32, legacy: bool) [order]u64 {
    const last = prefix[prefix.len - 1];
    var result = [_]u64{last} ** order;
    var hash: u64 = last;
    for (1..order) |depth| {
        if (depth < prefix.len) {
            hash = (hash *% 0x9e3779b97f4a7c15) ^ ((@as(u64, prefix[prefix.len - 1 - depth]) + 1) *% 0xbf58476d1ce4e5b9);
            hash ^= hash >> 32;
        }
        if (!legacy and depth == order - 1) {
            var lag: usize = 4;
            while (lag < prefix.len) : (lag *= 2) {
                hash = (hash ^ (@as(u64, prefix[prefix.len - 1 - lag]) + 1)) *% 0x94d049bb133111eb;
                hash ^= hash >> 31;
                if (lag > std.math.maxInt(usize) / 2) break;
            }
        }
        result[depth] = hash;
    }
    return result;
}

pub fn gather(output: []f32, source: []const f32, prefix: []const u32) !void {
    return gatherVersion(output, source, prefix, false);
}

pub fn gatherVersion(output: []f32, source: []const f32, prefix: []const u32, legacy: bool) !void {
    if (prefix.len == 0 or output.len == 0 or output.len % order != 0 or source.len == 0 or source.len % output.len != 0)
        return error.InvalidContextDimensions;
    const vocab_size = source.len / output.len;
    for (prefix[prefix.len -| order..]) |token| if (token >= vocab_size) return error.InvalidContextToken;
    const width = output.len / order;
    for (addresses(prefix, vocab_size, legacy), 0..) |row, block| {
        const start = row * output.len + block * width;
        @memcpy(output[block * width ..][0..width], source[start..][0..width]);
    }
}
