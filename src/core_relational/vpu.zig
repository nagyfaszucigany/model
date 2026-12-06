const std = @import("std");
const nsir_core = @import("nsir_core.zig");
const rsf_mod = @import("../processor/rsf.zig");
const ArrayList = std.ArrayList;
const Allocator = std.mem.Allocator;
const Complex = std.math.Complex;
const core_tensor = @import("../core/tensor.zig");
const core_types = @import("../core/types.zig");
const builtin = @import("builtin");

pub const SelfSimilarRelationalGraph = nsir_core.SelfSimilarRelationalGraph;
pub const Node = nsir_core.Node;
pub const Edge = nsir_core.Edge;
pub const EdgeQuality = nsir_core.EdgeQuality;

/// The RSF substrate the VPU executes. Re-exported so the VPU is constructed
/// and driven natively through RSF handles only: every coupling entry point in
/// this file takes an `*const RSF` / `*RSF` or a tensor bound to one.
pub const RSF = rsf_mod.RSF;
pub const RSFLatentState = rsf_mod.RSFLatentState;
pub const RSFBranch = rsf_mod.RSFBranch;

pub const tma_buffer_alignment: usize = 128;
pub const bitmask_row_alignment_words: usize = tma_buffer_alignment / @sizeOf(u64);

pub const U64x2 = @Vector(2, u64);

pub const BitmaskMatrixError = error{
    ZeroDimension,
    DimensionMismatch,
    StateShapeMismatch,
};

pub const BitmaskMatrix = struct {
    rows: usize,
    cols: usize,
    words_per_row: usize,
    transposed_words_per_row: usize,
    words: []align(tma_buffer_alignment) u64,
    words_transposed: []align(tma_buffer_alignment) u64,
    total_bits_set: usize,
    allocator: Allocator,

    const Self = @This();

    pub fn init(allocator: Allocator, rows: usize, cols: usize) !BitmaskMatrix {
        if (rows == 0 or cols == 0) return BitmaskMatrixError.ZeroDimension;
        const raw_words = (cols + 63) / 64;
        const padded_words = std.mem.alignForward(usize, raw_words, bitmask_row_alignment_words);
        const transposed_raw_words = (rows + 63) / 64;
        const transposed_padded_words = std.mem.alignForward(usize, transposed_raw_words, bitmask_row_alignment_words);
        const total = try std.math.mul(usize, rows, padded_words);
        const transposed_total = try std.math.mul(usize, cols, transposed_padded_words);
        const words = try allocator.alignedAlloc(u64, tma_buffer_alignment, total);
        errdefer allocator.free(words);
        const words_transposed = try allocator.alignedAlloc(u64, tma_buffer_alignment, transposed_total);
        @memset(words, 0);
        @memset(words_transposed, 0);
        return BitmaskMatrix{
            .rows = rows,
            .cols = cols,
            .words_per_row = padded_words,
            .transposed_words_per_row = transposed_padded_words,
            .words = words,
            .words_transposed = words_transposed,
            .total_bits_set = 0,
            .allocator = allocator,
        };
    }

    pub fn initFromGraph(allocator: Allocator, graph: *SelfSimilarRelationalGraph, node_ids: []const []const u8) !BitmaskMatrix {
        if (node_ids.len == 0) return BitmaskMatrixError.ZeroDimension;
        var matrix = try BitmaskMatrix.init(allocator, node_ids.len, node_ids.len);
        errdefer matrix.deinit();
        var index_of = std.StringHashMap(usize).init(allocator);
        defer index_of.deinit();
        for (node_ids, 0..) |node_id, idx| {
            try index_of.put(node_id, idx);
            if (graph.nodes.getPtr(node_ids[idx]) == null) return error.UnknownNodeId;
        }
        var edge_iter = graph.edges.iterator();
        while (edge_iter.next()) |entry| {
            const key = entry.key_ptr.*;
            const src_idx = index_of.get(key.source) orelse continue;
            const dst_idx = index_of.get(key.target) orelse continue;
            if (entry.value_ptr.items.len == 0) continue;
            matrix.set(src_idx, dst_idx);
        }
        return matrix;
    }

    pub fn deinit(self: *BitmaskMatrix) void {
        self.allocator.free(self.words);
        self.allocator.free(self.words_transposed);
        self.rows = 0;
        self.cols = 0;
        self.words_per_row = 0;
        self.transposed_words_per_row = 0;
        self.total_bits_set = 0;
    }

    pub fn set(self: *BitmaskMatrix, row: usize, col: usize) void {
        if (row >= self.rows or col >= self.cols) return;
        const word_idx = row * self.words_per_row + (col >> 6);
        const bit: u6 = @intCast(col & 63);
        const mask = @as(u64, 1) << bit;
        if ((self.words[word_idx] & mask) == 0) {
            self.words[word_idx] |= mask;
            self.words_transposed[col * self.transposed_words_per_row + (row >> 6)] |= @as(u64, 1) << @as(u6, @intCast(row & 63));
            self.total_bits_set += 1;
        }
    }

    pub fn get(self: *const BitmaskMatrix, row: usize, col: usize) bool {
        if (row >= self.rows or col >= self.cols) return false;
        const word_idx = row * self.words_per_row + (col >> 6);
        const bit: u6 = @intCast(col & 63);
        return (self.words[word_idx] & (@as(u64, 1) << bit)) != 0;
    }

    pub fn clearBit(self: *BitmaskMatrix, row: usize, col: usize) void {
        if (row >= self.rows or col >= self.cols) return;
        const word_idx = row * self.words_per_row + (col >> 6);
        const bit: u6 = @intCast(col & 63);
        const mask = @as(u64, 1) << bit;
        if ((self.words[word_idx] & mask) != 0) {
            self.words[word_idx] &= ~mask;
            self.words_transposed[col * self.transposed_words_per_row + (row >> 6)] &= ~(@as(u64, 1) << @as(u6, @intCast(row & 63)));
            self.total_bits_set -|= 1;
        }
    }

    pub fn clear(self: *BitmaskMatrix) void {
        @memset(self.words, 0);
        @memset(self.words_transposed, 0);
        self.total_bits_set = 0;
    }

    pub fn rowWords(self: *const BitmaskMatrix, row: usize) []const u64 {
        if (row >= self.rows) return &.{};
        return self.words[row * self.words_per_row ..][0..self.words_per_row];
    }

    pub fn transposedRowWords(self: *const BitmaskMatrix, col: usize) []const u64 {
        if (col >= self.cols) return &.{};
        return self.words_transposed[col * self.transposed_words_per_row ..][0..self.transposed_words_per_row];
    }

    pub fn stateWordCount(self: *const BitmaskMatrix) usize {
        return self.words_per_row;
    }

    pub fn totalBytes(self: *const BitmaskMatrix) usize {
        return (self.words.len + self.words_transposed.len) * @sizeOf(u64);
    }

    pub fn density(self: *const BitmaskMatrix) f32 {
        const denom = @as(f64, @floatFromInt(self.rows)) * @as(f64, @floatFromInt(self.cols));
        if (denom == 0.0) return 0.0;
        return @floatCast(@as(f64, @floatFromInt(self.total_bits_set)) / denom);
    }

    pub fn andPopCountRow(self: *const BitmaskMatrix, row: usize, state: []const u64) u32 {
        const row_words = self.rowWords(row);
        if (row_words.len == 0) return 0;
        const n = @min(row_words.len, state.len);
        var acc: u64 = 0;
        var w: usize = 0;
        while (w + 2 <= n) : (w += 2) {
            const a: U64x2 = row_words[w..][0..2].*;
            const b: U64x2 = state[w..][0..2].*;
            const both = a & b;
            acc += @popCount(both[0]);
            acc += @popCount(both[1]);
        }
        if (w < n) {
            acc += @popCount(row_words[w] & state[w]);
        }
        return @intCast(acc);
    }

    pub fn andPopCountTransposedRow(self: *const BitmaskMatrix, col: usize, state: []const u64) u32 {
        const row_words = self.transposedRowWords(col);
        if (row_words.len == 0) return 0;
        const n = @min(row_words.len, state.len);
        var acc: u64 = 0;
        var w: usize = 0;
        while (w + 2 <= n) : (w += 2) {
            const a: U64x2 = row_words[w..][0..2].*;
            const b: U64x2 = state[w..][0..2].*;
            const both = a & b;
            acc += @popCount(both[0]);
            acc += @popCount(both[1]);
        }
        if (w < n) {
            acc += @popCount(row_words[w] & state[w]);
        }
        return @intCast(acc);
    }

    pub fn predecessorPopCounts(self: *const BitmaskMatrix, state: []const u64, counts: []u32) BitmaskMatrixError!void {
        if (counts.len < self.cols) return BitmaskMatrixError.StateShapeMismatch;
        if (state.len < self.transposed_words_per_row) return BitmaskMatrixError.StateShapeMismatch;
        var col: usize = 0;
        while (col < self.cols) : (col += 1) {
            counts[col] = self.andPopCountTransposedRow(col, state);
        }
    }

    pub fn booleanPropagate(self: *const BitmaskMatrix, state: []const u64, out_state: []u64) BitmaskMatrixError!void {
        if (state.len < self.words_per_row or out_state.len < self.words_per_row) {
            return BitmaskMatrixError.StateShapeMismatch;
        }
        @memset(out_state[0..self.words_per_row], 0);
        var col: usize = 0;
        while (col < self.cols) : (col += 1) {
            const hits = self.andPopCountTransposedRow(col, state);
            if (hits > 0) {
                out_state[col >> 6] |= @as(u64, 1) << @as(u6, @intCast(col & 63));
            }
        }
    }

    pub fn signalPropagate(self: *const BitmaskMatrix, signal: []const f32, decay: f32, out: []f32) BitmaskMatrixError!void {
        const required = @max(self.rows, self.cols);
        if (signal.len < required or out.len < self.rows) return BitmaskMatrixError.StateShapeMismatch;
        if (self.words.len < self.rows * self.words_per_row) return BitmaskMatrixError.StateShapeMismatch;
        nsir_core.bitmaskSignalPropagateExactStrided(self.words, self.words_per_row, self.rows, self.cols, signal, decay, out);
    }

    pub fn signalPropagateBitPlane(self: *const BitmaskMatrix, signal: []const f32, decay: f32, out: []f32) BitmaskMatrixError!void {
        const required = @max(self.rows, self.cols);
        if (signal.len < required or out.len < self.rows) return BitmaskMatrixError.StateShapeMismatch;
        if (self.words.len < self.rows * self.words_per_row) return BitmaskMatrixError.StateShapeMismatch;
        nsir_core.bitmaskSignalPropagateBitPlaneStrided(self.allocator, self.words, self.words_per_row, self.rows, self.cols, signal, decay, out) catch {
            nsir_core.bitmaskSignalPropagateExactStrided(self.words, self.words_per_row, self.rows, self.cols, signal, decay, out);
        };
    }

    pub fn signalPropagateBound(self: *const BitmaskMatrix, signal: []const f32, decay: f32) f32 {
        var max_abs: f32 = 0.0;
        for (signal[0..@min(signal.len, self.cols)]) |v| max_abs = @max(max_abs, @abs(v));
        var worst: usize = 0;
        var src: usize = 0;
        while (src < self.rows) : (src += 1) {
            const count = nsir_core.bitmaskRowNeighborCount(self.words[src * self.words_per_row ..][0..self.words_per_row], self.cols, nsir_core.bitmaskWordCount(self.cols));
            worst = @max(worst, count);
        }
        return nsir_core.bitmaskSignalPropagateBound(decay, max_abs, worst);
    }

    pub fn accumulateWeightedCounts(self: *const BitmaskMatrix, state: []const u64, weights: []const f32, out: []f32) BitmaskMatrixError!void {
        if (state.len < self.words_per_row) return BitmaskMatrixError.StateShapeMismatch;
        if (weights.len < self.cols or out.len < self.cols) return BitmaskMatrixError.StateShapeMismatch;
        var col: usize = 0;
        while (col < self.cols) : (col += 1) {
            const row_words = self.transposedRowWords(col);
            var acc: f32 = 0.0;
            var w: usize = 0;
            while (w < self.words_per_row) : (w += 1) {
                var bits = row_words[w] & state[w];
                while (bits != 0) {
                    const bit: u6 = @intCast(@ctz(bits));
                    const src = w * 64 + @as(usize, bit);
                    if (src < self.rows) acc += weights[src];
                    bits &= bits -% 1;
                }
            }
            out[col] = acc;
        }
    }
};

pub const BitmaskStateView = struct {
    words: []u64,
    node_count: usize,

    pub fn init(buffer: []u64, node_count: usize) BitmaskStateView {
        return BitmaskStateView{ .words = buffer, .node_count = node_count };
    }

    pub fn activate(self: *BitmaskStateView, node: usize) void {
        if (node >= self.node_count) return;
        self.words[node >> 6] |= @as(u64, 1) << @as(u6, @intCast(node & 63));
    }

    pub fn clear(self: *BitmaskStateView) void {
        @memset(self.words, 0);
    }

    pub fn popCountActive(self: *const BitmaskStateView) usize {
        var total: usize = 0;
        const full_words = self.node_count / 64;
        var w: usize = 0;
        while (w + 4 <= full_words) : (w += 4) {
            const a: @Vector(4, u64) = .{ self.words[w], self.words[w + 1], self.words[w + 2], self.words[w + 3] };
            total += @popCount(a[0]) + @popCount(a[1]) + @popCount(a[2]) + @popCount(a[3]);
        }
        while (w < full_words) : (w += 1) {
            total += @popCount(self.words[w]);
        }
        const tail_bits = self.node_count % 64;
        if (tail_bits != 0 and full_words < self.words.len) {
            const tail_mask = (@as(u64, 1) << @as(u6, @intCast(tail_bits))) - 1;
            total += @popCount(self.words[full_words] & tail_mask);
        }
        return total;
    }
};

pub const VectorType = enum(u8) {
    f32x4 = 0,
    f32x8 = 1,
    f64x2 = 2,
    f64x4 = 3,
    i32x4 = 4,
    i32x8 = 5,

    pub fn toString(self: VectorType) []const u8 {
        return switch (self) {
            .f32x4 => "f32x4",
            .f32x8 => "f32x8",
            .f64x2 => "f64x2",
            .f64x4 => "f64x4",
            .i32x4 => "i32x4",
            .i32x8 => "i32x8",
        };
    }

    pub fn fromString(s: []const u8) ?VectorType {
        const normalized = blk: {
            var buf: [16]u8 = undefined;
            var i: usize = 0;
            for (s) |c| {
                if (i >= buf.len) break;
                buf[i] = std.ascii.toLower(c);
                i += 1;
            }
            break :blk buf[0..i];
        };
        if (std.mem.eql(u8, normalized, "f32x4")) return .f32x4;
        if (std.mem.eql(u8, normalized, "f32x8")) return .f32x8;
        if (std.mem.eql(u8, normalized, "f64x2")) return .f64x2;
        if (std.mem.eql(u8, normalized, "f64x4")) return .f64x4;
        if (std.mem.eql(u8, normalized, "i32x4")) return .i32x4;
        if (std.mem.eql(u8, normalized, "i32x8")) return .i32x8;
        return null;
    }

    pub fn lanes(self: VectorType) usize {
        return switch (self) {
            .f32x4 => 4,
            .f32x8 => 8,
            .f64x2 => 2,
            .f64x4 => 4,
            .i32x4 => 4,
            .i32x8 => 8,
        };
    }

    pub fn elementSize(self: VectorType) usize {
        return switch (self) {
            .f32x4, .f32x8, .i32x4, .i32x8 => 4,
            .f64x2, .f64x4 => 8,
        };
    }

    pub fn totalSize(self: VectorType) usize {
        return self.lanes() * self.elementSize();
    }

    pub fn alignment(self: VectorType) usize {
        return switch (self) {
            .f32x4, .i32x4 => 16,
            .f32x8, .i32x8 => 32,
            .f64x2 => 16,
            .f64x4 => 32,
        };
    }
};

pub const VectorError = error{
    InvalidOperation,
    TypeMismatch,
    OutOfBounds,
    DivisionByZero,
    InvalidLength,
    AllocationFailed,
};

pub fn SimdVector(comptime T: type, comptime N: usize) type {
    comptime {
        const valid_float = T == f32 or T == f64;
        const valid_int = T == i32 or T == i64 or T == u32 or T == u64;
        if (!valid_float and !valid_int) {
            @compileError("SimdVector requires numeric type: f32, f64, i32, i64, u32, or u64");
        }
    }

    return struct {
        data: @Vector(N, T),

        const Self = @This();
        const VecType = @Vector(N, T);
        const is_float = T == f32 or T == f64;
        const is_signed = T == i32 or T == i64 or T == f32 or T == f64;

        pub fn init(value: T) Self {
            return Self{ .data = @splat(value) };
        }

        pub fn initFromArray(arr: [N]T) Self {
            return Self{ .data = @as(VecType, arr) };
        }

        pub fn initFromSliceChecked(slice: []const T) VectorError!Self {
            if (slice.len < N) {
                return VectorError.InvalidLength;
            }
            var arr: [N]T = undefined;
            var i: usize = 0; while (i < N) : (i += 1) {
                arr[i] = slice[i];
            }
            return Self{ .data = @as(VecType, arr) };
        }

        pub fn initFromSlice(slice: []const T) Self {
            var arr: [N]T = undefined;
            var i: usize = 0; while (i < N) : (i += 1) {
                if (i < slice.len) {
                    arr[i] = slice[i];
                } else {
                    arr[i] = if (T == f32 or T == f64) @as(T, 0.0) else @as(T, 0);
                }
            }
            return Self{ .data = @as(VecType, arr) };
        }

        pub fn toArray(self: Self) [N]T {
            return @as([N]T, self.data);
        }

        pub fn add(self: Self, other: Self) Self {
            return Self{ .data = self.data + other.data };
        }

        pub fn sub(self: Self, other: Self) Self {
            return Self{ .data = self.data - other.data };
        }

        pub fn mul(self: Self, other: Self) Self {
            return Self{ .data = self.data * other.data };
        }

        pub fn divChecked(self: Self, other: Self) VectorError!Self {
            const other_arr = other.toArray();
            for (other_arr) |v| {
                if (is_float) {
                    const epsilon: T = if (T == f32) 1e-7 else 1e-15;
                    if (@abs(v) < epsilon) return VectorError.DivisionByZero;
                } else {
                    if (v == 0) return VectorError.DivisionByZero;
                }
            }
            return Self{ .data = self.data / other.data };
        }

        pub fn div(self: Self, other: Self) Self {
            return Self{ .data = self.data / other.data };
        }

        pub fn scale(self: Self, scalar: T) Self {
            const scalar_vec: VecType = @splat(scalar);
            return Self{ .data = self.data * scalar_vec };
        }

        pub fn dot(self: Self, other: Self) T {
            const product = self.data * other.data;
            return @reduce(.Add, product);
        }

        pub fn magnitude(self: Self) T {
            if (!is_float) {
                @compileError("magnitude requires floating-point type");
            }
            const squared = self.data * self.data;
            const sum = @reduce(.Add, squared);
            return @sqrt(sum);
        }

        pub fn normalize(self: Self) Self {
            if (!is_float) {
                @compileError("normalize requires floating-point type");
            }
            const mag = self.magnitude();
            const epsilon: T = if (T == f32) 1e-7 else 1e-15;
            if (@abs(mag) < epsilon) {
                return Self.init(0);
            }
            const mag_vec: VecType = @splat(mag);
            return Self{ .data = self.data / mag_vec };
        }

        pub fn fma(self: Self, mul_vec: Self, add_vec: Self) Self {
            if (!is_float) {
                @compileError("fma requires floating-point type");
            }
            return Self{ .data = @mulAdd(VecType, self.data, mul_vec.data, add_vec.data) };
        }

        pub fn sqrt(self: Self) Self {
            if (!is_float) {
                @compileError("sqrt requires floating-point type");
            }
            return Self{ .data = @sqrt(self.data) };
        }

        pub fn min(self: Self, other: Self) Self {
            return Self{ .data = @min(self.data, other.data) };
        }

        pub fn max(self: Self, other: Self) Self {
            return Self{ .data = @max(self.data, other.data) };
        }

        pub fn abs(self: Self) Self {
            if (!is_signed) {
                return self;
            }
            if (is_float) {
                return Self{ .data = @abs(self.data) };
            } else {
                const zero: VecType = @splat(0);
                const neg = zero - self.data;
                const is_negative = self.data < zero;
                return Self{ .data = @select(T, is_negative, neg, self.data) };
            }
        }

        pub fn reduce_add(self: Self) T {
            return @reduce(.Add, self.data);
        }

        pub fn reduce_mul(self: Self) T {
            return @reduce(.Mul, self.data);
        }

        pub fn reduce_min(self: Self) T {
            return @reduce(.Min, self.data);
        }

        pub fn reduce_max(self: Self) T {
            return @reduce(.Max, self.data);
        }

        pub fn getChecked(self: Self, index: usize) VectorError!T {
            if (index >= N) {
                return VectorError.OutOfBounds;
            }
            return self.data[index];
        }

        pub fn get(self: Self, index: usize) T {
            if (index >= N) {
                return if (T == f32 or T == f64) @as(T, 0.0) else @as(T, 0);
            }
            return self.data[index];
        }

        pub fn setChecked(self: *Self, index: usize, value: T) VectorError!void {
            if (index >= N) {
                return VectorError.OutOfBounds;
            }
            var arr = self.toArray();
            arr[index] = value;
            self.data = @as(VecType, arr);
        }

        pub fn set(self: *Self, index: usize, value: T) void {
            if (index >= N) {
                return;
            }
            var arr = self.toArray();
            arr[index] = value;
            self.data = @as(VecType, arr);
        }

        pub fn blend(self: Self, other: Self, mask: @Vector(N, bool)) Self {
            return Self{ .data = @select(T, mask, other.data, self.data) };
        }

        pub fn shuffle(self: Self, comptime indices: [N]i32) Self {
            const zero_vec: VecType = @splat(if (T == f32 or T == f64) @as(T, 0.0) else @as(T, 0));
            return Self{ .data = @shuffle(T, self.data, zero_vec, indices) };
        }

        pub fn cross3(self: Self, other: Self) VectorError!Self {
            if (N < 3) {
                return VectorError.InvalidOperation;
            }
            const a = self.toArray();
            const b = other.toArray();
            var result: [N]T = undefined;
            result[0] = a[1] * b[2] - a[2] * b[1];
            result[1] = a[2] * b[0] - a[0] * b[2];
            result[2] = a[0] * b[1] - a[1] * b[0];
            var i: usize = 3; while (i < N) : (i += 1) {
                result[i] = if (T == f32 or T == f64) @as(T, 0.0) else @as(T, 0);
            }
            return Self.initFromArray(result);
        }

        pub fn distance(self: Self, other: Self) T {
            if (!is_float) {
                @compileError("distance requires floating-point type");
            }
            return self.sub(other).magnitude();
        }

        pub fn lerp(self: Self, other: Self, t: T) Self {
            if (!is_float) {
                @compileError("lerp requires floating-point type");
            }
            const one_minus_t: VecType = @splat(1.0 - t);
            const t_vec: VecType = @splat(t);
            return Self{ .data = self.data * one_minus_t + other.data * t_vec };
        }

        pub fn clamp(self: Self, min_val: T, max_val: T) Self {
            const min_vec: VecType = @splat(min_val);
            const max_vec: VecType = @splat(max_val);
            return Self{ .data = @max(min_vec, @min(max_vec, self.data)) };
        }

        pub fn negate(self: Self) Self {
            const zero: VecType = @splat(if (T == f32 or T == f64) @as(T, 0.0) else @as(T, 0));
            return Self{ .data = zero - self.data };
        }

        pub fn reflect(self: Self, normal: Self) Self {
            if (!is_float) {
                @compileError("reflect requires floating-point type");
            }
            const normalized_normal = normal.normalize();
            const d = self.dot(normalized_normal);
            const two_d: VecType = @splat(2 * d);
            return Self{ .data = self.data - two_d * normalized_normal.data };
        }

        pub fn isFinite(self: Self) bool {
            if (!is_float) return true;
            const arr = self.toArray();
            for (arr) |v| {
                if (std.math.isNan(v) or std.math.isInf(v)) {
                    return false;
                }
            }
            return true;
        }
    };
}

pub const F32x4 = SimdVector(f32, 4);
pub const F32x8 = SimdVector(f32, 8);
pub const F64x2 = SimdVector(f64, 2);
pub const F64x4 = SimdVector(f64, 4);
pub const I32x4 = SimdVector(i32, 4);
pub const I32x8 = SimdVector(i32, 8);

pub const VectorBatchEntry = struct {
    vector_type: VectorType,
    data: []align(32) u8,
    allocator: Allocator,
    is_valid: bool,

    const Self = @This();

    pub fn init(allocator: Allocator, vector_type: VectorType) !Self {
        const size = vector_type.totalSize();
        _ = vector_type.alignment();
        const data = try allocator.alignedAlloc(u8, 32, size);
        @memset(data, 0);
        return Self{
            .vector_type = vector_type,
            .data = data,
            .allocator = allocator,
            .is_valid = true,
        };
    }

    pub fn deinit(self: *Self) void {
        if (self.is_valid) {
            self.allocator.free(self.data);
            self.data = &[_]u8{};
            self.is_valid = false;
        }
    }

    pub fn asF32x4(self: *const Self) VectorError!F32x4 {
        if (self.vector_type != .f32x4) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr: *const [4]f32 = @ptrCast(@alignCast(self.data.ptr));
        return F32x4.initFromArray(arr.*);
    }

    pub fn asF32x8(self: *const Self) VectorError!F32x8 {
        if (self.vector_type != .f32x8) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr: *const [8]f32 = @ptrCast(@alignCast(self.data.ptr));
        return F32x8.initFromArray(arr.*);
    }

    pub fn asF64x2(self: *const Self) VectorError!F64x2 {
        if (self.vector_type != .f64x2) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr: *const [2]f64 = @ptrCast(@alignCast(self.data.ptr));
        return F64x2.initFromArray(arr.*);
    }

    pub fn asF64x4(self: *const Self) VectorError!F64x4 {
        if (self.vector_type != .f64x4) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr: *const [4]f64 = @ptrCast(@alignCast(self.data.ptr));
        return F64x4.initFromArray(arr.*);
    }

    pub fn asI32x4(self: *const Self) VectorError!I32x4 {
        if (self.vector_type != .i32x4) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr: *const [4]i32 = @ptrCast(@alignCast(self.data.ptr));
        return I32x4.initFromArray(arr.*);
    }

    pub fn asI32x8(self: *const Self) VectorError!I32x8 {
        if (self.vector_type != .i32x8) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr: *const [8]i32 = @ptrCast(@alignCast(self.data.ptr));
        return I32x8.initFromArray(arr.*);
    }

    pub fn setF32x4(self: *Self, vec: F32x4) VectorError!void {
        if (self.vector_type != .f32x4) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr = vec.toArray();
        const dest: *[4]f32 = @ptrCast(@alignCast(self.data.ptr));
        dest.* = arr;
    }

    pub fn setF32x8(self: *Self, vec: F32x8) VectorError!void {
        if (self.vector_type != .f32x8) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr = vec.toArray();
        const dest: *[8]f32 = @ptrCast(@alignCast(self.data.ptr));
        dest.* = arr;
    }

    pub fn setF64x2(self: *Self, vec: F64x2) VectorError!void {
        if (self.vector_type != .f64x2) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr = vec.toArray();
        const dest: *[2]f64 = @ptrCast(@alignCast(self.data.ptr));
        dest.* = arr;
    }

    pub fn setF64x4(self: *Self, vec: F64x4) VectorError!void {
        if (self.vector_type != .f64x4) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr = vec.toArray();
        const dest: *[4]f64 = @ptrCast(@alignCast(self.data.ptr));
        dest.* = arr;
    }

    pub fn setI32x4(self: *Self, vec: I32x4) VectorError!void {
        if (self.vector_type != .i32x4) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr = vec.toArray();
        const dest: *[4]i32 = @ptrCast(@alignCast(self.data.ptr));
        dest.* = arr;
    }

    pub fn setI32x8(self: *Self, vec: I32x8) VectorError!void {
        if (self.vector_type != .i32x8) return VectorError.TypeMismatch;
        if (!self.is_valid) return VectorError.InvalidOperation;
        const arr = vec.toArray();
        const dest: *[8]i32 = @ptrCast(@alignCast(self.data.ptr));
        dest.* = arr;
    }
};

pub const VectorBatch = struct {
    vectors: ArrayList(VectorBatchEntry),
    batch_size: usize,
    allocator: Allocator,
    processed_count: usize,
    total_unique_processed: usize,
    skipped_count: usize,

    const Self = @This();

    pub fn init(allocator: Allocator, batch_size: usize) Self {
        return Self{
            .vectors = ArrayList(VectorBatchEntry).init(allocator),
            .batch_size = batch_size,
            .allocator = allocator,
            .processed_count = 0,
            .total_unique_processed = 0,
            .skipped_count = 0,
        };
    }

    pub fn deinit(self: *Self) void {
        for (self.vectors.items) |*entry| {
            entry.deinit();
        }
        self.vectors.deinit();
    }

    pub fn addVector(self: *Self, vector_type: VectorType) !usize {
        var entry = try VectorBatchEntry.init(self.allocator, vector_type);
        errdefer entry.deinit();
        try self.vectors.append(entry);
        return self.vectors.items.len - 1;
    }

    pub fn addF32x4(self: *Self, vec: F32x4) !usize {
        const idx = try self.addVector(.f32x4);
        try self.vectors.items[idx].setF32x4(vec);
        return idx;
    }

    pub fn addF32x8(self: *Self, vec: F32x8) !usize {
        const idx = try self.addVector(.f32x8);
        try self.vectors.items[idx].setF32x8(vec);
        return idx;
    }

    pub fn addF64x2(self: *Self, vec: F64x2) !usize {
        const idx = try self.addVector(.f64x2);
        try self.vectors.items[idx].setF64x2(vec);
        return idx;
    }

    pub fn addF64x4(self: *Self, vec: F64x4) !usize {
        const idx = try self.addVector(.f64x4);
        try self.vectors.items[idx].setF64x4(vec);
        return idx;
    }

    pub fn addI32x4(self: *Self, vec: I32x4) !usize {
        const idx = try self.addVector(.i32x4);
        try self.vectors.items[idx].setI32x4(vec);
        return idx;
    }

    pub fn addI32x8(self: *Self, vec: I32x8) !usize {
        const idx = try self.addVector(.i32x8);
        try self.vectors.items[idx].setI32x8(vec);
        return idx;
    }

    pub fn getEntry(self: *const Self, index: usize) ?*const VectorBatchEntry {
        if (index >= self.vectors.items.len) return null;
        return &self.vectors.items[index];
    }

    pub fn getEntryMut(self: *Self, index: usize) ?*VectorBatchEntry {
        if (index >= self.vectors.items.len) return null;
        return &self.vectors.items[index];
    }

    pub fn processBatch(self: *Self, operation: BatchOperation) !void {
        const process_count = @min(self.batch_size, self.vectors.items.len);
        var success_count: usize = 0;
        var skip_count: usize = 0;
        var i: usize = 0; while (i < process_count) : (i += 1) {
            const entry = &self.vectors.items[i];
            switch (operation) {
                .normalize => self.normalizeEntry(entry) catch |err| switch (err) {
                    VectorError.InvalidOperation => {
                        skip_count += 1;
                        continue;
                    },
                    else => return err,
                },
                .scale => |s| self.scaleEntry(entry, s) catch |err| switch (err) {
                    VectorError.InvalidOperation => {
                        skip_count += 1;
                        continue;
                    },
                    else => return err,
                },
                .abs => self.absEntry(entry) catch |err| switch (err) {
                    VectorError.InvalidOperation => {
                        skip_count += 1;
                        continue;
                    },
                    else => return err,
                },
                .sqrt => self.sqrtEntry(entry) catch |err| switch (err) {
                    VectorError.InvalidOperation => {
                        skip_count += 1;
                        continue;
                    },
                    else => return err,
                },
                // The RSF coupling variants never reach the arithmetic vector
                // batch: `VPU.processVectors` routes them to the coupling batch
                // before this point. They are listed explicitly so the switch
                // stays exhaustive and a future variant cannot be dropped.
                .coupling_forward, .coupling_inverse, .coupling_adjoint, .coupling_diffuse, .coupling_causal_forward => {
                    skip_count += 1;
                    continue;
                },
            }
            success_count += 1;
        }
        self.processed_count = success_count;
        self.skipped_count = skip_count;
        self.total_unique_processed += success_count;
    }

    fn normalizeEntry(self: *Self, entry: *VectorBatchEntry) !void {
        _ = self;
        switch (entry.vector_type) {
            .f32x4 => {
                const vec = try entry.asF32x4();
                try entry.setF32x4(vec.normalize());
            },
            .f32x8 => {
                const vec = try entry.asF32x8();
                try entry.setF32x8(vec.normalize());
            },
            .f64x2 => {
                const vec = try entry.asF64x2();
                try entry.setF64x2(vec.normalize());
            },
            .f64x4 => {
                const vec = try entry.asF64x4();
                try entry.setF64x4(vec.normalize());
            },
            .i32x4, .i32x8 => return VectorError.InvalidOperation,
        }
    }

    fn scaleEntry(self: *Self, entry: *VectorBatchEntry, scalar: f64) !void {
        _ = self;
        switch (entry.vector_type) {
            .f32x4 => {
                const vec = try entry.asF32x4();
                try entry.setF32x4(vec.scale(@floatCast(scalar)));
            },
            .f32x8 => {
                const vec = try entry.asF32x8();
                try entry.setF32x8(vec.scale(@floatCast(scalar)));
            },
            .f64x2 => {
                const vec = try entry.asF64x2();
                try entry.setF64x2(vec.scale(scalar));
            },
            .f64x4 => {
                const vec = try entry.asF64x4();
                try entry.setF64x4(vec.scale(scalar));
            },
            .i32x4 => {
                const vec = try entry.asI32x4();
                try entry.setI32x4(vec.scale(@intFromFloat(scalar)));
            },
            .i32x8 => {
                const vec = try entry.asI32x8();
                try entry.setI32x8(vec.scale(@intFromFloat(scalar)));
            },
        }
    }

    fn absEntry(self: *Self, entry: *VectorBatchEntry) !void {
        _ = self;
        switch (entry.vector_type) {
            .f32x4 => {
                const vec = try entry.asF32x4();
                try entry.setF32x4(vec.abs());
            },
            .f32x8 => {
                const vec = try entry.asF32x8();
                try entry.setF32x8(vec.abs());
            },
            .f64x2 => {
                const vec = try entry.asF64x2();
                try entry.setF64x2(vec.abs());
            },
            .f64x4 => {
                const vec = try entry.asF64x4();
                try entry.setF64x4(vec.abs());
            },
            .i32x4 => {
                const vec = try entry.asI32x4();
                try entry.setI32x4(vec.abs());
            },
            .i32x8 => {
                const vec = try entry.asI32x8();
                try entry.setI32x8(vec.abs());
            },
        }
    }

    fn sqrtEntry(self: *Self, entry: *VectorBatchEntry) !void {
        _ = self;
        switch (entry.vector_type) {
            .f32x4 => {
                const vec = try entry.asF32x4();
                try entry.setF32x4(vec.sqrt());
            },
            .f32x8 => {
                const vec = try entry.asF32x8();
                try entry.setF32x8(vec.sqrt());
            },
            .f64x2 => {
                const vec = try entry.asF64x2();
                try entry.setF64x2(vec.sqrt());
            },
            .f64x4 => {
                const vec = try entry.asF64x4();
                try entry.setF64x4(vec.sqrt());
            },
            .i32x4, .i32x8 => return VectorError.InvalidOperation,
        }
    }

    pub fn transformAll(self: *Self, transform_fn: *const fn (F64x4) F64x4) !void {
        for (self.vectors.items) |*entry| {
            if (entry.vector_type == .f64x4) {
                const vec = try entry.asF64x4();
                try entry.setF64x4(transform_fn(vec));
            }
        }
    }

    pub fn reduceAll(self: *Self) f64 {
        var total: f64 = 0;
        for (self.vectors.items) |*entry| {
            switch (entry.vector_type) {
                .f32x4 => {
                    if (entry.asF32x4()) |vec| {
                        total += @as(f64, vec.reduce_add());
                    } else |_| {}
                },
                .f32x8 => {
                    if (entry.asF32x8()) |vec| {
                        total += @as(f64, vec.reduce_add());
                    } else |_| {}
                },
                .f64x2 => {
                    if (entry.asF64x2()) |vec| {
                        total += vec.reduce_add();
                    } else |_| {}
                },
                .f64x4 => {
                    if (entry.asF64x4()) |vec| {
                        total += vec.reduce_add();
                    } else |_| {}
                },
                .i32x4 => {
                    if (entry.asI32x4()) |vec| {
                        total += @as(f64, @floatFromInt(vec.reduce_add()));
                    } else |_| {}
                },
                .i32x8 => {
                    if (entry.asI32x8()) |vec| {
                        total += @as(f64, @floatFromInt(vec.reduce_add()));
                    } else |_| {}
                },
            }
        }
        return total;
    }

    pub fn count(self: *const Self) usize {
        return self.vectors.items.len;
    }

    pub fn clear(self: *Self) void {
        for (self.vectors.items) |*entry| {
            entry.deinit();
        }
        self.vectors.clearRetainingCapacity();
        self.processed_count = 0;
    }
};

/// A validated, borrowed view of one RSF coupling layer's parameters.
///
/// Every field is checked by `validate` before the lanes are driven: the two
/// parameter tensors must carry `.layer_weight_s` / `.layer_weight_t` bindings
/// belonging to the *same* model and layer, with matching `dim`. An unbound or
/// misbound tensor is rejected with the typed `types.RSFBindingError`, never
/// silently coerced. `mask` selects the causal cross-token coupling mode of
/// Section 4.8 when non-null; the per-token row coupling is used otherwise.
pub const CouplingParamsRef = struct {
    model_id: u64,
    layer_index: usize,
    dim: usize,
    s_weight: *const core_tensor.Tensor,
    t_weight: *const core_tensor.Tensor,
    clip_min: f32 = core_tensor.rsf_default_clip_min,
    clip_max: f32 = core_tensor.rsf_default_clip_max,
    diffusion: bool = false,
    mask: ?*const core_types.RSFSequenceMask = null,

    const Self = @This();

    pub fn validate(self: Self) core_types.RSFBindingError!void {
        const s_binding = self.s_weight.binding() orelse return core_types.RSFBindingError.RSFBindingRequired;
        const t_binding = self.t_weight.binding() orelse return core_types.RSFBindingError.RSFBindingRequired;
        try s_binding.requireSpace(.layer_weight_s);
        try t_binding.requireSpace(.layer_weight_t);
        try s_binding.requireDim(self.dim);
        try t_binding.requireDim(self.dim);
        if (self.model_id != 0) {
            try s_binding.requireModel(self.model_id);
            try t_binding.requireModel(self.model_id);
        }
        try s_binding.requireLayer(self.layer_index);
        try t_binding.requireLayer(self.layer_index);
        const required = self.dim * core_tensor.coupling_width;
        if (self.s_weight.data.len < required) return core_types.RSFBindingError.RSFDimMismatch;
        if (self.t_weight.data.len < required) return core_types.RSFBindingError.RSFDimMismatch;
    }

    /// Builds the canonical parameter view consumed by the `tensor.zig`
    /// kernels. `validate` must have succeeded; it is re-run here so a params
    /// view can never be formed from misbound storage.
    pub fn params(self: Self) core_types.Error!core_tensor.RSFCouplingParams {
        self.validate() catch return core_types.Error.InvalidArgument;
        return core_tensor.RSFCouplingParams.init(
            self.s_weight.data,
            self.t_weight.data,
            self.dim,
            self.clip_min,
            self.clip_max,
        );
    }

    pub fn diffusionLayout(self: Self) ?core_types.RSFDiffusionLayout {
        return core_types.rsfDiffusionLayout(self.dim * 2);
    }
};

/// A batch of RSF coupling rows held as one contiguous `[count, 2*dim]` slab
/// plus the binding that records which model/layer produced it. This is the
/// "batches of coupling lanes plus their bindings" storage of Phase 9: the
/// existing arithmetic `VectorBatch` is left untouched for the quantum/LNS
/// utilities that consume it.
pub const CouplingBatch = struct {
    rows: ArrayList(f32),
    count: usize,
    dim: usize,
    binding: core_types.RSFBinding,
    allocator: Allocator,

    const Self = @This();

    pub fn init(allocator: Allocator, dim: usize, binding: core_types.RSFBinding) Self {
        return .{
            .rows = ArrayList(f32).init(allocator),
            .count = 0,
            .dim = dim,
            .binding = binding,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        self.rows.deinit();
        self.count = 0;
        self.dim = 0;
    }

    pub fn reset(self: *Self) void {
        self.rows.clearRetainingCapacity();
        self.count = 0;
    }

    pub fn rowLen(self: Self) usize {
        return self.dim * 2;
    }

    pub fn addRow(self: *Self, values: []const f32) !usize {
        if (values.len != self.rowLen()) return error.StateShapeMismatch;
        try self.rows.appendSlice(values);
        self.count += 1;
        return self.count - 1;
    }

    pub fn row(self: *Self, index: usize) ![]f32 {
        if (index >= self.count) return error.OutOfBounds;
        const len = self.rowLen();
        return self.rows.items[index * len ..][0..len];
    }

    pub fn rowConst(self: *const Self, index: usize) ![]const f32 {
        if (index >= self.count) return error.OutOfBounds;
        const len = self.rowLen();
        return self.rows.items[index * len ..][0..len];
    }

    /// Applies the canonical coupling forward to every row. Returns the summed
    /// `Σ_d c[d]` log-det over the batch (f64 accumulation, cast once).
    pub fn forward(self: *Self, params: CouplingParamsRef, scale: []f32, trans: []f32) !f64 {
        try params.validate();
        if (params.dim != self.dim) return core_types.RSFBindingError.RSFDimMismatch;
        const p = try params.params();
        const logdet = try core_tensor.couplingForwardRows(p, self.rows.items, self.count, scale, trans);
        if (params.diffusion) {
            const layout = params.diffusionLayout() orelse return error.ZeroDimension;
            try core_tensor.globalDiffuseRowsStack(self.rows.items, self.count, layout);
        }
        return logdet;
    }

    /// Applies the exact coupling inverse to every row, undoing the diffusion
    /// factor first (Θ is its own inverse, so the order is the mirror image).
    pub fn inverse(self: *Self, params: CouplingParamsRef, scale: []f32, trans: []f32) !f64 {
        try params.validate();
        if (params.dim != self.dim) return core_types.RSFBindingError.RSFDimMismatch;
        const p = try params.params();
        if (params.diffusion) {
            const layout = params.diffusionLayout() orelse return error.ZeroDimension;
            try core_tensor.globalDiffuseRowsStack(self.rows.items, self.count, layout);
        }
        return try core_tensor.couplingInverseRows(p, self.rows.items, self.count, scale, trans);
    }

    /// Applies the unparameterized global diffusion Θ to every row.
    pub fn diffuse(self: *Self) !void {
        if (self.count == 0) return;
        const layout = core_types.rsfDiffusionLayout(self.rowLen()) orelse return error.ZeroDimension;
        if (!core_tensor.diffusionLayoutIsApplicable(self.rowLen(), layout)) return error.StateShapeMismatch;
        try core_tensor.globalDiffuseRowsStack(self.rows.items, self.count, layout);
    }

    /// Causal cross-token coupling over the whole batch (Section 4.8). The
    /// batch is interpreted as `[sequences, seq_len, dim, 2]` flattened, so
    /// `count` must be a whole multiple of `mask.seq_len`. Returns the summed
    /// `Σ_t Σ_d s_{t,d}` log-det over every sequence.
    pub fn causalForward(self: *Self, params: CouplingParamsRef, scratch: *CausalCouplingScratch) !f64 {
        const mask = params.mask orelse return error.MaskRequired;
        try params.validate();
        if (params.dim != self.dim) return core_types.RSFBindingError.RSFDimMismatch;
        try scratch.require(mask.seq_len, self.dim);
        const p = try params.params();
        const sequences = self.count / mask.seq_len;
        var total: f64 = 0.0;
        for (0..sequences) |s| {
            const base = s * mask.seq_len * self.rowLen();
            gatherHalves(self.rows.items[base .. base + mask.seq_len * self.rowLen()], mask.seq_len, self.dim, scratch.x1, scratch.x2);
            total += try core_tensor.causalCouplingForward(
                p,
                mask.*,
                scratch.x1,
                scratch.x2,
                scratch.y1,
                scratch.y2,
                scratch.key,
                scratch.scale,
                scratch.trans,
            );
            scatterHalves(scratch.y1, scratch.y2, mask.seq_len, self.dim, self.rows.items[base .. base + mask.seq_len * self.rowLen()]);
        }
        return total;
    }

    /// Exact inverse of `causalForward`, using the three-step procedure of
    /// Section 4.8 (recover `X_2`, re-evaluate `K`, then `X_1 = Y_1·e^{−s}`).
    pub fn causalInverse(self: *Self, params: CouplingParamsRef, scratch: *CausalCouplingScratch) !void {
        const mask = params.mask orelse return error.MaskRequired;
        try params.validate();
        if (params.dim != self.dim) return core_types.RSFBindingError.RSFDimMismatch;
        try scratch.require(mask.seq_len, self.dim);
        const p = try params.params();
        const sequences = self.count / mask.seq_len;
        for (0..sequences) |s| {
            const base = s * mask.seq_len * self.rowLen();
            gatherHalves(self.rows.items[base .. base + mask.seq_len * self.rowLen()], mask.seq_len, self.dim, scratch.x1, scratch.x2);
            _ = try core_tensor.causalCouplingInverse(
                p,
                mask.*,
                scratch.x1,
                scratch.x2,
                scratch.x1,
                scratch.x2,
                scratch.key,
                scratch.scale,
                scratch.trans,
            );
            scatterHalves(scratch.x1, scratch.x2, mask.seq_len, self.dim, self.rows.items[base .. base + mask.seq_len * self.rowLen()]);
        }
    }
};

/// Reusable gather/scatter scratch for the causal coupling path. Allocated
/// once per traversal and reused across layers and sequences, so the causal
/// path never allocates in the layer loop.
pub const CausalCouplingScratch = struct {
    x1: []f32,
    x2: []f32,
    y1: []f32,
    y2: []f32,
    key: []f32,
    scale: []f32,
    trans: []f32,
    seq_len: usize,
    dim: usize,
    allocator: Allocator,

    const Self = @This();

    pub fn init(allocator: Allocator, seq_len: usize, dim: usize) !Self {
        const x1 = try allocator.alloc(f32, seq_len * dim);
        errdefer allocator.free(x1);
        const x2 = try allocator.alloc(f32, seq_len * dim);
        errdefer allocator.free(x2);
        const y1 = try allocator.alloc(f32, seq_len * dim);
        errdefer allocator.free(y1);
        const y2 = try allocator.alloc(f32, seq_len * dim);
        errdefer allocator.free(y2);
        const key = try allocator.alloc(f32, dim);
        errdefer allocator.free(key);
        const scale = try allocator.alloc(f32, dim);
        errdefer allocator.free(scale);
        const trans = try allocator.alloc(f32, dim);
        return Self{
            .x1 = x1,
            .x2 = x2,
            .y1 = y1,
            .y2 = y2,
            .key = key,
            .scale = scale,
            .trans = trans,
            .seq_len = seq_len,
            .dim = dim,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.x1);
        self.allocator.free(self.x2);
        self.allocator.free(self.y1);
        self.allocator.free(self.y2);
        self.allocator.free(self.key);
        self.allocator.free(self.scale);
        self.allocator.free(self.trans);
        self.x1 = &.{};
        self.x2 = &.{};
        self.y1 = &.{};
        self.y2 = &.{};
        self.key = &.{};
        self.scale = &.{};
        self.trans = &.{};
        self.seq_len = 0;
        self.dim = 0;
    }

    pub fn require(self: *Self, seq_len: usize, dim: usize) !void {
        if (self.seq_len == seq_len and self.dim == dim) return;
        if (self.seq_len != 0 or self.dim != 0) self.deinit();
        self.* = try init(self.allocator, seq_len, dim);
    }
};

/// Splits a `[seq_len, 2*dim]` row block into its contiguous even/odd planes.
fn gatherHalves(rows: []const f32, seq_len: usize, dim: usize, x1: []f32, x2: []f32) void {
    for (0..seq_len) |t| {
        const base = t * 2 * dim;
        @memcpy(x1[t * dim ..][0..dim], rows[base .. base + dim]);
        @memcpy(x2[t * dim ..][0..dim], rows[base + dim .. base + 2 * dim]);
    }
}

/// Cosine similarity between two single-row latent states, computed in f64
/// over the interleaved `[dim, 2]` storage. Returns `0` for a zero vector
/// rather than dividing by zero, and is used to re-weight relational edges
/// from measured latent geometry.
pub fn latentCosine(a: RSFLatentState, b: RSFLatentState) !f64 {
    if (a.data.data.len != b.data.data.len) return error.StateShapeMismatch;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a.data.data, b.data.data) |x, y| {
        const xf: f64 = @floatCast(x);
        const yf: f64 = @floatCast(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom <= 1e-30) return 0.0;
    return dot / denom;
}

/// Reassembles contiguous even/odd planes back into `[seq_len, 2*dim]` rows.
fn scatterHalves(x1: []const f32, x2: []const f32, seq_len: usize, dim: usize, rows: []f32) void {
    for (0..seq_len) |t| {
        const base = t * 2 * dim;
        @memcpy(rows[base .. base + dim], x1[t * dim ..][0..dim]);
        @memcpy(rows[base + dim .. base + 2 * dim], x2[t * dim ..][0..dim]);
    }
}

pub const BatchOperation = union(enum) {
    normalize: void,
    scale: f64,
    abs: void,
    sqrt: void,
    /// RSF-native coupling operations. Each carries the validated parameter
    /// reference; `processVectors` routes them to the coupling batch, never to
    /// the arithmetic `VectorBatch`.
    coupling_forward: CouplingParamsRef,
    coupling_inverse: CouplingParamsRef,
    coupling_adjoint: CouplingParamsRef,
    coupling_diffuse: void,
    coupling_causal_forward: CouplingParamsRef,
};

pub const Matrix4x4 = struct {
    data: [4]F32x4,

    const Self = @This();

    pub fn identity() Self {
        return Self{
            .data = .{
                F32x4.initFromArray(.{ 1, 0, 0, 0 }),
                F32x4.initFromArray(.{ 0, 1, 0, 0 }),
                F32x4.initFromArray(.{ 0, 0, 1, 0 }),
                F32x4.initFromArray(.{ 0, 0, 0, 1 }),
            },
        };
    }

    pub fn zero() Self {
        return Self{
            .data = .{
                F32x4.init(0),
                F32x4.init(0),
                F32x4.init(0),
                F32x4.init(0),
            },
        };
    }

    pub fn fromRows(r0: [4]f32, r1: [4]f32, r2: [4]f32, r3: [4]f32) Self {
        return Self{
            .data = .{
                F32x4.initFromArray(r0),
                F32x4.initFromArray(r1),
                F32x4.initFromArray(r2),
                F32x4.initFromArray(r3),
            },
        };
    }

    pub fn getChecked(self: Self, row_idx: usize, col_idx: usize) VectorError!f32 {
        if (row_idx >= 4 or col_idx >= 4) {
            return VectorError.OutOfBounds;
        }
        return self.data[row_idx].get(col_idx);
    }

    pub fn get(self: Self, row_idx: usize, col_idx: usize) f32 {
        if (row_idx >= 4 or col_idx >= 4) {
            return 0;
        }
        return self.data[row_idx].get(col_idx);
    }

    pub fn setChecked(self: *Self, row_idx: usize, col_idx: usize, value: f32) VectorError!void {
        if (row_idx >= 4 or col_idx >= 4) {
            return VectorError.OutOfBounds;
        }
        self.data[row_idx].set(col_idx, value);
    }

    pub fn set(self: *Self, row_idx: usize, col_idx: usize, value: f32) void {
        if (row_idx >= 4 or col_idx >= 4) {
            return;
        }
        self.data[row_idx].set(col_idx, value);
    }

    pub fn row(self: Self, idx: usize) F32x4 {
        if (idx >= 4) return F32x4.init(0);
        return self.data[idx];
    }

    pub fn col(self: Self, idx: usize) F32x4 {
        if (idx >= 4) return F32x4.init(0);
        return F32x4.initFromArray(.{
            self.data[0].get(idx),
            self.data[1].get(idx),
            self.data[2].get(idx),
            self.data[3].get(idx),
        });
    }

    pub fn add(self: Self, other: Self) Self {
        return Self{
            .data = .{
                self.data[0].add(other.data[0]),
                self.data[1].add(other.data[1]),
                self.data[2].add(other.data[2]),
                self.data[3].add(other.data[3]),
            },
        };
    }

    pub fn sub(self: Self, other: Self) Self {
        return Self{
            .data = .{
                self.data[0].sub(other.data[0]),
                self.data[1].sub(other.data[1]),
                self.data[2].sub(other.data[2]),
                self.data[3].sub(other.data[3]),
            },
        };
    }

    pub fn scale(self: Self, scalar: f32) Self {
        return Self{
            .data = .{
                self.data[0].scale(scalar),
                self.data[1].scale(scalar),
                self.data[2].scale(scalar),
                self.data[3].scale(scalar),
            },
        };
    }

    pub fn frobeniusNorm(self: Self) f32 {
        var sum: f32 = 0;
        var i: usize = 0; while (i < 4) : (i += 1) {
            const row_vec = self.data[i];
            const squared = row_vec.mul(row_vec);
            sum += squared.reduce_add();
        }
        return @sqrt(sum);
    }
};

pub const MatrixOps = struct {
    allocator: Allocator,

    const Self = @This();

    pub fn init(allocator: Allocator) Self {
        return Self{ .allocator = allocator };
    }

    pub fn matmul4x4(self: *Self, a: Matrix4x4, b: Matrix4x4) Matrix4x4 {
        _ = self;
        var result = Matrix4x4.zero();
        var i: usize = 0; while (i < 4) : (i += 1) {
            var j: usize = 0; while (j < 4) : (j += 1) {
                var sum: f32 = 0;
                var k: usize = 0; while (k < 4) : (k += 1) {
                    sum += a.get(i, k) * b.get(k, j);
                }
                result.set(i, j, sum);
            }
        }
        return result;
    }

    pub fn matmul4x4Simd(self: *Self, a: Matrix4x4, b: Matrix4x4) Matrix4x4 {
        const b_t = self.transpose4x4(b);
        var result: [4]F32x4 = undefined;
        var i: usize = 0; while (i < 4) : (i += 1) {
            const row_a = a.data[i];
            result[i] = F32x4.initFromArray(.{
                row_a.dot(b_t.data[0]),
                row_a.dot(b_t.data[1]),
                row_a.dot(b_t.data[2]),
                row_a.dot(b_t.data[3]),
            });
        }
        return Matrix4x4{ .data = result };
    }

    pub fn transpose4x4(self: *Self, m: Matrix4x4) Matrix4x4 {
        _ = self;
        var result = Matrix4x4.zero();
        var i: usize = 0; while (i < 4) : (i += 1) {
            var j: usize = 0; while (j < 4) : (j += 1) {
                result.set(j, i, m.get(i, j));
            }
        }
        return result;
    }

    pub fn determinant4x4(self: *Self, m: Matrix4x4) f32 {
        var det: f32 = 0;
        var i: usize = 0; while (i < 4) : (i += 1) {
            const minor = self.minor3x3(m, 0, i);
            const sign: f32 = if (i % 2 == 0) 1.0 else -1.0;
            det += sign * m.get(0, i) * minor;
        }
        return det;
    }

    fn minor3x3(self: *Self, m: Matrix4x4, skip_row: usize, skip_col: usize) f32 {
        _ = self;
        var submatrix: [3][3]f32 = undefined;
        var si: usize = 0;
        var i: usize = 0; while (i < 4) : (i += 1) {
            if (i == skip_row) continue;
            var sj: usize = 0;
            var j: usize = 0; while (j < 4) : (j += 1) {
                if (j == skip_col) continue;
                submatrix[si][sj] = m.get(i, j);
                sj += 1;
            }
            si += 1;
        }
        return submatrix[0][0] * (submatrix[1][1] * submatrix[2][2] - submatrix[1][2] * submatrix[2][1]) -
            submatrix[0][1] * (submatrix[1][0] * submatrix[2][2] - submatrix[1][2] * submatrix[2][0]) +
            submatrix[0][2] * (submatrix[1][0] * submatrix[2][1] - submatrix[1][1] * submatrix[2][0]);
    }

    pub fn inverse4x4(self: *Self, m: Matrix4x4) ?Matrix4x4 {
        const det = self.determinant4x4(m);
        const norm = m.frobeniusNorm();
        const threshold = if (norm > 1.0) 1e-10 * norm else 1e-10;
        if (@abs(det) < threshold) {
            return null;
        }
        var adj = Matrix4x4.zero();
        var i: usize = 0; while (i < 4) : (i += 1) {
            var j: usize = 0; while (j < 4) : (j += 1) {
                const minor = self.minor3x3(m, i, j);
                const sign: f32 = if ((i + j) % 2 == 0) 1.0 else -1.0;
                adj.set(j, i, sign * minor / det);
            }
        }
        return adj;
    }

    pub fn qr_decomposition(self: *Self, m: Matrix4x4) struct { q: Matrix4x4, r: Matrix4x4 } {
        _ = self;
        var q = Matrix4x4.identity();
        var r = m;
        var k: usize = 0;
        while (k < 4) : (k += 1) {
            var col_k: [4]f32 = undefined;
            {
                var idx: usize = 0;
                while (idx < 4) : (idx += 1) {
                    col_k[idx] = r.get(idx, k);
                }
            }
            {
                var j_idx: usize = 0;
                while (j_idx < k) : (j_idx += 1) {
                    var dot_prod: f32 = 0;
                    {
                        var idx: usize = 0;
                        while (idx < 4) : (idx += 1) {
                            dot_prod += q.get(idx, j_idx) * col_k[idx];
                        }
                    }
                    {
                        var idx: usize = 0;
                        while (idx < 4) : (idx += 1) {
                            col_k[idx] -= dot_prod * q.get(idx, j_idx);
                        }
                    }
                }
            }
            var norm_sq: f32 = 0;
            for (col_k) |v| {
                norm_sq += v * v;
            }
            const norm_val = @sqrt(norm_sq);
            const rkk = r.get(k, k);
            const norm_threshold = 1e-10 * @max(1.0, if (rkk >= 0) rkk else -rkk);
            if (norm_val > norm_threshold) {
                var idx: usize = 0;
                while (idx < 4) : (idx += 1) {
                    q.set(idx, k, col_k[idx] / norm_val);
                }
            }
            {
                var j_idx: usize = k;
                while (j_idx < 4) : (j_idx += 1) {
                    var dot_prod: f32 = 0;
                    var idx: usize = 0;
                    while (idx < 4) : (idx += 1) {
                        dot_prod += q.get(idx, k) * r.get(idx, j_idx);
                    }
                    r.set(k, j_idx, dot_prod);
                }
            }
            {
                var idx: usize = k + 1;
                while (idx < 4) : (idx += 1) {
                    r.set(idx, k, 0);
                }
            }
        }
        return .{ .q = q, .r = r };
    }
};

pub const RelationalVectorOps = struct {
    allocator: Allocator,
    similarity_weight_phase: f64,
    similarity_weight_magnitude: f64,
    similarity_weight_quantum: f64,

    const Self = @This();

    pub fn init(allocator: Allocator) Self {
        return Self{
            .allocator = allocator,
            .similarity_weight_phase = 0.3,
            .similarity_weight_magnitude = 0.3,
            .similarity_weight_quantum = 0.4,
        };
    }

    pub fn initWithWeights(allocator: Allocator, phase_w: f64, mag_w: f64, quantum_w: f64) Self {
        return Self{
            .allocator = allocator,
            .similarity_weight_phase = phase_w,
            .similarity_weight_magnitude = mag_w,
            .similarity_weight_quantum = quantum_w,
        };
    }

    pub fn computeNodeSimilarity(self: *Self, n1: *const Node, n2: *const Node) f64 {
        const pd = n1.phase - n2.phase;
        const phase_diff = if (pd >= 0) pd else -pd;
        const normalized_phase = @min(phase_diff, 2.0 * std.math.pi) / (2.0 * std.math.pi);
        const md = n1.magnitude() - n2.magnitude();
        const mag_diff = if (md >= 0) md else -md;
        const abs_n1 = if (n1.magnitude() >= 0) n1.magnitude() else -n1.magnitude();
        const abs_n2 = if (n2.magnitude() >= 0) n2.magnitude() else -n2.magnitude();
        const max_mag = @max(abs_n1, abs_n2);
        const normalized_mag = if (max_mag > 0) mag_diff / max_mag else 0.0;
        const n1_mag = n1.quantumState().magnitude();
        const n2_mag = n2.quantumState().magnitude();
        const inner_prod = n1.quantumState().mul(n2.quantumState().conjugate()).magnitude();
        const normalized_quantum = if (n1_mag > 0 and n2_mag > 0)
            inner_prod / (n1_mag * n2_mag)
        else
            0.0;
        const weighted_sum = self.similarity_weight_phase * normalized_phase +
            self.similarity_weight_magnitude * normalized_mag +
            self.similarity_weight_quantum * (1.0 - normalized_quantum);
        return @max(0.0, @min(1.0, 1.0 - weighted_sum));
    }

    pub fn computeEdgeVectorBatch(self: *Self, edges: []const *Edge) !ArrayList(F64x4) {
        var batch = ArrayList(F64x4).init(self.allocator);
        errdefer batch.deinit();
        for (edges) |edge| {
            const vec = F64x4.initFromArray(.{
                edge.weight,
                edge.quantum_correlation.re,
                edge.quantum_correlation.im,
                edge.fractal_dimension,
            });
            try batch.append(vec);
        }
        return batch;
    }

    pub fn vectorizeGraph(self: *Self, graph: *SelfSimilarRelationalGraph) !ArrayList(F64x4) {
        var embeddings = ArrayList(F64x4).init(self.allocator);
        errdefer embeddings.deinit();
        var sorted_keys = ArrayList([]const u8).init(self.allocator);
        defer sorted_keys.deinit();
        var iter = graph.nodes.iterator();
        while (iter.next()) |entry| {
            try sorted_keys.append(entry.key_ptr.*);
        }
        std.mem.sort([]const u8, sorted_keys.items, {}, struct {
            fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lessThan);
        for (sorted_keys.items) |key| {
            if (graph.nodes.getPtr(key)) |node| {
                const vec = F64x4.initFromArray(.{
                    node.phase,
                    node.magnitude(),
                    node.quantumState().re,
                    node.quantumState().im,
                });
                try embeddings.append(vec);
            }
        }
        return embeddings;
    }

    pub fn parallelDotProduct(self: *Self, vectors1: []const F64x4, vectors2: []const F64x4) !ArrayList(f64) {
        var results = ArrayList(f64).init(self.allocator);
        _ = &self.similarity_weight_phase;
        errdefer results.deinit();
        const count = @min(vectors1.len, vectors2.len);
        var i: usize = 0; while (i < count) : (i += 1) {
            try results.append(vectors1[i].dot(vectors2[i]));
        }
        return results;
    }

    pub fn normalizeVectors(self: *Self, vectors: []F64x4) void {
        _ = self;
        for (vectors) |*vec| {
            vec.* = vec.normalize();
        }
    }

    pub fn applyQuantumRotation(self: *Self, vec: F64x4, theta: f64, phi: f64) F64x4 {
        _ = self;
        const cos_t = @cos(theta);
        const sin_t = @sin(theta);
        const cos_p = @cos(phi);
        const sin_p = @sin(phi);
        const arr = vec.toArray();
        return F64x4.initFromArray(.{
            arr[0] * cos_t - arr[1] * sin_t,
            arr[0] * sin_t + arr[1] * cos_t,
            arr[2] * cos_p - arr[3] * sin_p,
            arr[2] * sin_p + arr[3] * cos_p,
        });
    }

    pub fn computeGraphLaplacian(self: *Self, adjacency: []const []const f64, n: usize) !ArrayList(ArrayList(f64)) {
        var laplacian = ArrayList(ArrayList(f64)).init(self.allocator);
        errdefer {
            for (laplacian.items) |*row| {
                row.deinit();
            }
            laplacian.deinit();
        }
        var i: usize = 0; while (i < n) : (i += 1) {
            var row_list = ArrayList(f64).init(self.allocator);
            errdefer row_list.deinit();
            var degree: f64 = 0;
            {
                var j: usize = 0; while (j < n) : (j += 1) {
                    const adj_val = if (i < adjacency.len and j < adjacency[i].len)
                        adjacency[i][j]
                    else
                        0.0;
                    if (!std.math.isNan(adj_val) and !std.math.isInf(adj_val) and adj_val >= 0) {
                        degree += adj_val;
                    }
                }
            }
            var j: usize = 0; while (j < n) : (j += 1) {
                const adj_val = if (i < adjacency.len and j < adjacency[i].len)
                    adjacency[i][j]
                else
                    0.0;
                const safe_adj = if (std.math.isNan(adj_val) or std.math.isInf(adj_val) or adj_val < 0)
                    0.0
                else
                    adj_val;
                if (i == j) {
                    try row_list.append(degree - safe_adj);
                } else {
                    try row_list.append(-safe_adj);
                }
            }
            try laplacian.append(row_list);
        }
        return laplacian;
    }

    pub fn spectralEmbedding(self: *Self, adjacency: []const []const f64, n: usize, dimensions: usize) !ArrayList(F64x4) {
        var embeddings = ArrayList(F64x4).init(self.allocator);
        errdefer embeddings.deinit();
        var laplacian = try self.computeGraphLaplacian(adjacency, n);
        defer {
            for (laplacian.items) |*row| {
                row.deinit();
            }
            laplacian.deinit();
        }
        const actual_dims = @min(dimensions, 4);
        var i: usize = 0; while (i < n) : (i += 1) {
            var embedding: [4]f64 = .{ 0, 0, 0, 0 };
            var d: usize = 0; while (d < actual_dims) : (d += 1) {
                if (i < laplacian.items.len and d < laplacian.items[i].items.len) {
                    embedding[d] = laplacian.items[i].items[d];
                }
            }
            const vec = F64x4.initFromArray(embedding);
            try embeddings.append(vec.normalize());
        }
        return embeddings;
    }
};

pub const MemorySlice = struct {
    offset: usize,
    size: usize,
    in_use: bool,
    allocation_size: usize,
};

pub const MemoryPool = struct {
    pool: []align(32) u8,
    free_list: ArrayList(MemorySlice),
    allocator: Allocator,
    total_allocated: usize,
    pool_size: usize,

    const Self = @This();
    const MIN_ALLOCATION_SIZE: usize = 32;

    pub fn init(allocator: Allocator, pool_size: usize) !Self {
        const aligned_size = std.mem.alignForward(usize, pool_size, 32);
        const pool = try allocator.alignedAlloc(u8, 32, aligned_size);
        @memset(pool, 0);
        var free_list = ArrayList(MemorySlice).init(allocator);
        try free_list.append(MemorySlice{
            .offset = 0,
            .size = aligned_size,
            .in_use = false,
            .allocation_size = 0,
        });
        return Self{
            .pool = pool,
            .free_list = free_list,
            .allocator = allocator,
            .total_allocated = 0,
            .pool_size = aligned_size,
        };
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.pool);
        self.free_list.deinit();
    }

    pub fn alloc(self: *Self, size: usize) ?[]align(32) u8 {
        const aligned_size = std.mem.alignForward(usize, @max(size, MIN_ALLOCATION_SIZE), 32);
        var i: usize = 0; while (i < self.free_list.items.len) : (i += 1) {
            var slice = &self.free_list.items[i];
            if (!slice.in_use and slice.size >= aligned_size) {
                if (slice.size > aligned_size + MIN_ALLOCATION_SIZE) {
                    const new_slice = MemorySlice{
                        .offset = slice.offset + aligned_size,
                        .size = slice.size - aligned_size,
                        .in_use = false,
                        .allocation_size = 0,
                    };
                    self.free_list.insert(i + 1, new_slice) catch {
                        return null;
                    };
                    slice = &self.free_list.items[i];
                    slice.size = aligned_size;
                }
                slice.in_use = true;
                slice.allocation_size = aligned_size;
                self.total_allocated += aligned_size;
                const start = slice.offset;
                const ptr: [*]align(32) u8 = @ptrCast(@alignCast(self.pool.ptr + start));
                return ptr[0..aligned_size];
            }
        }
        return null;
    }

    pub fn free(self: *Self, ptr: []align(32) u8) bool {
        const ptr_addr = @intFromPtr(ptr.ptr);
        const pool_addr = @intFromPtr(self.pool.ptr);
        if (ptr_addr < pool_addr or ptr_addr >= pool_addr + self.pool_size) {
            return false;
        }
        const offset = ptr_addr - pool_addr;
        for (self.free_list.items) |*slice| {
            if (slice.offset == offset and slice.in_use) {
                const actual_size = slice.allocation_size;
                @memset(ptr[0..@min(ptr.len, actual_size)], 0);
                slice.in_use = false;
                self.total_allocated -|= actual_size;
                self.coalesceFreeBlocks();
                return true;
            }
        }
        return false;
    }

    fn coalesceFreeBlocks(self: *Self) void {
        if (self.free_list.items.len < 2) return;
        var i: usize = 0;
        while (i < self.free_list.items.len - 1) {
            const current = &self.free_list.items[i];
            const next = &self.free_list.items[i + 1];
            if (!current.in_use and !next.in_use and current.offset + current.size == next.offset) {
                current.size += next.size;
                _ = self.free_list.orderedRemove(i + 1);
            } else {
                i += 1;
            }
        }
    }

    pub fn getAllocatedSize(self: *const Self) usize {
        return self.total_allocated;
    }

    pub fn getPoolSize(self: *const Self) usize {
        return self.pool_size;
    }

    pub fn getFreeSize(self: *const Self) usize {
        var free_contiguous: usize = 0;
        for (self.free_list.items) |slice| {
            if (!slice.in_use) {
                free_contiguous += slice.size;
            }
        }
        return free_contiguous;
    }

    pub fn reset(self: *Self) void {
        @memset(self.pool, 0);
        self.free_list.clearRetainingCapacity();
        self.free_list.append(MemorySlice{
            .offset = 0,
            .size = self.pool_size,
            .in_use = false,
            .allocation_size = 0,
        }) catch {};
        self.total_allocated = 0;
    }
};

pub const VPUStatistics = struct {
    operations_completed: usize,
    simd_instructions_used: usize,
    cache_hits: usize,
    cache_misses: usize,
    memory_allocated: usize,
    memory_freed: usize,
    vectors_processed: usize,
    matrix_operations: usize,
    graph_operations: usize,
    bitmask_operations: usize,
    bitmask_popcount_lookups: usize,
    coupling_ops: usize,
    latents_flowed: usize,
    diffusion_rows: usize,
    causal_masks_built: usize,

    const Self = @This();

    pub fn init() Self {
        return Self{
            .operations_completed = 0,
            .simd_instructions_used = 0,
            .cache_hits = 0,
            .cache_misses = 0,
            .memory_allocated = 0,
            .memory_freed = 0,
            .vectors_processed = 0,
            .matrix_operations = 0,
            .graph_operations = 0,
            .bitmask_operations = 0,
            .bitmask_popcount_lookups = 0,
            .coupling_ops = 0,
            .latents_flowed = 0,
            .diffusion_rows = 0,
            .causal_masks_built = 0,
        };
    }

    pub fn reset(self: *Self) void {
        self.operations_completed = 0;
        self.simd_instructions_used = 0;
        self.cache_hits = 0;
        self.cache_misses = 0;
        self.memory_allocated = 0;
        self.memory_freed = 0;
        self.vectors_processed = 0;
        self.matrix_operations = 0;
        self.graph_operations = 0;
        self.bitmask_operations = 0;
        self.bitmask_popcount_lookups = 0;
        self.coupling_ops = 0;
        self.latents_flowed = 0;
        self.diffusion_rows = 0;
        self.causal_masks_built = 0;
    }

    pub fn clone(self: *const Self) Self {
        return Self{
            .operations_completed = self.operations_completed,
            .simd_instructions_used = self.simd_instructions_used,
            .cache_hits = self.cache_hits,
            .cache_misses = self.cache_misses,
            .memory_allocated = self.memory_allocated,
            .memory_freed = self.memory_freed,
            .vectors_processed = self.vectors_processed,
            .matrix_operations = self.matrix_operations,
            .graph_operations = self.graph_operations,
            .bitmask_operations = self.bitmask_operations,
            .bitmask_popcount_lookups = self.bitmask_popcount_lookups,
            .coupling_ops = self.coupling_ops,
            .latents_flowed = self.latents_flowed,
            .diffusion_rows = self.diffusion_rows,
            .causal_masks_built = self.causal_masks_built,
        };
    }

    pub fn mergeChecked(self: *Self, other: *const Self) bool {
        const max_usize = std.math.maxInt(usize);
        if (self.operations_completed > max_usize - other.operations_completed) return false;
        if (self.simd_instructions_used > max_usize - other.simd_instructions_used) return false;
        if (self.cache_hits > max_usize - other.cache_hits) return false;
        if (self.cache_misses > max_usize - other.cache_misses) return false;
        if (self.memory_allocated > max_usize - other.memory_allocated) return false;
        if (self.memory_freed > max_usize - other.memory_freed) return false;
        if (self.vectors_processed > max_usize - other.vectors_processed) return false;
        if (self.matrix_operations > max_usize - other.matrix_operations) return false;
        if (self.graph_operations > max_usize - other.graph_operations) return false;
        if (self.bitmask_operations > max_usize - other.bitmask_operations) return false;
        if (self.bitmask_popcount_lookups > max_usize - other.bitmask_popcount_lookups) return false;
        self.operations_completed += other.operations_completed;
        self.simd_instructions_used += other.simd_instructions_used;
        self.cache_hits += other.cache_hits;
        self.cache_misses += other.cache_misses;
        self.memory_allocated += other.memory_allocated;
        self.memory_freed += other.memory_freed;
        self.vectors_processed += other.vectors_processed;
        self.matrix_operations += other.matrix_operations;
        self.graph_operations += other.graph_operations;
        self.bitmask_operations += other.bitmask_operations;
        self.bitmask_popcount_lookups += other.bitmask_popcount_lookups;
        return true;
    }

    pub fn merge(self: *Self, other: *const Self) void {
        self.operations_completed +|= other.operations_completed;
        self.simd_instructions_used +|= other.simd_instructions_used;
        self.cache_hits +|= other.cache_hits;
        self.cache_misses +|= other.cache_misses;
        self.memory_allocated +|= other.memory_allocated;
        self.memory_freed +|= other.memory_freed;
        self.vectors_processed +|= other.vectors_processed;
        self.matrix_operations +|= other.matrix_operations;
        self.graph_operations +|= other.graph_operations;
        self.bitmask_operations +|= other.bitmask_operations;
        self.bitmask_popcount_lookups +|= other.bitmask_popcount_lookups;
    }

    pub fn getCacheHitRate(self: *const Self) f64 {
        const total = self.cache_hits + self.cache_misses;
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.cache_hits)) / @as(f64, @floatFromInt(total));
    }

    pub fn getSimdEfficiency(self: *const Self) f64 {
        if (self.operations_completed == 0) return 0.0;
        return @as(f64, @floatFromInt(self.simd_instructions_used)) /
            @as(f64, @floatFromInt(self.operations_completed));
    }

    pub fn getNetMemoryUsage(self: *const Self) usize {
        return self.memory_allocated -| self.memory_freed;
    }
};

pub const VectorCache = struct {
    entries: std.AutoHashMap(u64, CacheEntry),
    max_entries: usize,
    lru_queue: ArrayList(u64),
    allocator: Allocator,

    const Self = @This();

    const CacheEntry = struct {
        data: []u8,
        vector_type: VectorType,
        timestamp: i64,
    };

    pub fn init(allocator: Allocator, max_entries: usize) Self {
        return Self{
            .entries = std.AutoHashMap(u64, CacheEntry).init(allocator),
            .max_entries = max_entries,
            .lru_queue = ArrayList(u64).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        var iter = self.entries.iterator();
        while (iter.next()) |entry| {
            self.allocator.free(entry.value_ptr.data);
        }
        self.entries.deinit();
        self.lru_queue.deinit();
    }

    pub fn get(self: *Self, key: u64) ?CacheEntry {
        if (self.entries.get(key)) |entry| {
            self.updateLRU(key);
            return CacheEntry{
                .data = entry.data,
                .vector_type = entry.vector_type,
                .timestamp = entry.timestamp,
            };
        }
        return null;
    }

    pub fn put(self: *Self, key: u64, data: []const u8, vector_type: VectorType) !void {
        if (self.entries.get(key)) |existing| {
            self.allocator.free(existing.data);
            _ = self.entries.remove(key);
            var i: usize = 0; while (i < self.lru_queue.items.len) : (i += 1) {
                if (self.lru_queue.items[i] == key) {
                    _ = self.lru_queue.orderedRemove(i);
                    break;
                }
            }
        }
        if (self.entries.count() >= self.max_entries) {
            try self.evictLRU();
        }
        const data_copy = try self.allocator.dupe(u8, data);
        errdefer self.allocator.free(data_copy);
        try self.entries.put(key, CacheEntry{
            .data = data_copy,
            .vector_type = vector_type,
            .timestamp = @as(i64, @intCast(std.time.nanoTimestamp())),
        });
        try self.lru_queue.append(key);
    }

    fn updateLRU(self: *Self, key: u64) void {
        var i: usize = 0; while (i < self.lru_queue.items.len) : (i += 1) {
            if (self.lru_queue.items[i] == key) {
                _ = self.lru_queue.orderedRemove(i);
                self.lru_queue.append(key) catch {};
                return;
            }
        }
    }

    fn evictLRU(self: *Self) !void {
        while (self.lru_queue.items.len > 0 and self.entries.count() >= self.max_entries) {
            const key = self.lru_queue.orderedRemove(0);
            if (self.entries.fetchRemove(key)) |removed| {
                self.allocator.free(removed.value.data);
            }
        }
    }

    pub fn clear(self: *Self) void {
        var iter = self.entries.iterator();
        while (iter.next()) |entry| {
            self.allocator.free(entry.value_ptr.data);
        }
        self.entries.clearRetainingCapacity();
        self.lru_queue.clearRetainingCapacity();
    }

    pub fn contains(self: *const Self, key: u64) bool {
        return self.entries.contains(key);
    }

    pub fn count(self: *const Self) usize {
        return self.entries.count();
    }
};

pub const VPU = struct {
    memory_pool: MemoryPool,
    vector_batch: VectorBatch,
    /// RSF-native coupling lane batch. The arithmetic `vector_batch` above is
    /// retained for the quantum/LNS/SIMD utility paths; every RSF coupling
    /// operation in this facade runs through this batch instead.
    coupling_batch: CouplingBatch,
    /// Adjoint counterpart of `coupling_batch`: same geometry, holds the
    /// incoming output gradient on entry and `∂L/∂x` on return.
    gradient_batch: CouplingBatch,
    /// Accumulated parameter gradients for the layer currently being executed,
    /// each `[dim, 2]` in a layer `.gradient` tensor's layout.
    parameterGradS: []f32,
    parameterGradT: []f32,
    statistics: VPUStatistics,
    matrix_ops: MatrixOps,
    relational_ops: RelationalVectorOps,
    vector_cache: VectorCache,
    allocator: Allocator,
    cycle_count: usize,
    instruction_pointer: usize,

    const Self = @This();
    const DEFAULT_POOL_SIZE: usize = 1024 * 1024;
    const DEFAULT_BATCH_SIZE: usize = 256;
    const DEFAULT_CACHE_SIZE: usize = 1024;

    pub fn init(allocator: Allocator) !Self {
        return try initWithOptions(allocator, DEFAULT_POOL_SIZE, DEFAULT_BATCH_SIZE, DEFAULT_CACHE_SIZE);
    }

    pub fn initWithOptions(
        allocator: Allocator,
        pool_size: usize,
        batch_size: usize,
        cache_size: usize,
    ) !Self {
        var memory_pool = try MemoryPool.init(allocator, pool_size);
        errdefer memory_pool.deinit();
        var vector_batch = VectorBatch.init(allocator, batch_size);
        errdefer vector_batch.deinit();
        const matrix_ops = MatrixOps.init(allocator);
        const relational_ops = RelationalVectorOps.init(allocator);
        var vector_cache = VectorCache.init(allocator, cache_size);
        errdefer vector_cache.deinit();
        return Self{
            .memory_pool = memory_pool,
            .vector_batch = vector_batch,
            .coupling_batch = CouplingBatch.init(allocator, 0, core_types.RSFBinding.detached(.latent_state, 0)),
            .gradient_batch = CouplingBatch.init(allocator, 0, core_types.RSFBinding.detached(.latent_state, 0)),
            .parameterGradS = &.{},
            .parameterGradT = &.{},
            .statistics = VPUStatistics.init(),
            .matrix_ops = matrix_ops,
            .relational_ops = relational_ops,
            .vector_cache = vector_cache,
            .allocator = allocator,
            .cycle_count = 0,
            .instruction_pointer = 0,
        };
    }

    pub fn deinit(self: *Self) void {
        self.memory_pool.deinit();
        self.vector_batch.deinit();
        self.coupling_batch.deinit();
        self.gradient_batch.deinit();
        if (self.parameterGradS.len > 0) self.allocator.free(self.parameterGradS);
        if (self.parameterGradT.len > 0) self.allocator.free(self.parameterGradT);
        self.parameterGradS = &.{};
        self.parameterGradT = &.{};
        self.vector_cache.deinit();
    }

    pub fn processVectors(self: *Self, operation: BatchOperation) !void {
        switch (operation) {
            .coupling_forward, .coupling_inverse, .coupling_adjoint, .coupling_diffuse, .coupling_causal_forward => {
                try self.processCouplingBatch(operation);
                return;
            },
            else => {},
        }
        const count_before = self.vector_batch.count();
        try self.vector_batch.processBatch(operation);
        self.statistics.vectors_processed += count_before;
        self.cycle_count += 1;
    }

    /// Routes the RSF coupling batch operations. Every path validates the
    /// parameter bindings first, so an unbound or foreign-model tensor is
    /// rejected with a typed error instead of being executed.
    fn processCouplingBatch(self: *Self, operation: BatchOperation) !void {
        const rows = self.coupling_batch.count;
        if (rows == 0) {
            self.cycle_count += 1;
            return;
        }
        const scale = try self.allocator.alloc(f32, self.coupling_batch.dim);
        defer self.allocator.free(scale);
        const trans = try self.allocator.alloc(f32, self.coupling_batch.dim);
        defer self.allocator.free(trans);

        switch (operation) {
            .coupling_forward => |params| {
                _ = try self.coupling_batch.forward(params, scale, trans);
                self.statistics.coupling_ops += rows;
                self.statistics.latents_flowed += rows;
            },
            .coupling_inverse => |params| {
                _ = try self.coupling_batch.inverse(params, scale, trans);
                self.statistics.coupling_ops += rows;
                self.statistics.latents_flowed += rows;
            },
            .coupling_adjoint => |params| {
                try self.couplingAdjointBatch(params);
                self.statistics.coupling_ops += rows;
            },
            .coupling_diffuse => {
                try self.coupling_batch.diffuse();
                self.statistics.diffusion_rows += rows;
            },
            .coupling_causal_forward => |params| {
                var scratch = try CausalCouplingScratch.init(self.allocator, params.mask.?.seq_len, self.coupling_batch.dim);
                defer scratch.deinit();
                _ = try self.coupling_batch.causalForward(params, &scratch);
                self.statistics.coupling_ops += rows;
                self.statistics.latents_flowed += rows;
                self.statistics.causal_masks_built += 1;
            },
            else => unreachable,
        }
        self.cycle_count += 1;
    }

    /// Adjoint of the canonical coupling over the whole batch.
    ///
    /// `coupling_batch` holds the layer *inputs* `(x1, x2)` and
    /// `gradient_batch` holds the incoming output gradient `(dy1, dy2)`; on
    /// return `gradient_batch` holds `∂L/∂x` for the layer input and the four
    /// parameter-gradient channels have been accumulated into
    /// `self.parameterGradS` / `self.parameterGradT` (each `[dim, 2]`, laid out
    /// exactly like a layer's `.gradient` tensor so they can be handed straight
    /// to `RSF.accumulateLayerGradients`). No activation is stored anywhere:
    /// the forward state inside `couplingAdjointRow` is recomputed from the
    /// inputs, which is the same recomputation discipline the fused backward
    /// kernel uses.
    pub fn couplingAdjointBatch(self: *Self, params: CouplingParamsRef) !void {
        try params.validate();
        const dim = self.coupling_batch.dim;
        if (params.dim != dim) return core_types.RSFBindingError.RSFDimMismatch;
        if (self.gradient_batch.count != self.coupling_batch.count) return error.StateShapeMismatch;
        if (self.parameterGradS.len != dim * core_tensor.coupling_width) return error.StateShapeMismatch;
        const p = try params.params();
        var scratch = try core_tensor.InvertedFlowScratch.init(self.allocator, dim);
        defer scratch.deinit();

        for (0..self.coupling_batch.count) |b| {
            const activation = try self.coupling_batch.row(b);
            const gradient = try self.gradient_batch.row(b);
            _ = try core_tensor.couplingAdjointRow(
                p,
                activation[0..dim],
                activation[dim .. 2 * dim],
                gradient[0..dim],
                gradient[dim .. 2 * dim],
                gradient[0..dim],
                gradient[dim .. 2 * dim],
                self.parameterGradS,
                self.parameterGradT,
                1.0,
                0.0,
                &scratch,
            );
        }
    }

    /// Binds both coupling batches to a model and clears any previous rows.
    /// The parameter-gradient accumulators are (re)allocated zeroed at
    /// `[dim, 2]` each, matching a layer's `.gradient` tensor layout.
    pub fn bindCouplingBatch(self: *Self, model: *const RSF) !void {
        const dim = try model.dim();
        const binding = try model.latentBinding();
        self.coupling_batch.deinit();
        self.gradient_batch.deinit();
        self.coupling_batch = CouplingBatch.init(self.allocator, dim, binding);
        self.gradient_batch = CouplingBatch.init(self.allocator, dim, binding);
        if (self.parameterGradS.len != dim * core_tensor.coupling_width) {
            if (self.parameterGradS.len > 0) self.allocator.free(self.parameterGradS);
            if (self.parameterGradT.len > 0) self.allocator.free(self.parameterGradT);
            self.parameterGradS = try self.allocator.alloc(f32, dim * core_tensor.coupling_width);
            self.parameterGradT = try self.allocator.alloc(f32, dim * core_tensor.coupling_width);
        }
        @memset(self.parameterGradS, 0.0);
        @memset(self.parameterGradT, 0.0);
    }

    pub fn zeroParameterGradients(self: *Self) void {
        @memset(self.parameterGradS, 0.0);
        @memset(self.parameterGradT, 0.0);
    }

    pub fn addCouplingRow(self: *Self, row: []const f32) !usize {
        return try self.coupling_batch.addRow(row);
    }

    pub fn addGradientRow(self: *Self, row: []const f32) !usize {
        return try self.gradient_batch.addRow(row);
    }

    pub fn couplingRowCount(self: *const Self) usize {
        return self.coupling_batch.count;
    }

    /// Deterministically hashes a node's payload into a `2*dim` latent row
    /// scaled to `[-1, 1]`. FNV-1a over the bytes seeds a splitmix64 stream,
    /// so the same graph always produces the same latents on every run and on
    /// every host — no PRNG state, no allocation beyond the output.
    pub fn hashNodePayload(node_data: []const u8, dim: usize, out: []f32) !void {
        if (dim == 0) return error.ZeroDimension;
        if (out.len != dim * 2) return error.StateShapeMismatch;
        var hash: u64 = 0xcbf2_9ce4_8422_2325;
        for (node_data) |byte| {
            hash ^= byte;
            hash = hash *% 0x100_0000_01b3;
        }
        var state = hash;
        for (0..dim * 2) |i| {
            state +%= 0x9E37_79B9_7F4A_7C15;
            var z = state;
            z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
            z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
            z = z ^ (z >> 31);
            const unit = @as(f64, @floatFromInt(z >> 40)) / @as(f64, @floatFromInt(1 << 24));
            out[i] = @as(f32, @floatCast(unit * 2.0 - 1.0));
        }
    }

    /// Flows every node of a relational graph through `model`, replacing the
    /// NSIR topology embedding with a real RSF latent per node.
    ///
    /// Each node's payload is hashed deterministically into a one-row
    /// `RSFLatentState` (see `hashNodePayload`), flowed through the whole stack
    /// with `forwardLatentWithLogDet`, and stored with its measured per-row
    /// log-det. Edge weights are then set to the cosine of the endpoint
    /// latents through `SelfSimilarRelationalGraph.updateEdgeWeight` — the
    /// graph's own edge API, so the relational structure is re-weighted by
    /// measured latent geometry rather than by a synthetic value.
    pub fn computeGraphLatents(
        self: *Self,
        graph: *SelfSimilarRelationalGraph,
        model: *RSF,
        allocator: Allocator,
    ) !ArrayList(RSFLatentState) {
        const dim = try model.dim();
        var latents = ArrayList(RSFLatentState).init(allocator);
        errdefer {
            for (latents.items) |*l| l.deinit();
            latents.deinit();
        }

        var ids = try allocator.alloc([]const u8, graph.nodes.count());
        defer allocator.free(ids);
        var idx: usize = 0;
        var it = graph.nodes.keyIterator();
        while (it.next()) |key| {
            ids[idx] = key.*;
            idx += 1;
        }
        std.mem.sort([]const u8, ids, {}, struct {
            fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lessThan);

        const row = try allocator.alloc(f32, dim * 2);
        defer allocator.free(row);
        var state = try RSFLatentState.init(allocator, model, 1);
        defer state.deinit();
        const even = try state.evenView();
        const odd = try state.oddView();

        for (ids) |node_id| {
            const node = graph.getNodeConst(node_id) orelse continue;
            try hashNodePayload(node.data, dim, row);
            try even.copyRowFrom(0, row[0..dim]);
            try odd.copyRowFrom(0, row[dim .. 2 * dim]);
            state.log_det = 0.0;
            state.log_det += try model.forwardLatentWithLogDet(&state);
            const owned = try state.clone(allocator);
            try latents.append(owned);
            self.statistics.latents_flowed += 1;
            self.statistics.coupling_ops += try model.layerCount();
        }

        // Re-weight the edges by the measured cosine of the endpoint latents.
        for (0..ids.len) |a| {
            for (0..ids.len) |b| {
                if (a == b) continue;
                if (!graph.hasEdge(ids[a], ids[b])) continue;
                const cosine = try latentCosine(latents.items[a], latents.items[b]);
                _ = graph.updateEdgeWeight(ids[a], ids[b], @as(f64, cosine)) catch 0;
            }
        }

        self.statistics.graph_operations += 1;
        self.cycle_count += 1;
        return latents;
    }

    /// Applies `layers` coupling forwards to a single latent row, gated per
    /// channel by `mask`'s row bits: a set bit applies the coupling to that
    /// coordinate, a cleared bit leaves it untouched (per-channel bypass).
    ///
    /// The mask must carry `2*dim` columns for the state's dim. All bits set
    /// reduces exactly to the ordinary forward; no bits set is the identity.
    pub fn scatterFlowPropagate(
        self: *Self,
        state: *RSFLatentState,
        mask: *const BitmaskMatrix,
        row: usize,
        model: *const RSF,
        layers: usize,
    ) !void {
        const dim = try model.dim();
        if (mask.cols != dim * 2) return error.StateShapeMismatch;
        if (row >= mask.rows) return error.OutOfBounds;
        const total_layers = try model.layerCount();
        const depth = @min(layers, total_layers);
        if (depth == 0) return;

        const scale = try self.allocator.alloc(f32, dim);
        defer self.allocator.free(scale);
        const trans = try self.allocator.alloc(f32, dim);
        defer self.allocator.free(trans);
        const blocked = try self.allocator.alloc(f32, dim * 2);
        defer self.allocator.free(blocked);
        const s_params = try self.allocator.alloc(f32, dim * core_tensor.coupling_width);
        defer self.allocator.free(s_params);
        const t_params = try self.allocator.alloc(f32, dim * core_tensor.coupling_width);
        defer self.allocator.free(t_params);

        const even = try state.evenView();
        const odd = try state.oddView();

        var layer: usize = 0;
        while (layer < depth) : (layer += 1) {
            try model.readLayerWeights(layer, s_params, t_params);
            const params = try core_tensor.RSFCouplingParams.init(s_params, t_params, dim, core_tensor.rsf_default_clip_min, core_tensor.rsf_default_clip_max);

            // Gather the row, apply the coupling to every channel, then write
            // back only the channels whose mask bit is set.
            var d: usize = 0;
            while (d < dim) : (d += 1) {
                blocked[d] = try even.get(0, d);
                blocked[dim + d] = try odd.get(0, d);
            }
            const logdet = try core_tensor.couplingForwardRows(params, blocked, 1, scale, trans);
            state.log_det += @as(f32, @floatCast(logdet));

            var skip: usize = 0;
            while (skip < dim * 2) : (skip += 1) {
                if (!mask.get(row, skip)) continue;
                if (skip < dim) {
                    try even.set(0, skip, blocked[skip]);
                } else {
                    try odd.set(0, skip - dim, blocked[skip]);
                }
            }
            self.statistics.coupling_ops += 1;
        }
        self.statistics.latents_flowed += 1;
        self.cycle_count += depth;
    }

    /// Builds a `[nodes, 2*dim]` bitmask of the latent channels whose
    /// magnitude exceeds `threshold` — a measured sparsity signal for the
    /// scatter-flow scheduler, not an estimate.
    pub fn latentChannelMask(
        self: *Self,
        latents: []RSFLatentState,
        threshold: f32,
        allocator: Allocator,
    ) !BitmaskMatrix {
        if (latents.len == 0) return error.ZeroDimension;
        const dim = latents[0].binding.dim;
        var matrix = try BitmaskMatrix.init(allocator, latents.len, dim * 2);
        errdefer matrix.deinit();
        for (latents, 0..) |*latent, row| {
            if (latent.binding.dim != dim) return error.StateShapeMismatch;
            const even = try latent.evenView();
            const odd = try latent.oddView();
            for (0..dim) |d| {
                if (@abs(try even.get(0, d)) > threshold) matrix.set(row, d);
                if (@abs(try odd.get(0, d)) > threshold) matrix.set(row, dim + d);
            }
        }
        self.statistics.bitmask_operations += 1;
        self.cycle_count += 1;
        return matrix;
    }

    /// Flows a latent state through `model`, measuring the same statistics the
    /// other entry points do. Convenience wrapper used by the R-GPU fabric and
    /// by the cross-module invariant suite.
    pub fn flowLatent(self: *Self, model: *RSF, state: *RSFLatentState) !void {
        state.log_det += try model.forwardLatentWithLogDet(state);
        self.statistics.latents_flowed += 1;
        self.statistics.coupling_ops += try model.layerCount();
        self.cycle_count += 1;
    }

    pub fn batchMatmul(self: *Self, matrices_a: []const Matrix4x4, matrices_b: []const Matrix4x4) !ArrayList(Matrix4x4) {
        var results = ArrayList(Matrix4x4).init(self.allocator);
        errdefer results.deinit();
        const count_val = @min(matrices_a.len, matrices_b.len);
        var i: usize = 0; while (i < count_val) : (i += 1) {
            const result = self.matrix_ops.matmul4x4Simd(matrices_a[i], matrices_b[i]);
            try results.append(result);
            self.statistics.matrix_operations += 1;
        }
        self.cycle_count += count_val;
        return results;
    }

    pub fn computeGraphEmbeddings(self: *Self, graph: *SelfSimilarRelationalGraph) !ArrayList(F64x4) {
        const embeddings = try self.relational_ops.vectorizeGraph(graph);
        self.relational_ops.normalizeVectors(embeddings.items);
        self.statistics.graph_operations += 1;
        self.cycle_count += 1;
        return embeddings;
    }

    pub fn quantumVectorOps(self: *Self, vectors: []F64x4, theta: f64, phi: f64) void {
        for (vectors) |*vec| {
            vec.* = self.relational_ops.applyQuantumRotation(vec.*, theta, phi);
        }
        self.statistics.vectors_processed += vectors.len;
        self.cycle_count += 1;
    }

    pub fn addF32x4(self: *Self, vec: F32x4) !usize {
        const idx = try self.vector_batch.addF32x4(vec);
        self.statistics.memory_allocated += VectorType.f32x4.totalSize();
        return idx;
    }

    pub fn addF64x4(self: *Self, vec: F64x4) !usize {
        const idx = try self.vector_batch.addF64x4(vec);
        self.statistics.memory_allocated += VectorType.f64x4.totalSize();
        return idx;
    }

    pub fn computeSimilarityMatrix(self: *Self, embeddings: []const F64x4) !ArrayList(ArrayList(f64)) {
        var similarity_matrix = ArrayList(ArrayList(f64)).init(self.allocator);
        errdefer {
            for (similarity_matrix.items) |*row| {
                row.deinit();
            }
            similarity_matrix.deinit();
        }
        var magnitudes = ArrayList(f64).init(self.allocator);
        defer magnitudes.deinit();
        for (embeddings) |emb| {
            try magnitudes.append(emb.magnitude());
        }
        var i: usize = 0; while (i < embeddings.len) : (i += 1) {
            var row = ArrayList(f64).init(self.allocator);
            errdefer row.deinit();
            const mag_i = magnitudes.items[i];
            var j: usize = 0; while (j < embeddings.len) : (j += 1) {
                const dot = embeddings[i].dot(embeddings[j]);
                const mag_j = magnitudes.items[j];
                const denom = mag_i * mag_j;
                const similarity = if (denom > 1e-10 and !std.math.isNan(denom))
                    dot / denom
                else
                    0;
                try row.append(similarity);
            }
            try similarity_matrix.append(row);
        }
        self.statistics.operations_completed += 1;
        self.cycle_count += 1;
        return similarity_matrix;
    }

    pub fn powerIteration(self: *Self, m: Matrix4x4, iterations: usize) F32x4 {
        var v = F32x4.initFromArray(.{ 1, 0, 0, 0 }).normalize();
        var prev_v = v;
        var iter_idx: usize = 0; while (iter_idx < iterations) : (iter_idx += 1) {
            var result = F32x4.init(0);
            var i: usize = 0; while (i < 4) : (i += 1) {
                const row_vec = m.row(i);
                const dot = row_vec.dot(v);
                result.set(i, dot);
            }
            v = result.normalize();
            const diff = v.sub(prev_v);
            if (diff.magnitude() < 1e-10) break;
            prev_v = v;
        }
        self.statistics.operations_completed += 1;
        return v;
    }

    pub fn getStatistics(self: *const Self) VPUStatistics {
        return self.statistics.clone();
    }

    pub fn reset(self: *Self) void {
        self.statistics.reset();
        self.memory_pool.reset();
        self.vector_batch.clear();
        self.vector_cache.clear();
        self.cycle_count = 0;
        self.instruction_pointer = 0;
    }

    pub fn getCycleCount(self: *const Self) usize {
        return self.cycle_count;
    }

    pub fn getMemoryUsage(self: *const Self) usize {
        return self.memory_pool.getAllocatedSize();
    }

    pub fn allocSimdAligned(self: *Self, size: usize) ?[]align(32) u8 {
        const result = self.memory_pool.alloc(size);
        if (result) |ptr| {
            self.statistics.memory_allocated += ptr.len;
        }
        return result;
    }

    pub fn freeSimdAligned(self: *Self, ptr: []align(32) u8) void {
        if (self.memory_pool.free(ptr)) {
            self.statistics.memory_freed += ptr.len;
        }
    }

    pub fn buildAdjacencyBitmask(self: *Self, graph: *SelfSimilarRelationalGraph, node_ids: []const []const u8) !BitmaskMatrix {
        const matrix = try BitmaskMatrix.initFromGraph(self.allocator, graph, node_ids);
        self.statistics.bitmask_operations += 1;
        self.statistics.memory_allocated += matrix.totalBytes();
        self.statistics.graph_operations += 1;
        self.cycle_count += 1;
        return matrix;
    }

    pub fn propagateBitmaskSignal(self: *Self, matrix: *const BitmaskMatrix, signal: []const f32, decay: f32, out: []f32) !void {
        try matrix.signalPropagate(signal, decay, out);
        self.statistics.bitmask_operations += 1;
        self.statistics.bitmask_popcount_lookups += matrix.rows * matrix.words_per_row;
        self.cycle_count += matrix.rows;
    }

    pub fn propagateBitmaskSignalBitPlane(self: *Self, matrix: *const BitmaskMatrix, signal: []const f32, decay: f32, out: []f32) !void {
        try matrix.signalPropagateBitPlane(signal, decay, out);
        self.statistics.bitmask_operations += 1;
        self.statistics.bitmask_popcount_lookups += matrix.rows * matrix.words_per_row;
        self.cycle_count += matrix.rows;
    }

    pub fn couplingForwardLanes8(self: *Self, lanes: *F32Coupling8, params: CouplingParamLanes(8)) @Vector(8, f32) {
        const clipped = couplingForwardLanes(8, lanes, params);
        self.statistics.coupling_ops += 1;
        self.statistics.simd_instructions_used += 1;
        return clipped;
    }

    pub fn couplingInverseLanes8(self: *Self, lanes: *F32Coupling8, params: CouplingParamLanes(8)) @Vector(8, f32) {
        const clipped = couplingInverseLanes(8, lanes, params);
        self.statistics.coupling_ops += 1;
        self.statistics.simd_instructions_used += 1;
        return clipped;
    }

    pub fn couplingForwardRows(self: *Self, params: core_tensor.RSFCouplingParams, rows: []f32, batch: usize, scale: []f32, trans: []f32) !f64 {
        const logdet = try core_tensor.couplingForwardRows(params, rows, batch, scale, trans);
        self.statistics.coupling_ops += batch;
        self.statistics.latents_flowed += batch;
        return logdet;
    }

    pub fn couplingInverseRows(self: *Self, params: core_tensor.RSFCouplingParams, rows: []f32, batch: usize, scale: []f32, trans: []f32) !f64 {
        const logdet = try core_tensor.couplingInverseRows(params, rows, batch, scale, trans);
        self.statistics.coupling_ops += batch;
        self.statistics.latents_flowed += batch;
        return logdet;
    }

    pub fn diffuseRows(self: *Self, rows: []f32, count: usize) !void {
        if (count == 0 or rows.len != count * (rows.len / count)) return error.ZeroDimension;
        const row_len = rows.len / count;
        const layout = core_types.rsfDiffusionLayout(row_len) orelse return error.ZeroDimension;
        if (!core_tensor.diffusionLayoutIsApplicable(row_len, layout)) return error.StateShapeMismatch;
        try core_tensor.globalDiffuseRowsStack(rows, count, layout);
        self.statistics.diffusion_rows += count;
        self.statistics.simd_instructions_used += count * layout.stages;
    }

    pub fn buildCausalMaskFromSequence(self: *Self, allocator: Allocator, seq_len: usize) !core_types.RSFSequenceMask {
        const mask = try causalMaskFromSequence(allocator, seq_len);
        self.statistics.causal_masks_built += 1;
        return mask;
    }

    pub fn buildRelationalCausalMask(self: *Self, allocator: Allocator, graph: *SelfSimilarRelationalGraph, node_order: []const []const u8) !core_types.RSFSequenceMask {
        const mask = try relationalCausalMask(allocator, graph, node_order);
        self.statistics.causal_masks_built += 1;
        return mask;
    }

    pub fn booleanPropagateBitmask(self: *Self, matrix: *const BitmaskMatrix, state: []const u64, out_state: []u64) !void {
        try matrix.booleanPropagate(state, out_state);
        self.statistics.bitmask_operations += 1;
        self.statistics.bitmask_popcount_lookups += matrix.cols * matrix.words_per_row;
        self.cycle_count += matrix.cols;
    }

    pub fn bitmaskPredecessorCounts(self: *Self, matrix: *const BitmaskMatrix, state: []const u64, counts: []u32) !void {
        try matrix.predecessorPopCounts(state, counts);
        self.statistics.bitmask_operations += 1;
        self.statistics.bitmask_popcount_lookups += matrix.cols * matrix.words_per_row;
        self.cycle_count += matrix.cols;
    }

    pub fn bitmaskRowIntersection(self: *Self, matrix: *const BitmaskMatrix, row: usize, state: []const u64) u32 {
        const hits = matrix.andPopCountRow(row, state);
        self.statistics.bitmask_popcount_lookups += matrix.words_per_row;
        self.cycle_count += 1;
        return hits;
    }
};

pub const LNSValue = struct {
    mantissa: f64,
    exponent: f64,
    sign: bool,

    const Self = @This();

    pub fn zero() Self {
        return Self{
            .mantissa = -std.math.inf(f64),
            .exponent = 1.0,
            .sign = true,
        };
    }

    pub fn fromFloat(value: f64) Self {
        if (value == 0.0 or value == -0.0) {
            return Self.zero();
        }
        const sign = value >= 0.0;
        const abs_val = if (value >= 0) value else -value;
        return Self{
            .mantissa = @log(abs_val),
            .exponent = 1.0,
            .sign = sign,
        };
    }

    pub fn toFloat(self: Self) f64 {
        if (std.math.isInf(self.mantissa) and self.mantissa < 0.0) {
            return 0.0;
        }
        const magnitude = @exp(self.mantissa * self.exponent);
        return if (self.sign) magnitude else -magnitude;
    }

    pub fn add(self: Self, other: Self) Self {
        const f1 = self.toFloat();
        const f2 = other.toFloat();
        return Self.fromFloat(f1 + f2);
    }

    pub fn mul(self: Self, other: Self) Self {
        if ((std.math.isInf(self.mantissa) and self.mantissa < 0) or
            (std.math.isInf(other.mantissa) and other.mantissa < 0))
        {
            return Self.zero();
        }
        return Self{
            .mantissa = self.mantissa + other.mantissa,
            .exponent = 1.0,
            .sign = self.sign == other.sign,
        };
    }

    pub fn divChecked(self: Self, other: Self) ?Self {
        if (std.math.isInf(other.mantissa) and other.mantissa < 0) {
            return null;
        }
        return Self{
            .mantissa = self.mantissa - other.mantissa,
            .exponent = 1.0,
            .sign = self.sign == other.sign,
        };
    }

    pub fn div(self: Self, other: Self) Self {
        if (std.math.isInf(other.mantissa) and other.mantissa < 0) {
            return Self{
                .mantissa = std.math.inf(f64),
                .exponent = 1.0,
                .sign = self.sign == other.sign,
            };
        }
        return Self{
            .mantissa = self.mantissa - other.mantissa,
            .exponent = 1.0,
            .sign = self.sign == other.sign,
        };
    }

    pub fn isZero(self: Self) bool {
        return std.math.isInf(self.mantissa) and self.mantissa < 0;
    }

    pub fn abs(self: Self) Self {
        return Self{
            .mantissa = self.mantissa,
            .exponent = self.exponent,
            .sign = true,
        };
    }

    pub fn negate(self: Self) Self {
        return Self{
            .mantissa = self.mantissa,
            .exponent = self.exponent,
            .sign = !self.sign,
        };
    }
};

pub const LNSInstruction = union(enum) {
    rsf_scatter: struct { src: usize, dst: usize, perm_indices: usize },
    rsf_affine_couple: struct { src: usize, dst: usize, s_weight: usize, t_weight: usize },
    tensor_load: struct { addr: usize, dst: usize },
    tensor_store: struct { src: usize, addr: usize },
    lns_add: struct { src1: usize, src2: usize, dst: usize },
    lns_mul: struct { src1: usize, src2: usize, dst: usize },
    graph_transform: struct { node_id: usize, transform_type: usize },
    jump: struct { offset: isize },
    conditional_jump: struct { condition_reg: usize, offset: isize },
    halt: void,
};

pub fn CouplingLanes(comptime N: usize) type {
    return struct {
        even: @Vector(N, f32),
        odd: @Vector(N, f32),
    };
}

pub const F32Coupling8 = CouplingLanes(8);
pub const F32Coupling16 = CouplingLanes(16);

pub fn couplingLaneWidth() usize {
    if (comptime builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx512f)) return 16;
    return 8;
}

pub fn CouplingParamLanes(comptime N: usize) type {
    return struct {
        w_s: @Vector(N, f32),
        b_s: @Vector(N, f32),
        w_t: @Vector(N, f32),
        b_t: @Vector(N, f32),
        clip_min: f32,
        clip_max: f32,
    };
}

pub fn couplingParamLanes(comptime N: usize, params: core_tensor.RSFCouplingParams, offset: usize) CouplingParamLanes(N) {
    var ws: [N]f32 = undefined;
    var bs: [N]f32 = undefined;
    var wt: [N]f32 = undefined;
    var bt: [N]f32 = undefined;
    for (0..N) |k| {
        const d = offset + k;
        ws[k] = params.scaleWeight(d);
        bs[k] = params.scaleBias(d);
        wt[k] = params.translationWeight(d);
        bt[k] = params.translationBias(d);
    }
    return .{
        .w_s = @as(@Vector(N, f32), ws),
        .b_s = @as(@Vector(N, f32), bs),
        .w_t = @as(@Vector(N, f32), wt),
        .b_t = @as(@Vector(N, f32), bt),
        .clip_min = params.clip_min,
        .clip_max = params.clip_max,
    };
}

pub fn couplingForwardLanes(comptime N: usize, lanes: *CouplingLanes(N), params: CouplingParamLanes(N)) @Vector(N, f32) {
    const lo: @Vector(N, f32) = @splat(params.clip_min);
    const hi: @Vector(N, f32) = @splat(params.clip_max);
    const raw = params.w_s * lanes.odd + params.b_s;
    const clipped = @min(@max(raw, lo), hi);
    lanes.even = lanes.even * @exp(clipped);
    lanes.odd = lanes.odd + params.w_t * lanes.even + params.b_t;
    return clipped;
}

pub fn couplingInverseLanes(comptime N: usize, lanes: *CouplingLanes(N), params: CouplingParamLanes(N)) @Vector(N, f32) {
    const lo: @Vector(N, f32) = @splat(params.clip_min);
    const hi: @Vector(N, f32) = @splat(params.clip_max);
    lanes.odd = lanes.odd - (params.w_t * lanes.even + params.b_t);
    const raw = params.w_s * lanes.odd + params.b_s;
    const clipped = @min(@max(raw, lo), hi);
    lanes.even = lanes.even / @exp(clipped);
    return clipped;
}

pub fn CouplingAdjointLanes(comptime N: usize) type {
    return struct {
        dx_even: @Vector(N, f32),
        dx_odd: @Vector(N, f32),
        ds_weight: @Vector(N, f32),
        ds_bias: @Vector(N, f32),
        dt_weight: @Vector(N, f32),
        dt_bias: @Vector(N, f32),
        clipped: @Vector(N, f32),
    };
}

pub fn couplingBackwardLanes(
    comptime N: usize,
    odd_in: @Vector(N, f32),
    scaled_even: @Vector(N, f32),
    g_even: @Vector(N, f32),
    g_odd: @Vector(N, f32),
    volume_term: f32,
    params: CouplingParamLanes(N),
) CouplingAdjointLanes(N) {
    const lo: @Vector(N, f32) = @splat(params.clip_min);
    const hi: @Vector(N, f32) = @splat(params.clip_max);
    const zero: @Vector(N, f32) = @splat(0.0);
    const volume: @Vector(N, f32) = @splat(volume_term);
    const raw = params.w_s * odd_in + params.b_s;
    const clipped = @min(@max(raw, lo), hi);
    const true_lanes: @Vector(N, bool) = @splat(true);
    const saturated = @select(bool, raw < lo, true_lanes, raw > hi);
    const exp_scale = @exp(clipped);
    const mixed = g_even + params.w_t * g_odd;
    const ds = @select(f32, saturated, zero, scaled_even * mixed + volume);
    return .{
        .dx_even = exp_scale * mixed,
        .dx_odd = g_odd + params.w_s * ds,
        .ds_weight = ds * odd_in,
        .ds_bias = ds,
        .dt_weight = g_odd * scaled_even,
        .dt_bias = g_odd,
        .clipped = clipped,
    };
}

pub fn couplingHalfToVector(comptime N: usize, half: []const f32) @Vector(N, f32) {
    var out: [N]f32 = undefined;
    if (half.len < N) {
        @memset(out[0..], 0.0);
        return @as(@Vector(N, f32), out);
    }
    @memcpy(out[0..], half[0..N]);
    return @as(@Vector(N, f32), out);
}

pub fn couplingLanesToRow(comptime N: usize, lanes: CouplingLanes(N), row: []f32) void {
    if (row.len < 2 * N) return;
    @memcpy(row[0..N], @as([N]f32, lanes.even)[0..]);
    @memcpy(row[N .. 2 * N], @as([N]f32, lanes.odd)[0..]);
}

pub fn couplingRowToLanes(comptime N: usize, row: []const f32) CouplingLanes(N) {
    if (row.len < 2 * N) return .{ .even = @splat(0.0), .odd = @splat(0.0) };
    var even: [N]f32 = undefined;
    var odd: [N]f32 = undefined;
    @memcpy(even[0..], row[0..N]);
    @memcpy(odd[0..], row[N .. 2 * N]);
    return .{ .even = @as(@Vector(N, f32), even), .odd = @as(@Vector(N, f32), odd) };
}

pub fn walshHadamardInPlace(block: []f32) !void {
    try core_tensor.hadamardBlockInPlace(block);
}

pub fn diffuseLanesRow(row: []f32) !void {
    const layout = core_types.rsfDiffusionLayout(row.len) orelse return error.ZeroDimension;
    if (!core_tensor.diffusionLayoutIsApplicable(row.len, layout)) return error.StateShapeMismatch;
    try core_tensor.globalDiffuseRowStack(row, layout);
}

pub fn diffuseLanesBlock(allocator: Allocator, rows: []f32, count: usize) !void {
    if (count == 0 or rows.len == 0) return error.ZeroDimension;
    const row_len = rows.len / count;
    if (row_len * count != rows.len) return error.StateShapeMismatch;
    const layout = core_types.rsfDiffusionLayout(row_len) orelse return error.ZeroDimension;
    if (!core_tensor.diffusionLayoutIsApplicable(row_len, layout)) return error.StateShapeMismatch;
    try core_tensor.globalDiffuseRowsStack(rows, count, layout);
    _ = allocator;
}

pub fn causalMaskFromSequence(allocator: Allocator, seq_len: usize) !core_types.RSFSequenceMask {
    return core_types.RSFSequenceMask.initCausal(allocator, seq_len);
}

pub fn relationalCausalMask(allocator: Allocator, graph: *SelfSimilarRelationalGraph, node_order: []const []const u8) !core_types.RSFSequenceMask {
    const seq_len = node_order.len;
    var mask = try core_types.RSFSequenceMask.initZero(allocator, seq_len);
    errdefer mask.deinit();
    if (seq_len == 0) return mask;
    const adjacency = try graph.exportAdjacencyBitmask(node_order, allocator);
    defer allocator.free(adjacency);
    const words = nsir_core.bitmaskWordCount(seq_len);
    var i: usize = 0;
    while (i < seq_len) : (i += 1) {
        var j: usize = 0;
        while (j < i) : (j += 1) {
            const forward = (adjacency[i * words + (j >> 6)] >> @as(u6, @intCast(j & 63))) & 1;
            const backward = (adjacency[j * words + (i >> 6)] >> @as(u6, @intCast(i & 63))) & 1;
            if (forward == 1 or backward == 1) try mask.set(i, j);
        }
    }
    return mask;
}

pub fn causalMaskDensity(mask: *const core_types.RSFSequenceMask) f32 {
    return mask.density();
}

pub fn causalMaskIsRelational(mask: *const core_types.RSFSequenceMask) bool {
    for (0..mask.seq_len) |i| {
        for (i..mask.seq_len) |j| {
            if (mask.get(i, j)) return false;
        }
    }
    return true;
}
