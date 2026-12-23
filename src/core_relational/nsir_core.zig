const std = @import("std");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const StringHashMap = std.StringHashMap;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Complex = std.math.Complex;
const Mutex = std.Thread.Mutex;
const core_tensor = @import("../core/tensor.zig");
const core_memory = @import("../core/memory.zig");

pub const EdgeQuality = enum(u8) {
    superposition = 0,
    entangled = 1,
    coherent = 2,
    collapsed = 3,
    fractal = 4,

    pub fn toString(self: EdgeQuality) []const u8 {
        return switch (self) {
            .superposition => "superposition",
            .entangled => "entangled",
            .coherent => "coherent",
            .collapsed => "collapsed",
            .fractal => "fractal",
        };
    }

    pub fn fromString(s: []const u8) ?EdgeQuality {
        if (std.mem.eql(u8, s, "superposition")) return .superposition;
        if (std.mem.eql(u8, s, "entangled")) return .entangled;
        if (std.mem.eql(u8, s, "coherent")) return .coherent;
        if (std.mem.eql(u8, s, "collapsed")) return .collapsed;
        if (std.mem.eql(u8, s, "fractal")) return .fractal;
        return null;
    }
};

fn dupeBytes(allocator: Allocator, b: []const u8) ![]u8 {
    return try allocator.dupe(u8, b);
}

fn freeMapStringBytes(map: *StringHashMap([]u8), allocator: Allocator) void {
    var it = map.iterator();
    while (it.next()) |e| {
        allocator.free(e.key_ptr.*);
        allocator.free(e.value_ptr.*);
    }
    map.deinit();
}

fn deinitNodeMap(map: *StringHashMap(Node), allocator: Allocator) void {
    var it = map.iterator();
    while (it.next()) |e| {
        allocator.free(e.key_ptr.*);
        e.value_ptr.deinit();
    }
    map.deinit();
}

fn clearNodeMapRetainingCapacity(map: *StringHashMap(Node), allocator: Allocator) void {
    var it = map.iterator();
    while (it.next()) |e| {
        allocator.free(e.key_ptr.*);
        e.value_ptr.deinit();
    }
    map.clearRetainingCapacity();
}

fn putOwnedStringBytes(map: *StringHashMap([]u8), allocator: Allocator, key: []const u8, value: []const u8) !void {
    if (map.fetchRemove(key)) |removed| {
        allocator.free(removed.key);
        allocator.free(removed.value);
    }
    const k = try allocator.dupe(u8, key);
    const v = allocator.dupe(u8, value) catch |err| {
        allocator.free(k);
        return err;
    };
    map.put(k, v) catch |err| {
        allocator.free(k);
        allocator.free(v);
        return err;
    };
}

pub const Qubit = struct {
    a: Complex(f64),
    b: Complex(f64),

    pub fn init(a: Complex(f64), b: Complex(f64)) Qubit {
        var q = Qubit{ .a = a, .b = b };
        q.normalizeInPlace();
        return q;
    }

    pub fn initBasis0() Qubit {
        return Qubit{ .a = Complex(f64).init(1.0, 0.0), .b = Complex(f64).init(0.0, 0.0) };
    }

    pub fn initBasis1() Qubit {
        return Qubit{ .a = Complex(f64).init(0.0, 0.0), .b = Complex(f64).init(1.0, 0.0) };
    }

    pub fn normSquared(self: Qubit) f64 {
        return (self.a.re * self.a.re + self.a.im * self.a.im) + (self.b.re * self.b.re + self.b.im * self.b.im);
    }

    pub fn normalizeInPlace(self: *Qubit) void {
        const ns = self.normSquared();
        if (std.math.isNan(ns) or !(ns > 0.0) or std.math.isInf(ns)) {
            self.* = Qubit.initBasis0();
            return;
        }
        const inv = 1.0 / std.math.sqrt(ns);
        const s = Complex(f64).init(inv, 0.0);
        self.a = self.a.mul(s);
        self.b = self.b.mul(s);
    }

    pub fn prob0(self: Qubit) f64 {
        var q = self;
        q.normalizeInPlace();
        return std.math.clamp(q.a.re * q.a.re + q.a.im * q.a.im, 0.0, 1.0);
    }

    pub fn prob1(self: Qubit) f64 {
        var q = self;
        q.normalizeInPlace();
        return std.math.clamp(q.b.re * q.b.re + q.b.im * q.b.im, 0.0, 1.0);
    }
};

pub const Node = struct {
    id: []u8,
    data: []u8,
    qubit: Qubit,
    phase: f64,
    coherence: f64,
    metadata: StringHashMap([]u8),
    allocator: Allocator,

    pub fn init(allocator: Allocator, id: []const u8, data: []const u8, qubit: Qubit, phase: f64) !Node {
        const dup_id = try dupeBytes(allocator, id);
        errdefer allocator.free(dup_id);
        const dup_data = try dupeBytes(allocator, data);
        errdefer allocator.free(dup_data);
        return Node{
            .id = dup_id,
            .data = dup_data,
            .qubit = qubit,
            .phase = phase,
            .coherence = 1.0,
            .metadata = StringHashMap([]u8).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn initWithComplex(allocator: Allocator, id: []const u8, data: []const u8, amplitude: Complex(f64), phase: f64) !Node {
        const qubit = Qubit.init(amplitude, Complex(f64).init(0.0, 0.0));
        return Node.init(allocator, id, data, qubit, phase);
    }

    pub fn magnitude(self: Node) f64 {
        return @sqrt(self.qubit.normSquared());
    }

    pub fn quantumState(self: Node) Complex(f64) {
        return self.qubit.a;
    }

    pub fn deinit(self: *Node) void {
        self.allocator.free(self.id);
        self.allocator.free(self.data);
        freeMapStringBytes(&self.metadata, self.allocator);
    }

    pub fn clone(self: *const Node, allocator: Allocator) !Node {
        const dup_id = try dupeBytes(allocator, self.id);
        errdefer allocator.free(dup_id);

        const dup_data = try dupeBytes(allocator, self.data);
        errdefer allocator.free(dup_data);

        var meta = StringHashMap([]u8).init(allocator);
        errdefer freeMapStringBytes(&meta, allocator);

        var it = self.metadata.iterator();
        while (it.next()) |e| {
            const k = try dupeBytes(allocator, e.key_ptr.*);
            const v = dupeBytes(allocator, e.value_ptr.*) catch |err| {
                allocator.free(k);
                return err;
            };
            meta.put(k, v) catch |err| {
                allocator.free(k);
                allocator.free(v);
                return err;
            };
        }

        return Node{
            .id = dup_id,
            .data = dup_data,
            .qubit = self.qubit,
            .phase = self.phase,
            .coherence = self.coherence,
            .metadata = meta,
            .allocator = allocator,
        };
    }

    pub fn setMetadata(self: *Node, key: []const u8, value: []const u8) !void {
        try putOwnedStringBytes(&self.metadata, self.allocator, key, value);
    }

    pub fn getMetadata(self: *const Node, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }
};

pub const Edge = struct {
    source: []const u8,
    target: []const u8,
    quality: EdgeQuality,
    weight: f64,
    quantum_correlation: Complex(f64),
    fractal_dimension: f64,
    metadata: StringHashMap([]u8),
    allocator: Allocator,
    owns_source: bool,
    owns_target: bool,

    pub fn init(
        allocator: Allocator,
        source: []const u8,
        target: []const u8,
        quality: EdgeQuality,
        weight: f64,
        quantum_correlation: Complex(f64),
        fractal_dimension: f64,
    ) !Edge {
        const dup_source = try allocator.dupe(u8, source);
        errdefer allocator.free(dup_source);
        const dup_target = try allocator.dupe(u8, target);
        errdefer allocator.free(dup_target);
        return Edge{
            .source = dup_source,
            .target = dup_target,
            .quality = quality,
            .weight = weight,
            .quantum_correlation = quantum_correlation,
            .fractal_dimension = fractal_dimension,
            .metadata = StringHashMap([]u8).init(allocator),
            .allocator = allocator,
            .owns_source = true,
            .owns_target = true,
        };
    }

    pub fn initBorrowed(
        allocator: Allocator,
        source: []const u8,
        target: []const u8,
        quality: EdgeQuality,
        weight: f64,
        quantum_correlation: Complex(f64),
        fractal_dimension: f64,
    ) Edge {
        return Edge{
            .source = source,
            .target = target,
            .quality = quality,
            .weight = weight,
            .quantum_correlation = quantum_correlation,
            .fractal_dimension = fractal_dimension,
            .metadata = StringHashMap([]u8).init(allocator),
            .allocator = allocator,
            .owns_source = false,
            .owns_target = false,
        };
    }

    pub fn deinit(self: *Edge) void {
        if (self.owns_source) {
            self.allocator.free(@as([]u8, @constCast(self.source)));
        }
        if (self.owns_target) {
            self.allocator.free(@as([]u8, @constCast(self.target)));
        }
        freeMapStringBytes(&self.metadata, self.allocator);
    }

    pub fn clone(self: *const Edge, allocator: Allocator) !Edge {
        const dup_source = try dupeBytes(allocator, self.source);
        errdefer allocator.free(dup_source);
        const dup_target = try dupeBytes(allocator, self.target);
        errdefer allocator.free(dup_target);

        var e = Edge{
            .source = dup_source,
            .target = dup_target,
            .quality = self.quality,
            .weight = self.weight,
            .quantum_correlation = self.quantum_correlation,
            .fractal_dimension = self.fractal_dimension,
            .metadata = StringHashMap([]u8).init(allocator),
            .allocator = allocator,
            .owns_source = true,
            .owns_target = true,
        };
        errdefer freeMapStringBytes(&e.metadata, allocator);

        var it = self.metadata.iterator();
        while (it.next()) |entry| {
            const k = try dupeBytes(allocator, entry.key_ptr.*);
            const v = dupeBytes(allocator, entry.value_ptr.*) catch |err| {
                allocator.free(k);
                return err;
            };
            e.metadata.put(k, v) catch |err| {
                allocator.free(k);
                allocator.free(v);
                return err;
            };
        }

        return e;
    }

    pub fn setSource(self: *Edge, source: []const u8) !void {
        const dup = try self.allocator.dupe(u8, source);
        if (self.owns_source) {
            self.allocator.free(@as([]u8, @constCast(self.source)));
            self.owns_source = false;
        }
        self.source = dup;
        self.owns_source = true;
    }

    pub fn setTarget(self: *Edge, target: []const u8) !void {
        const dup = try self.allocator.dupe(u8, target);
        if (self.owns_target) {
            self.allocator.free(@as([]u8, @constCast(self.target)));
            self.owns_target = false;
        }
        self.target = dup;
        self.owns_target = true;
    }

    pub fn setMetadata(self: *Edge, key: []const u8, value: []const u8) !void {
        try putOwnedStringBytes(&self.metadata, self.allocator, key, value);
    }

    pub fn getMetadata(self: *const Edge, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }

    pub fn correlationMagnitude(self: *const Edge) f64 {
        const qc = self.quantum_correlation;
        return @sqrt(qc.re * qc.re + qc.im * qc.im);
    }
};

pub const EdgeKey = struct {
    source: []const u8,
    target: []const u8,
};

fn hashSlice(h: *std.hash.Wyhash, s: []const u8) void {
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @as(u64, @intCast(s.len)), .little);
    h.update(&len_buf);
    h.update(s);
}

pub const EdgeKeyContext = struct {
    pub fn hash(_: @This(), k: EdgeKey) u64 {
        var h = std.hash.Wyhash.init(0);
        hashSlice(&h, k.source);
        hashSlice(&h, k.target);
        return h.final();
    }

    pub fn eql(_: @This(), a: EdgeKey, b: EdgeKey) bool {
        return std.mem.eql(u8, a.source, b.source) and std.mem.eql(u8, a.target, b.target);
    }
};

pub const PairKey = struct {
    a: []const u8,
    b: []const u8,
};

pub const PairKeyContext = struct {
    pub fn hash(_: @This(), k: PairKey) u64 {
        var h = std.hash.Wyhash.init(1);
        hashSlice(&h, k.a);
        hashSlice(&h, k.b);
        return h.final();
    }

    pub fn eql(_: @This(), x: PairKey, y: PairKey) bool {
        return std.mem.eql(u8, x.a, y.a) and std.mem.eql(u8, x.b, y.b);
    }
};

pub const TwoQubit = struct {
    amps: [4]Complex(f64),

    pub fn initBellPhiPlus() TwoQubit {
        const inv_sqrt2 = 1.0 / std.math.sqrt(2.0);
        return TwoQubit{
            .amps = .{
                Complex(f64).init(inv_sqrt2, 0.0),
                Complex(f64).init(0.0, 0.0),
                Complex(f64).init(0.0, 0.0),
                Complex(f64).init(inv_sqrt2, 0.0),
            },
        };
    }

    pub fn normalizeInPlace(self: *TwoQubit) void {
        var ns: f64 = 0.0;
        for (self.amps) |amp| {
            ns += amp.re * amp.re + amp.im * amp.im;
        }
        if (std.math.isNan(ns) or !(ns > 0.0) or std.math.isInf(ns)) {
            self.* = TwoQubit.initBellPhiPlus();
            return;
        }
        const inv = 1.0 / std.math.sqrt(ns);
        const s = Complex(f64).init(inv, 0.0);
        for (&self.amps) |*amp| {
            amp.* = amp.mul(s);
        }
    }
};

pub const Gate = *const fn (q: Qubit) Qubit;

pub fn hadamardGate(q: Qubit) Qubit {
    const inv_sqrt2 = 1.0 / std.math.sqrt(2.0);
    const s = Complex(f64).init(inv_sqrt2, 0.0);
    const a = q.a.add(q.b).mul(s);
    const b = q.a.sub(q.b).mul(s);
    return Qubit.init(a, b);
}

pub fn pauliXGate(q: Qubit) Qubit {
    return Qubit.init(q.b, q.a);
}

pub fn pauliYGate(q: Qubit) Qubit {
    const i = Complex(f64).init(0.0, 1.0);
    const minus_i = Complex(f64).init(0.0, -1.0);
    return Qubit.init(minus_i.mul(q.b), i.mul(q.a));
}

pub fn pauliZGate(q: Qubit) Qubit {
    return Qubit.init(q.a, q.b.mul(Complex(f64).init(-1.0, 0.0)));
}

pub fn identityGate(q: Qubit) Qubit {
    return q;
}

pub fn phaseGate(comptime phase: f64) Gate {
    const S = struct {
        const c_val = std.math.cos(phase);
        const s_val = std.math.sin(phase);
        fn apply(q: Qubit) Qubit {
            const factor = Complex(f64).init(c_val, s_val);
            return Qubit.init(q.a, q.b.mul(factor));
        }
    };
    return &S.apply;
}

pub fn runtimePhaseGate(q: Qubit, phase: f64) Qubit {
    const factor = Complex(f64).init(std.math.cos(phase), std.math.sin(phase));
    return Qubit.init(q.a, q.b.mul(factor));
}

fn floatBits(v: f64) u64 {
    const canonical = if (v == 0.0) 0.0 else v;
    return @as(u64, @bitCast(canonical));
}

const EdgeMap = std.HashMap(EdgeKey, ArrayList(Edge), EdgeKeyContext, std.hash_map.default_max_load_percentage);
const EntMap = std.HashMap(PairKey, TwoQubit, PairKeyContext, std.hash_map.default_max_load_percentage);

pub fn bitmaskWordCount(node_count: usize) usize {
    return (node_count + 63) / 64;
}

fn propagateExactStrided(bitmask: []const u64, row_stride_words: usize, row_count: usize, col_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    if (row_count == 0 or col_count == 0 or row_stride_words == 0) return;
    if (signal.len < col_count or signal.len < row_count or out.len < row_count) return;
    if (bitmask.len < row_count * row_stride_words) return;

    var src: usize = 0;
    while (src < row_count) : (src += 1) {
        const row = bitmask[src * row_stride_words ..][0..row_stride_words];
        var acc: f64 = 0.0;
        var w: usize = 0;
        while (w < row_stride_words) : (w += 1) {
            var bits = row[w];
            while (bits != 0) {
                const bit: u6 = @intCast(@ctz(bits));
                const tgt = w * 64 + @as(usize, bit);
                if (tgt < col_count) acc += @as(f64, @floatCast(signal[tgt]));
                bits &= bits -% 1;
            }
        }
        out[src] = signal[src] + decay * @as(f32, @floatCast(acc));
    }
}

fn propagateExactReference(bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    if (node_count == 0) return;
    propagateExactStrided(bitmask, bitmaskWordCount(node_count), node_count, node_count, signal, decay, out);
}

pub fn bitmaskSignalPropagateExactStrided(bitmask: []const u64, row_stride_words: usize, row_count: usize, col_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    propagateExactStrided(bitmask, row_stride_words, row_count, col_count, signal, decay, out);
}

pub fn bitmaskLastWordMask(node_count: usize, words_per_row: usize) u64 {
    if (words_per_row == 0) return 0;
    const valid_bits = node_count - (words_per_row - 1) * 64;
    if (valid_bits >= 64) return ~@as(u64, 0);
    return (@as(u64, 1) << @as(u6, @intCast(valid_bits))) - 1;
}

pub fn bitmaskRowNeighborCount(row: []const u64, node_count: usize, words_per_row: usize) usize {
    if (row.len < words_per_row or words_per_row == 0) return 0;
    const last_mask = bitmaskLastWordMask(node_count, words_per_row);
    var count: usize = 0;
    var w: usize = 0;
    while (w + 1 < words_per_row) : (w += 1) count += @popCount(row[w]);
    count += @popCount(row[w] & last_mask);
    return count;
}

pub const bitplane_count: usize = 8;
pub const bitplane_vector_len: usize = 8;

fn propagatePlanes(allocator: Allocator, bitmask: []const u64, node_count: usize, words_per_row: usize, row_stride_words: usize, signal: []const f32, decay: f32, out: []f32) !void {
    if (row_stride_words < words_per_row) return error.InvalidBitmaskStride;
    const plane_words = std.math.mul(usize, bitplane_count, words_per_row) catch return error.Overflow;
    const planes = try allocator.alloc(u64, plane_words);
    defer allocator.free(planes);
    @memset(planes, 0);
    const quantized = try allocator.alloc(u8, node_count);
    defer allocator.free(quantized);

    var max_abs: f32 = 0.0;
    for (0..node_count) |j| max_abs = @max(max_abs, @abs(signal[j]));
    if (max_abs <= 1e-8) {
        for (0..node_count) |i| out[i] = signal[i];
        return;
    }

    const quant_scale: f32 = 127.5 / max_abs;
    for (0..node_count) |j| {
        const shifted = (signal[j] + max_abs) * quant_scale;
        const rounded = @min(@max(shifted + 0.5, 0.0), 255.0);
        quantized[j] = @as(u8, @intFromFloat(rounded));
    }
    for (0..node_count) |j| {
        const q = quantized[j];
        const w = j >> 6;
        const bit: u64 = @as(u64, 1) << @as(u6, @intCast(j & 63));
        inline for (0..bitplane_count) |p| {
            if ((q >> @as(u3, @intCast(p))) & 1 == 1) planes[p * words_per_row + w] |= bit;
        }
    }

    const dequant_step: f64 = @as(f64, @floatCast(max_abs)) / 127.5;
    const offset: f64 = @as(f64, @floatCast(max_abs));
    const plane_weights = [bitplane_count]f64{ 1, 2, 4, 8, 16, 32, 64, 128 };
    const last_mask = bitmaskLastWordMask(node_count, words_per_row);

    for (0..node_count) |i| {
        const row = bitmask[i * row_stride_words ..][0..words_per_row];
        var sum_q: f64 = 0.0;
        inline for (0..bitplane_count) |p| {
            const plane = planes[p * words_per_row ..][0..words_per_row];
            var plane_count: u64 = 0;
            var w: usize = 0;
            while (w + bitplane_vector_len <= words_per_row) : (w += bitplane_vector_len) {
                const rv: @Vector(bitplane_vector_len, u64) = row[w..][0..bitplane_vector_len].*;
                const pv: @Vector(bitplane_vector_len, u64) = plane[w..][0..bitplane_vector_len].*;
                const masked = rv & pv;
                inline for (0..bitplane_vector_len) |lane| plane_count += @as(u64, @intCast(@popCount(masked[lane])));
            }
            while (w < words_per_row) : (w += 1) plane_count += @as(u64, @intCast(@popCount(row[w] & plane[w])));
            sum_q += @as(f64, @floatFromInt(plane_count)) * plane_weights[p];
        }
        var neighbors: u64 = 0;
        var w: usize = 0;
        while (w + bitplane_vector_len <= words_per_row) : (w += bitplane_vector_len) {
            const rv: @Vector(bitplane_vector_len, u64) = row[w..][0..bitplane_vector_len].*;
            inline for (0..bitplane_vector_len) |lane| neighbors += @as(u64, @intCast(@popCount(rv[lane])));
        }
        while (w < words_per_row) : (w += 1) neighbors += @as(u64, @intCast(@popCount(row[w])));
        neighbors -= @as(u64, @intCast(@popCount(row[words_per_row - 1] & ~last_mask)));
        const approx_sum = sum_q * dequant_step - offset * @as(f64, @floatFromInt(neighbors));
        out[i] = signal[i] + decay * @as(f32, @floatCast(approx_sum));
    }
}

pub fn bitmaskSignalPropagateExact(bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    propagateExactReference(bitmask, node_count, signal, decay, out);
}

pub fn bitmaskSignalPropagate(bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    propagateExactReference(bitmask, node_count, signal, decay, out);
}

pub fn bitmaskSignalPropagateWithAllocator(allocator: Allocator, bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) !void {
    if (signal.len < node_count or out.len < node_count) return error.InvalidSignalLength;
    const words_per_row = bitmaskWordCount(node_count);
    if (node_count == 0 or words_per_row == 0) return;
    if (bitmask.len < node_count * words_per_row) return error.InvalidBitmaskLength;
    try propagatePlanes(allocator, bitmask, node_count, words_per_row, words_per_row, signal, decay, out);
}

pub fn bitmaskSignalPropagateBitPlane(bitmask: []const u64, node_count: usize, signal: []const f32, decay: f32, out: []f32) void {
    if (signal.len < node_count or out.len < node_count) return;
    const words_per_row = bitmaskWordCount(node_count);
    if (node_count == 0 or words_per_row == 0) return;
    if (bitmask.len < node_count * words_per_row) return;
    propagatePlanes(std.heap.smp_allocator, bitmask, node_count, words_per_row, words_per_row, signal, decay, out) catch {
        propagateExactReference(bitmask, node_count, signal, decay, out);
    };
}

pub fn bitmaskSignalPropagateBitPlaneStrided(allocator: Allocator, bitmask: []const u64, row_stride_words: usize, row_count: usize, col_count: usize, signal: []const f32, decay: f32, out: []f32) !void {
    if (row_count == 0 or col_count == 0 or row_stride_words == 0) return;
    if (signal.len < col_count or signal.len < row_count or out.len < row_count) return error.InvalidSignalLength;
    const words_per_row = bitmaskWordCount(col_count);
    if (row_stride_words < words_per_row) return error.InvalidBitmaskStride;
    if (bitmask.len < row_count * row_stride_words) return error.InvalidBitmaskLength;
    if (row_count != col_count) {
        propagateExactStrided(bitmask, row_stride_words, row_count, col_count, signal, decay, out);
        return;
    }
    try propagatePlanes(allocator, bitmask, col_count, words_per_row, row_stride_words, signal, decay, out);
}

pub fn bitmaskSignalPropagateBound(decay: f32, max_abs: f32, neighbors: usize) f32 {
    const decay_abs: f32 = @abs(decay);
    const propagated: f32 = decay_abs * @as(f32, @floatFromInt(neighbors)) * max_abs;
    return propagated / 255.0 + 1e-5 * (1.0 + propagated);
}

pub fn bitmaskIntersectionCount(bitmask_a: []const u64, bitmask_b: []const u64) usize {
    const n = @min(bitmask_a.len, bitmask_b.len);
    const vector_len: usize = 4;
    var total: usize = 0;
    var i: usize = 0;
    while (i + vector_len <= n) : (i += vector_len) {
        const a: @Vector(vector_len, u64) = bitmask_a[i..][0..vector_len].*;
        const b: @Vector(vector_len, u64) = bitmask_b[i..][0..vector_len].*;
        const both = a & b;
        var v: usize = 0;
        while (v < vector_len) : (v += 1) total += @popCount(both[v]);
    }
    while (i < n) : (i += 1) total += @popCount(bitmask_a[i] & bitmask_b[i]);
    return total;
}

pub fn bitmaskUnionInPlace(dst: []u64, src: []const u64) void {
    const n = @min(dst.len, src.len);
    const vector_len: usize = 4;
    var i: usize = 0;
    while (i + vector_len <= n) : (i += vector_len) {
        const a: @Vector(vector_len, u64) = dst[i..][0..vector_len].*;
        const b: @Vector(vector_len, u64) = src[i..][0..vector_len].*;
        dst[i..][0..vector_len].* = a | b;
    }
    while (i < n) : (i += 1) dst[i] |= src[i];
}

pub fn bitmaskDensity(bitmask: []const u64, node_count: usize) f32 {
    if (node_count == 0) return 0.0;
    const words_per_row = bitmaskWordCount(node_count);
    if (words_per_row == 0) return 0.0;
    const row_count = @min(node_count, bitmask.len / words_per_row);
    const tail_bits: u6 = @intCast(node_count % 64);
    var set_bits: usize = 0;
    var row: usize = 0;
    while (row < row_count) : (row += 1) {
        const row_words = bitmask[row * words_per_row ..][0..words_per_row];
        var w: usize = 0;
        while (w + 1 < words_per_row) : (w += 1) set_bits += @popCount(row_words[w]);
        const last = row_words[words_per_row - 1];
        if (tail_bits == 0) {
            set_bits += @popCount(last);
        } else {
            const valid_mask = (@as(u64, 1) << tail_bits) -% 1;
            set_bits += @popCount(last & valid_mask);
        }
    }
    const total_possible = @as(f64, @floatFromInt(node_count)) * @as(f64, @floatFromInt(node_count));
    if (total_possible <= 0.0) return 0.0;
    return @floatCast(@as(f64, @floatFromInt(set_bits)) / total_possible);
}

pub const SelfSimilarRelationalGraph = struct {
    allocator: Allocator,
    nodes: StringHashMap(Node),
    edges: EdgeMap,
    entanglements: EntMap,
    quantum_register: StringHashMap(Qubit),
    topology_hash: [Sha256.digest_length]u8,
    topology_hash_hex: [Sha256.digest_length * 2]u8,
    topology_hash_dirty: bool,
    rng: std.Random.DefaultPrng,
    rng_mutex: Mutex,

    pub fn init(allocator: Allocator) !SelfSimilarRelationalGraph {
        const ts = @as(i64, @truncate(std.time.nanoTimestamp()));
        const seed: u64 = std.hash.Wyhash.hash(0, std.mem.asBytes(&ts));
        var g = SelfSimilarRelationalGraph{
            .allocator = allocator,
            .nodes = StringHashMap(Node).init(allocator),
            .edges = EdgeMap.init(allocator),
            .entanglements = EntMap.init(allocator),
            .quantum_register = StringHashMap(Qubit).init(allocator),
            .topology_hash = [_]u8{0} ** Sha256.digest_length,
            .topology_hash_hex = [_]u8{0} ** (Sha256.digest_length * 2),
            .topology_hash_dirty = true,
            .rng = std.Random.DefaultPrng.init(seed),
            .rng_mutex = Mutex{},
        };
        try g.ensureTopologyHash();
        return g;
    }

    pub fn initWithArena(arena: *core_memory.ArenaAllocator) !SelfSimilarRelationalGraph {
        return init(arena.allocator());
    }

    pub fn initWithPool(pool: *core_memory.PoolAllocator) !SelfSimilarRelationalGraph {
        return init(pool.allocator());
    }

    pub fn initWithBuddy(buddy: *core_memory.BuddyAllocator) !SelfSimilarRelationalGraph {
        return init(buddy.allocator());
    }

    pub fn deinit(self: *SelfSimilarRelationalGraph) void {
        deinitNodeMap(&self.nodes, self.allocator);

        var ed_it = self.edges.iterator();
        while (ed_it.next()) |e| {
            for (e.value_ptr.items) |*edge| edge.deinit();
            e.value_ptr.deinit();
        }
        self.edges.deinit();

        self.entanglements.deinit();

        var qr_it = self.quantum_register.iterator();
        while (qr_it.next()) |e| self.allocator.free(e.key_ptr.*);
        self.quantum_register.deinit();
    }

    fn canonicalIdPtr(self: *SelfSimilarRelationalGraph, id: []const u8) ?[]const u8 {
        if (self.nodes.getPtr(id)) |n| return n.id;
        return null;
    }

    fn getCanonicalEdgeKey(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8) ?EdgeKey {
        const s = self.canonicalIdPtr(source) orelse return null;
        const t = self.canonicalIdPtr(target) orelse return null;
        return EdgeKey{ .source = s, .target = t };
    }

    fn syncQuantumRegisterValue(self: *SelfSimilarRelationalGraph, canonical_id: []const u8, q: Qubit) !void {
        if (self.quantum_register.getPtr(canonical_id)) |qptr| {
            qptr.* = q;
        } else {
            const k = try dupeBytes(self.allocator, canonical_id);
            errdefer self.allocator.free(k);
            try self.quantum_register.put(k, q);
        }
    }

    fn markTopologyDirty(self: *SelfSimilarRelationalGraph) void {
        self.topology_hash_dirty = true;
    }

    pub fn addNode(self: *SelfSimilarRelationalGraph, node_in: Node) !void {
        var node = node_in;
        if (self.nodes.getPtr(node.id)) |existing| {
            const allocator = existing.allocator;
            const allocation_matches = node.allocator.ptr == allocator.ptr and node.allocator.vtable == allocator.vtable;
            var updated = if (allocation_matches) node else try node.clone(allocator);
            errdefer if (!allocation_matches) updated.deinit();
            try self.syncQuantumRegisterValue(existing.id, updated.qubit);

            allocator.free(existing.data);
            existing.data = updated.data;
            updated.data = &.{};
            existing.qubit = updated.qubit;
            existing.phase = updated.phase;
            existing.coherence = updated.coherence;
            freeMapStringBytes(&existing.metadata, allocator);
            existing.metadata = updated.metadata;
            updated.metadata = StringHashMap([]u8).init(allocator);
            updated.deinit();
            if (!allocation_matches) node.deinit();
        } else {
            const map_key = try dupeBytes(self.allocator, node.id);
            errdefer self.allocator.free(map_key);
            try self.nodes.ensureUnusedCapacity(1);
            try self.syncQuantumRegisterValue(node.id, node.qubit);
            self.nodes.putAssumeCapacityNoClobber(map_key, node);
        }

        self.markTopologyDirty();
    }

    pub fn addEdge(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8, edge_in: Edge) !void {
        var edge = edge_in;
        defer edge.deinit();

        const s = self.canonicalIdPtr(source) orelse return error.SourceNodeNotFound;
        const t = self.canonicalIdPtr(target) orelse return error.TargetNodeNotFound;

        var stored = try edge.clone(self.allocator);
        errdefer stored.deinit();
        try stored.setSource(s);
        try stored.setTarget(t);

        const key = EdgeKey{ .source = s, .target = t };
        const gop = try self.edges.getOrPut(key);
        if (!gop.found_existing) gop.value_ptr.* = ArrayList(Edge).init(self.allocator);

        gop.value_ptr.append(stored) catch |err| {
            if (!gop.found_existing and gop.value_ptr.items.len == 0) {
                gop.value_ptr.deinit();
                _ = self.edges.remove(key);
            }
            return err;
        };

        self.markTopologyDirty();
    }

    pub fn removeFirstEdgeWithMetadata(
        self: *SelfSimilarRelationalGraph,
        source: []const u8,
        target: []const u8,
        metadata_key: []const u8,
        metadata_value: []const u8,
    ) void {
        const key = self.getCanonicalEdgeKey(source, target) orelse return;
        const edges = self.edges.getPtr(key) orelse return;
        for (edges.items, 0..) |*edge, index| {
            const value = edge.metadata.get(metadata_key) orelse continue;
            if (!std.mem.eql(u8, value, metadata_value)) continue;

            var removed = edges.orderedRemove(index);
            removed.deinit();
            if (edges.items.len == 0) {
                edges.deinit();
                _ = self.edges.remove(key);
            }
            self.markTopologyDirty();
            return;
        }
    }

    pub fn removeEdge(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8) !void {
        const key = self.getCanonicalEdgeKey(source, target) orelse return error.NodeNotFound;
        if (self.edges.fetchRemove(key)) |removed| {
            var lst = removed.value;
            for (lst.items) |*edge| edge.deinit();
            lst.deinit();
            self.markTopologyDirty();
        }
    }

    pub fn removeEdgeSingle(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8) !void {
        const key = self.getCanonicalEdgeKey(source, target) orelse return error.NodeNotFound;
        var changed = false;
        if (self.edges.getPtr(key)) |lst| {
            if (lst.items.len > 0) {
                var e = lst.orderedRemove(lst.items.len - 1);
                e.deinit();
                changed = true;
            }
            if (lst.items.len == 0) {
                if (self.edges.fetchRemove(key)) |removed| {
                    var l = removed.value;
                    l.deinit();
                }
            }
        }
        if (changed) self.markTopologyDirty();
    }

    pub fn removeIsolatedTypedNode(self: *SelfSimilarRelationalGraph, node_id: []const u8, metadata_key: []const u8) void {
        const node = self.nodes.getPtr(node_id) orelse return;
        if (!node.metadata.contains(metadata_key)) return;

        var edges = self.edges.keyIterator();
        while (edges.next()) |edge| {
            if (std.mem.eql(u8, edge.source, node_id) or std.mem.eql(u8, edge.target, node_id)) return;
        }
        var entanglements = self.entanglements.keyIterator();
        while (entanglements.next()) |pair| {
            if (std.mem.eql(u8, pair.a, node_id) or std.mem.eql(u8, pair.b, node_id)) return;
        }
        self.removeNode(node_id) catch unreachable;
    }

    pub fn removeNode(self: *SelfSimilarRelationalGraph, node_id: []const u8) !void {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;

        var keys_to_remove = ArrayList(EdgeKey).init(self.allocator);
        defer keys_to_remove.deinit();

        var ed_it = self.edges.iterator();
        while (ed_it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.source, canonical) or std.mem.eql(u8, e.key_ptr.target, canonical)) {
                try keys_to_remove.append(e.key_ptr.*);
            }
        }

        for (keys_to_remove.items) |k| {
            if (self.edges.fetchRemove(k)) |removed| {
                var lst = removed.value;
                for (lst.items) |*edge| edge.deinit();
                lst.deinit();
            }
        }

        var ent_keys_to_remove = ArrayList(PairKey).init(self.allocator);
        defer ent_keys_to_remove.deinit();

        var ent_it = self.entanglements.iterator();
        while (ent_it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.a, canonical) or std.mem.eql(u8, e.key_ptr.b, canonical)) {
                try ent_keys_to_remove.append(e.key_ptr.*);
            }
        }

        for (ent_keys_to_remove.items) |k| {
            _ = self.entanglements.remove(k);
        }

        if (self.quantum_register.fetchRemove(canonical)) |removed| {
            self.allocator.free(removed.key);
        }

        if (self.nodes.fetchRemove(canonical)) |removed| {
            self.allocator.free(removed.key);
            var v = removed.value;
            v.deinit();
        }

        self.markTopologyDirty();
    }

    pub fn getNode(self: *SelfSimilarRelationalGraph, node_id: []const u8) ?*Node {
        return self.nodes.getPtr(node_id);
    }

    pub fn getNodeConst(self: *const SelfSimilarRelationalGraph, node_id: []const u8) ?*const Node {
        return self.nodes.getPtr(node_id);
    }

    pub fn getEdgesConst(self: *const SelfSimilarRelationalGraph, source: []const u8, target: []const u8) ?[]const Edge {
        const s_node = self.nodes.getPtr(source) orelse return null;
        const t_node = self.nodes.getPtr(target) orelse return null;
        const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
        if (self.edges.getPtr(key)) |list| return list.items;
        return null;
    }

    pub fn getEdgesMut(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8) ?[]Edge {
        const s_node = self.nodes.getPtr(source) orelse return null;
        const t_node = self.nodes.getPtr(target) orelse return null;
        const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
        if (self.edges.getPtr(key)) |list| return list.items;
        return null;
    }

    pub fn updateEdgeWeight(self: *SelfSimilarRelationalGraph, source: []const u8, target: []const u8, weight: f64) !usize {
        if (!std.math.isFinite(weight)) return error.InvalidWeight;
        const s_node = self.nodes.getPtr(source) orelse return error.NodeNotFound;
        const t_node = self.nodes.getPtr(target) orelse return error.NodeNotFound;
        const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
        const list = self.edges.getPtr(key) orelse return 0;
        for (list.items) |*edge| edge.weight = weight;
        return list.items.len;
    }

    pub fn edgeWeight(self: *const SelfSimilarRelationalGraph, source: []const u8, target: []const u8) ?f64 {
        const edges = self.getEdgesConst(source, target) orelse return null;
        if (edges.len == 0) return null;
        return edges[0].weight;
    }

    pub fn hasEdge(self: *const SelfSimilarRelationalGraph, source: []const u8, target: []const u8) bool {
        const s_node = self.nodes.getPtr(source) orelse return false;
        const t_node = self.nodes.getPtr(target) orelse return false;
        const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
        if (self.edges.getPtr(key)) |lst| return lst.items.len > 0;
        return false;
    }

    pub fn clear(self: *SelfSimilarRelationalGraph) !void {
        clearNodeMapRetainingCapacity(&self.nodes, self.allocator);

        var ed_it = self.edges.iterator();
        while (ed_it.next()) |e| {
            for (e.value_ptr.items) |*edge| edge.deinit();
            e.value_ptr.deinit();
        }
        self.edges.clearRetainingCapacity();

        self.entanglements.clearRetainingCapacity();

        var qr_it = self.quantum_register.iterator();
        while (qr_it.next()) |e| self.allocator.free(e.key_ptr.*);
        self.quantum_register.clearRetainingCapacity();

        self.markTopologyDirty();
    }

    pub fn setQuantumState(self: *SelfSimilarRelationalGraph, node_id: []const u8, q: Qubit) !void {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;
        const n = self.nodes.getPtr(canonical).?;
        n.qubit = q;
        try self.syncQuantumRegisterValue(canonical, q);
        self.markTopologyDirty();
    }

    pub fn getQuantumState(self: *const SelfSimilarRelationalGraph, node_id: []const u8) ?Qubit {
        const n = self.nodes.getPtr(node_id) orelse return null;
        return self.quantum_register.get(n.id);
    }

    pub fn applyQuantumGate(self: *SelfSimilarRelationalGraph, node_id: []const u8, gate: Gate) !void {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;
        const n = self.nodes.getPtr(canonical).?;
        n.qubit = gate(n.qubit);
        try self.syncQuantumRegisterValue(canonical, n.qubit);
        self.markTopologyDirty();
    }

    pub fn applyRuntimePhaseGate(self: *SelfSimilarRelationalGraph, node_id: []const u8, phase: f64) !void {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;
        const n = self.nodes.getPtr(canonical).?;
        n.qubit = runtimePhaseGate(n.qubit, phase);
        try self.syncQuantumRegisterValue(canonical, n.qubit);
        self.markTopologyDirty();
    }

    fn pairKeyFor(a: []const u8, b: []const u8) PairKey {
        return if (std.mem.lessThan(u8, a, b)) PairKey{ .a = a, .b = b } else PairKey{ .a = b, .b = a };
    }

    pub fn entangleNodes(self: *SelfSimilarRelationalGraph, a_id: []const u8, b_id: []const u8) !void {
        const a = self.canonicalIdPtr(a_id) orelse return error.NodeNotFound;
        const b = self.canonicalIdPtr(b_id) orelse return error.NodeNotFound;
        const pk = pairKeyFor(a, b);

        try self.entanglements.put(pk, TwoQubit.initBellPhiPlus());

        var changed = false;

        const key_ab = EdgeKey{ .source = a, .target = b };
        const key_ba = EdgeKey{ .source = b, .target = a };

        if (!self.hasEntangledEdge(a, b)) {
            const edge_ab = try Edge.init(self.allocator, a, b, .entangled, 1.0, Complex(f64).init(1.0, 0.0), 0.0);
            try self.addEdge(a, b, edge_ab);
            changed = true;
        }

        if (!self.hasEntangledEdge(b, a)) {
            const edge_ba = try Edge.init(self.allocator, b, a, .entangled, 1.0, Complex(f64).init(1.0, 0.0), 0.0);
            self.addEdge(b, a, edge_ba) catch |err| {
                if (changed) {
                    self.removeMatchingEdgeNoHash(key_ab, .entangled);
                    _ = self.edges.getPtr(key_ba);
                    _ = self.entanglements.remove(pk);
                    self.ensureTopologyHash() catch {};
                }
                return err;
            };
            changed = true;
        }

        if (!changed) {
            self.markTopologyDirty();
        }
    }

    fn hasEntangledEdge(self: *const SelfSimilarRelationalGraph, source: []const u8, target: []const u8) bool {
        const key = EdgeKey{ .source = source, .target = target };
        if (self.edges.getPtr(key)) |lst| {
            for (lst.items) |edge| {
                if (edge.quality == .entangled) return true;
            }
        }
        return false;
    }

    fn removeMatchingEdgeNoHash(self: *SelfSimilarRelationalGraph, key: EdgeKey, quality: EdgeQuality) void {
        if (self.edges.getPtr(key)) |lst| {
            var i: usize = 0;
            while (i < lst.items.len) : (i += 1) {
                if (lst.items[i].quality == quality) {
                    var e = lst.orderedRemove(i);
                    e.deinit();
                    break;
                }
            }
            if (lst.items.len == 0) {
                if (self.edges.fetchRemove(key)) |removed| {
                    var l = removed.value;
                    l.deinit();
                }
            }
        }
    }

    pub fn measure(self: *SelfSimilarRelationalGraph, node_id: []const u8) !u1 {
        const canonical = self.canonicalIdPtr(node_id) orelse return error.NodeNotFound;

        var hit_key: ?PairKey = null;
        var hit_val: ?TwoQubit = null;

        var it = self.entanglements.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*.a, canonical) or std.mem.eql(u8, e.key_ptr.*.b, canonical)) {
                hit_key = e.key_ptr.*;
                hit_val = e.value_ptr.*;
                break;
            }
        }

        if (hit_key) |pk| {
            var state = hit_val.?;
            state.normalizeInPlace();

            self.rng_mutex.lock();
            const r = self.rng.random().float(f64);
            self.rng_mutex.unlock();

            var cum: f64 = 0.0;
            var outcome: usize = state.amps.len - 1;
            var amp_idx: usize = 0;
            while (amp_idx < state.amps.len) : (amp_idx += 1) {
                const amp = state.amps[amp_idx];
                cum += amp.re * amp.re + amp.im * amp.im;
                if (r <= cum or amp_idx + 1 == state.amps.len) {
                    outcome = amp_idx;
                    break;
                }
            }

            const a_id = pk.a;
            const b_id = pk.b;

            const a_ptr = self.nodes.getPtr(a_id).?;
            const b_ptr = self.nodes.getPtr(b_id).?;

            switch (outcome) {
                0 => {
                    a_ptr.qubit = Qubit.initBasis0();
                    b_ptr.qubit = Qubit.initBasis0();
                },
                1 => {
                    a_ptr.qubit = Qubit.initBasis0();
                    b_ptr.qubit = Qubit.initBasis1();
                },
                2 => {
                    a_ptr.qubit = Qubit.initBasis1();
                    b_ptr.qubit = Qubit.initBasis0();
                },
                else => {
                    a_ptr.qubit = Qubit.initBasis1();
                    b_ptr.qubit = Qubit.initBasis1();
                },
            }

            try self.syncQuantumRegisterValue(a_id, a_ptr.qubit);
            try self.syncQuantumRegisterValue(b_id, b_ptr.qubit);

            _ = self.entanglements.remove(pk);

            const bit: u1 = if (std.mem.eql(u8, canonical, a_id))
                @as(u1, @intCast((outcome >> 1) & 1))
            else
                @as(u1, @intCast(outcome & 1));

            if (self.edges.getPtr(EdgeKey{ .source = a_id, .target = b_id })) |lst| {
                for (lst.items) |*edge| {
                    if (edge.quality == .entangled) edge.quality = .collapsed;
                }
            }
            if (self.edges.getPtr(EdgeKey{ .source = b_id, .target = a_id })) |lst2| {
                for (lst2.items) |*edge| {
                    if (edge.quality == .entangled) edge.quality = .collapsed;
                }
            }

            self.markTopologyDirty();
            return bit;
        }

        const n = self.nodes.getPtr(canonical).?;
        const p0 = n.qubit.prob0();

        self.rng_mutex.lock();
        const r0 = self.rng.random().float(f64);
        self.rng_mutex.unlock();

        const bit: u1 = if (r0 <= p0) 0 else 1;

        n.qubit = if (bit == 0) Qubit.initBasis0() else Qubit.initBasis1();
        try self.syncQuantumRegisterValue(canonical, n.qubit);

        self.markTopologyDirty();
        return bit;
    }

    pub fn nodeCount(self: *const SelfSimilarRelationalGraph) usize {
        return self.nodes.count();
    }

    pub fn edgeCount(self: *const SelfSimilarRelationalGraph) usize {
        var c: usize = 0;
        var it = self.edges.iterator();
        while (it.next()) |e| c += e.value_ptr.items.len;
        return c;
    }

    pub fn getAllNodeIds(self: *const SelfSimilarRelationalGraph, allocator: Allocator) !ArrayList([]u8) {
        var out = ArrayList([]u8).init(allocator);
        errdefer {
            for (out.items) |id| allocator.free(id);
            out.deinit();
        }
        var it = self.nodes.iterator();
        while (it.next()) |e| {
            const copy = try allocator.dupe(u8, e.value_ptr.id);
            try out.append(copy);
        }
        std.mem.sort([]u8, out.items, {}, struct {
            fn lessThan(_: void, lhs: []u8, rhs: []u8) bool {
                return std.mem.lessThan(u8, lhs, rhs);
            }
        }.lessThan);
        return out;
    }

    fn shaUpdateU64(h: *Sha256, v: u64) void {
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, v, .little);
        h.update(&b);
    }

    fn shaUpdateBytes(h: *Sha256, b: []const u8) void {
        shaUpdateU64(h, @as(u64, @intCast(b.len)));
        h.update(b);
    }

    fn shaUpdateF64(h: *Sha256, v: f64) void {
        shaUpdateU64(h, floatBits(v));
    }

    fn ensureTopologyHash(self: *SelfSimilarRelationalGraph) !void {
        if (!self.topology_hash_dirty) return;

        var node_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
        defer node_digests.deinit();

        var edge_group_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
        defer edge_group_digests.deinit();

        var ent_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
        defer ent_digests.deinit();

        var node_count: u64 = 0;
        var edgekey_count: u64 = 0;
        var total_edge_count: u64 = 0;
        var ent_count: u64 = 0;

        var n_it = self.nodes.iterator();
        while (n_it.next()) |e| {
            node_count += 1;

            var meta_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
            defer meta_digests.deinit();

            var mit = e.value_ptr.metadata.iterator();
            while (mit.next()) |me| {
                var mh = Sha256.init(.{});
                shaUpdateBytes(&mh, me.key_ptr.*);
                shaUpdateBytes(&mh, me.value_ptr.*);
                var md: [Sha256.digest_length]u8 = undefined;
                mh.final(&md);
                try meta_digests.append(md);
            }

            std.mem.sort([Sha256.digest_length]u8, meta_digests.items, {}, struct {
                fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                    return std.mem.lessThan(u8, &lhs, &rhs);
                }
            }.lessThan);

            var h = Sha256.init(.{});
            shaUpdateBytes(&h, e.value_ptr.id);
            shaUpdateBytes(&h, e.value_ptr.data);
            shaUpdateF64(&h, e.value_ptr.phase);
            shaUpdateF64(&h, e.value_ptr.qubit.a.re);
            shaUpdateF64(&h, e.value_ptr.qubit.a.im);
            shaUpdateF64(&h, e.value_ptr.qubit.b.re);
            shaUpdateF64(&h, e.value_ptr.qubit.b.im);
            shaUpdateU64(&h, @as(u64, @intCast(meta_digests.items.len)));
            for (meta_digests.items) |md| h.update(&md);

            var d: [Sha256.digest_length]u8 = undefined;
            h.final(&d);
            try node_digests.append(d);
        }

        std.mem.sort([Sha256.digest_length]u8, node_digests.items, {}, struct {
            fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.lessThan);

        var e_it = self.edges.iterator();
        while (e_it.next()) |kv| {
            edgekey_count += 1;

            var edge_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
            defer edge_digests.deinit();

            for (kv.value_ptr.items) |*edge| {
                total_edge_count += 1;

                var emeta_digests = ArrayList([Sha256.digest_length]u8).init(self.allocator);
                defer emeta_digests.deinit();

                var emi = edge.metadata.iterator();
                while (emi.next()) |me| {
                    var mh = Sha256.init(.{});
                    shaUpdateBytes(&mh, me.key_ptr.*);
                    shaUpdateBytes(&mh, me.value_ptr.*);
                    var md: [Sha256.digest_length]u8 = undefined;
                    mh.final(&md);
                    try emeta_digests.append(md);
                }

                std.mem.sort([Sha256.digest_length]u8, emeta_digests.items, {}, struct {
                    fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                        return std.mem.lessThan(u8, &lhs, &rhs);
                    }
                }.lessThan);

                var eh = Sha256.init(.{});
                shaUpdateBytes(&eh, edge.source);
                shaUpdateBytes(&eh, edge.target);
                shaUpdateBytes(&eh, edge.quality.toString());
                shaUpdateF64(&eh, edge.weight);
                shaUpdateF64(&eh, edge.fractal_dimension);
                shaUpdateF64(&eh, edge.quantum_correlation.re);
                shaUpdateF64(&eh, edge.quantum_correlation.im);
                shaUpdateU64(&eh, @as(u64, @intCast(emeta_digests.items.len)));
                for (emeta_digests.items) |md| eh.update(&md);

                var ed: [Sha256.digest_length]u8 = undefined;
                eh.final(&ed);
                try edge_digests.append(ed);
            }

            std.mem.sort([Sha256.digest_length]u8, edge_digests.items, {}, struct {
                fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                    return std.mem.lessThan(u8, &lhs, &rhs);
                }
            }.lessThan);

            var kh = Sha256.init(.{});
            shaUpdateBytes(&kh, kv.key_ptr.source);
            shaUpdateBytes(&kh, kv.key_ptr.target);
            shaUpdateU64(&kh, @as(u64, @intCast(edge_digests.items.len)));
            for (edge_digests.items) |ed| kh.update(&ed);

            var kd: [Sha256.digest_length]u8 = undefined;
            kh.final(&kd);
            try edge_group_digests.append(kd);
        }

        std.mem.sort([Sha256.digest_length]u8, edge_group_digests.items, {}, struct {
            fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.lessThan);

        var en_it = self.entanglements.iterator();
        while (en_it.next()) |kv| {
            ent_count += 1;

            var h = Sha256.init(.{});
            shaUpdateBytes(&h, kv.key_ptr.a);
            shaUpdateBytes(&h, kv.key_ptr.b);
            for (kv.value_ptr.amps) |c| {
                shaUpdateF64(&h, c.re);
                shaUpdateF64(&h, c.im);
            }

            var d: [Sha256.digest_length]u8 = undefined;
            h.final(&d);
            try ent_digests.append(d);
        }

        std.mem.sort([Sha256.digest_length]u8, ent_digests.items, {}, struct {
            fn lessThan(_: void, lhs: [Sha256.digest_length]u8, rhs: [Sha256.digest_length]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.lessThan);

        var final_hash = Sha256.init(.{});
        shaUpdateU64(&final_hash, node_count);
        for (node_digests.items) |d| final_hash.update(&d);
        shaUpdateU64(&final_hash, edgekey_count);
        shaUpdateU64(&final_hash, total_edge_count);
        for (edge_group_digests.items) |d| final_hash.update(&d);
        shaUpdateU64(&final_hash, ent_count);
        for (ent_digests.items) |d| final_hash.update(&d);

        final_hash.final(&self.topology_hash);
        self.topology_hash_dirty = false;
    }

    pub fn getTopologyHash(self: *SelfSimilarRelationalGraph) ![Sha256.digest_length]u8 {
        try self.ensureTopologyHash();
        return self.topology_hash;
    }

    pub fn updateTopologyHash(self: *SelfSimilarRelationalGraph) !void {
        self.markTopologyDirty();
        try self.ensureTopologyHash();
    }

    pub fn getTopologyHashHex(self: *SelfSimilarRelationalGraph) ![]const u8 {
        try self.ensureTopologyHash();
        const written = try std.fmt.bufPrint(&self.topology_hash_hex, "{s}", .{std.fmt.fmtSliceHexLower(&self.topology_hash)});
        return written;
    }

    pub fn encodeInformation(self: *SelfSimilarRelationalGraph, data: []const u8) ![]const u8 {
        var hash: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(data, &hash, .{});

        var id_buf: [16]u8 = undefined;
        _ = try std.fmt.bufPrint(&id_buf, "{s}", .{std.fmt.fmtSliceHexLower(hash[0..8])});

        if (self.nodes.getPtr(&id_buf)) |existing| {
            if (!std.mem.eql(u8, existing.data, data)) return error.HashCollision;
            return existing.id;
        }

        var added_node = false;
        var added_edges = ArrayList(EdgeKey).init(self.allocator);
        defer added_edges.deinit();

        errdefer {
            for (added_edges.items) |k| {
                if (self.edges.fetchRemove(k)) |removed| {
                    var lst = removed.value;
                    for (lst.items) |*edge| edge.deinit();
                    lst.deinit();
                }
            }
            if (added_node) {
                if (self.nodes.fetchRemove(id_buf[0..16])) |removed| {
                    self.allocator.free(removed.key);
                    var v = removed.value;
                    v.deinit();
                }
                if (self.quantum_register.fetchRemove(id_buf[0..16])) |removed| {
                    self.allocator.free(removed.key);
                }
            }
            self.markTopologyDirty();
        }

        var node = try Node.init(self.allocator, id_buf[0..16], data, Qubit.initBasis0(), 0.0);

        const ts_str = std.fmt.allocPrint(self.allocator, "{d}", .{std.time.timestamp()}) catch |err| {
            node.deinit();
            return err;
        };
        defer self.allocator.free(ts_str);

        node.setMetadata("encoding_time", ts_str) catch |err| {
            node.deinit();
            return err;
        };

        self.addNode(node) catch |err| {
            node.deinit();
            return err;
        };
        added_node = true;

        var ids = try self.getAllNodeIds(self.allocator);
        defer {
            for (ids.items) |id| self.allocator.free(id);
            ids.deinit();
        }

        if (ids.items.len > 1) {
            const max_links: usize = if (ids.items.len - 1 < 3) ids.items.len - 1 else 3;
            try added_edges.ensureTotalCapacity(max_links);
            var linked: usize = 0;
            var i: usize = 0;
            while (i < ids.items.len and linked < max_links) : (i += 1) {
                const prev = ids.items[i];
                if (std.mem.eql(u8, prev, id_buf[0..16])) continue;
                const src = self.canonicalIdPtr(id_buf[0..16]).?;
                const dst = self.canonicalIdPtr(prev).?;
                const e = try Edge.init(self.allocator, src, dst, .coherent, 0.5, Complex(f64).init(0.0, 0.0), 0.0);
                try self.addEdge(src, dst, e);
                added_edges.appendAssumeCapacity(EdgeKey{ .source = src, .target = dst });
                linked += 1;
            }
        }

        return self.canonicalIdPtr(id_buf[0..16]).?;
    }

    pub fn propagateInformation(self: *SelfSimilarRelationalGraph, source_node_id: []const u8, depth: usize) !ArrayList([]u8) {
        var result = ArrayList([]u8).init(self.allocator);
        errdefer {
            for (result.items) |id| self.allocator.free(id);
            result.deinit();
        }

        const canonical_source = self.canonicalIdPtr(source_node_id) orelse return result;

        var visited = StringHashMap(void).init(self.allocator);
        defer visited.deinit();
        try visited.put(canonical_source, {});

        var frontier = ArrayList([]const u8).init(self.allocator);
        defer frontier.deinit();
        var next_frontier = ArrayList([]const u8).init(self.allocator);
        defer next_frontier.deinit();
        try frontier.append(canonical_source);

        const owned_source = try dupeBytes(self.allocator, canonical_source);
        {
            errdefer self.allocator.free(owned_source);
            try result.append(owned_source);
        }

        var level: usize = 0;
        while (level < depth and frontier.items.len > 0) : (level += 1) {
            next_frontier.clearRetainingCapacity();
            for (frontier.items) |current| {
                var edge_iter = self.edges.iterator();
                while (edge_iter.next()) |entry| {
                    const key = entry.key_ptr.*;
                    const neighbor = if (std.mem.eql(u8, key.source, current))
                        key.target
                    else if (std.mem.eql(u8, key.target, current))
                        key.source
                    else
                        continue;
                    const canonical_neighbor = self.canonicalIdPtr(neighbor) orelse continue;
                    if (visited.contains(canonical_neighbor)) continue;
                    try visited.put(canonical_neighbor, {});
                    const owned = try dupeBytes(self.allocator, canonical_neighbor);
                    {
                        errdefer self.allocator.free(owned);
                        try result.append(owned);
                    }
                    try next_frontier.append(canonical_neighbor);
                }
            }
            std.mem.swap(ArrayList([]const u8), &frontier, &next_frontier);
        }

        return result;
    }

    pub fn decodeInformation(self: *const SelfSimilarRelationalGraph, node_id: []const u8) ?[]const u8 {
        if (self.nodes.getPtr(node_id)) |n| return n.data;
        return null;
    }

    pub fn exportNodeEmbeddings(self: *SelfSimilarRelationalGraph, allocator: Allocator) !core_tensor.Tensor {
        const nc = self.nodes.count();
        if (nc == 0) {
            const shape = [_]usize{ 0, 4 };
            return core_tensor.Tensor.init(allocator, &shape);
        }

        var ids = try self.getAllNodeIds(allocator);
        defer {
            for (ids.items) |id| allocator.free(id);
            ids.deinit();
        }

        const shape = [_]usize{ nc, 4 };
        var tensor = try core_tensor.Tensor.init(allocator, &shape);

        for (ids.items, 0..) |id, idx| {
            const node = self.nodes.getPtr(id).?;
            tensor.data[idx * 4 + 0] = @floatCast(node.qubit.a.re);
            tensor.data[idx * 4 + 1] = @floatCast(node.qubit.a.im);
            tensor.data[idx * 4 + 2] = @floatCast(node.qubit.b.re);
            tensor.data[idx * 4 + 3] = @floatCast(node.qubit.b.im);
        }
        return tensor;
    }

    pub fn importNodeEmbeddings(self: *SelfSimilarRelationalGraph, tensor: *const core_tensor.Tensor) !void {
        if (tensor.shape.dims.len != 2 or tensor.shape.dims[1] != 4) return;

        var ids = try self.getAllNodeIds(self.allocator);
        defer {
            for (ids.items) |id| self.allocator.free(id);
            ids.deinit();
        }

        for (ids.items, 0..) |id, idx| {
            if (idx >= tensor.shape.dims[0]) break;
            const node = self.nodes.getPtr(id).?;
            node.qubit.a.re = @floatCast(tensor.data[idx * 4 + 0]);
            node.qubit.a.im = @floatCast(tensor.data[idx * 4 + 1]);
            node.qubit.b.re = @floatCast(tensor.data[idx * 4 + 2]);
            node.qubit.b.im = @floatCast(tensor.data[idx * 4 + 3]);
            node.qubit.normalizeInPlace();
            try self.syncQuantumRegisterValue(node.id, node.qubit);
        }

        self.markTopologyDirty();
    }

    pub fn exportAdjacencyMatrix(self: *SelfSimilarRelationalGraph, node_ids: []const []const u8, allocator: Allocator) !core_tensor.Tensor {
        const n = node_ids.len;
        if (n == 0) {
            const shape = [_]usize{ 0, 0 };
            return core_tensor.Tensor.init(allocator, &shape);
        }
        const shape = [_]usize{ n, n };
        var tensor = try core_tensor.Tensor.init(allocator, &shape);
        @memset(tensor.data, 0);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const s_node = self.nodes.getPtr(node_ids[i]) orelse continue;
            var j: usize = 0;
            while (j < n) : (j += 1) {
                const t_node = self.nodes.getPtr(node_ids[j]) orelse continue;
                const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
                if (self.edges.get(key)) |edge_list| {
                    var total_weight: f64 = 0.0;
                    for (edge_list.items) |edge| total_weight += edge.weight;
                    tensor.data[i * n + j] = @floatCast(total_weight);
                }
            }
        }
        return tensor;
    }

    pub fn exportAdjacencyBitmask(self: *SelfSimilarRelationalGraph, node_ids: []const []const u8, allocator: Allocator) ![]u64 {
        const n = node_ids.len;
        const words_per_row = bitmaskWordCount(n);
        const total = try std.math.mul(usize, n, words_per_row);
        const words = try allocator.alloc(u64, if (total == 0) 1 else total);
        @memset(words, 0);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const s_node = self.nodes.getPtr(node_ids[i]) orelse continue;
            var j: usize = 0;
            while (j < n) : (j += 1) {
                const t_node = self.nodes.getPtr(node_ids[j]) orelse continue;
                const key = EdgeKey{ .source = s_node.id, .target = t_node.id };
                if (self.edges.getPtr(key)) |list| {
                    if (list.items.len > 0) {
                        words[i * words_per_row + j / 64] |= @as(u64, 1) << @intCast(j % 64);
                    }
                }
            }
        }
        return words;
    }

    pub fn bulkImportFromGPU(
        self: *SelfSimilarRelationalGraph,
        hashes: []const u64,
        re_a: []const f32,
        im_a: []const f32,
        re_b: []const f32,
        im_b: []const f32,
        edge_srcs: []const i64,
        edge_tgts: []const i64,
    ) !void {
        if (hashes.len == 0) return;
        if (re_a.len != hashes.len or im_a.len != hashes.len or
            re_b.len != hashes.len or im_b.len != hashes.len)
        {
            return error.InvalidDimensions;
        }
        if (edge_srcs.len != edge_tgts.len) return error.InvalidDimensions;

        var id_bufs = try self.allocator.alloc([16]u8, hashes.len);
        defer self.allocator.free(id_bufs);

        for (hashes, 0..) |hash, i| {
            _ = try std.fmt.bufPrint(&id_bufs[i], "{x:0>16}", .{hash});
        }

        const NodeChange = struct { id: []const u8, previous: ?Qubit };
        var changed_nodes = try ArrayList(NodeChange).initCapacity(self.allocator, hashes.len);
        defer changed_nodes.deinit();
        var added_edges = try ArrayList(EdgeKey).initCapacity(self.allocator, edge_srcs.len);
        defer added_edges.deinit();

        errdefer {
            while (added_edges.pop()) |edge| {
                self.removeEdgeSingle(edge.source, edge.target) catch unreachable;
            }
            while (changed_nodes.pop()) |change| {
                if (change.previous) |previous| {
                    self.nodes.getPtr(change.id).?.qubit = previous;
                    self.quantum_register.getPtr(change.id).?.* = previous;
                } else {
                    if (self.nodes.fetchRemove(change.id)) |removed| {
                        self.allocator.free(removed.key);
                        var node = removed.value;
                        node.deinit();
                    }
                    if (self.quantum_register.fetchRemove(change.id)) |removed| {
                        self.allocator.free(removed.key);
                    }
                }
            }
            self.markTopologyDirty();
        }

        for (id_bufs, 0..) |*id, i| {
            if (!std.math.isFinite(re_a[i]) or !std.math.isFinite(im_a[i]) or
                !std.math.isFinite(re_b[i]) or !std.math.isFinite(im_b[i]))
            {
                return error.InvalidQuantumState;
            }
            const q = Qubit.init(
                Complex(f64).init(@floatCast(re_a[i]), @floatCast(im_a[i])),
                Complex(f64).init(@floatCast(re_b[i]), @floatCast(im_b[i])),
            );
            if (self.nodes.getPtr(id)) |existing| {
                const previous = existing.qubit;
                try self.syncQuantumRegisterValue(id, q);
                existing.qubit = q;
                changed_nodes.appendAssumeCapacity(.{ .id = id, .previous = previous });
            } else {
                var node = try Node.init(self.allocator, id, id, q, 0.0);
                errdefer node.deinit();
                try self.addNode(node);
                changed_nodes.appendAssumeCapacity(.{ .id = id, .previous = null });
            }
        }

        for (edge_srcs, edge_tgts) |src_i64, tgt_i64| {
            if (src_i64 == -1 and tgt_i64 == -1) continue;
            const source_index = std.math.cast(usize, src_i64) orelse return error.InvalidEdgeIndex;
            const target_index = std.math.cast(usize, tgt_i64) orelse return error.InvalidEdgeIndex;
            if (source_index >= hashes.len or target_index >= hashes.len) return error.InvalidEdgeIndex;
            if (hashes[source_index] == hashes[target_index]) continue;
            const source = &id_bufs[source_index];
            const target = &id_bufs[target_index];
            const edge = Edge.initBorrowed(self.allocator, source, target, .coherent, 0.5, Complex(f64).init(0.0, 0.0), 0.0);
            try self.addEdge(source, target, edge);
            added_edges.appendAssumeCapacity(.{ .source = source, .target = target });
        }

        self.markTopologyDirty();
    }
};
