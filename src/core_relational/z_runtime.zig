const std = @import("std");
const ArrayList = std.ArrayList;
const Allocator = std.mem.Allocator;
const StringHashMap = std.StringHashMap;
const Complex = std.math.Complex;

const nsir = @import("nsir_core.zig");
const SelfSimilarRelationalGraph = nsir.SelfSimilarRelationalGraph;
const Node = nsir.Node;
const Edge = nsir.Edge;
const EdgeQuality = nsir.EdgeQuality;
const Qubit = nsir.Qubit;

const quantum = @import("quantum_logic.zig");
const RelationalQuantumLogic = quantum.RelationalQuantumLogic;
const LogicGate = quantum.LogicGate;
const QuantumState = quantum.QuantumState;
const MeasurementResult = quantum.MeasurementResult;

fn lessString(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn freeStrings(list: *ArrayList([]const u8), allocator: Allocator) void {
    for (list.items) |value| {
        allocator.free(value);
    }
    list.deinit();
    list.* = ArrayList([]const u8).init(allocator);
}

fn appendString(
    list: *ArrayList([]const u8),
    allocator: Allocator,
    value: []const u8,
) !void {
    const owned = try allocator.dupe(u8, value);
    errdefer allocator.free(owned);
    try list.append(owned);
}

fn replaceString(
    allocator: Allocator,
    destination: *?[]const u8,
    value: []const u8,
) !void {
    const replacement = try allocator.dupe(u8, value);
    if (destination.*) |previous| {
        allocator.free(previous);
    }
    destination.* = replacement;
}

fn validateState(state: QuantumState) !void {
    for (state.amplitudes) |amplitude| {
        if (!std.math.isFinite(amplitude.re) or
            !std.math.isFinite(amplitude.im))
        {
            return error.InvalidQuantumState;
        }
    }

    if (!std.math.isFinite(state.phase) or
        !std.math.isFinite(state.entanglement_degree))
    {
        return error.InvalidQuantumState;
    }

    if (state.entanglement_degree < 0.0 or
        state.entanglement_degree > 1.0)
    {
        return error.InvalidQuantumState;
    }

    const probability = state.prob0() + state.prob1();

    if (!std.math.isFinite(probability) or
        probability <= 0.0 or
        @abs(probability - 1.0) > 1e-9)
    {
        return error.InvalidQuantumState;
    }
}

fn normalizeState(state: *QuantumState) !void {
    const probability = state.prob0() + state.prob1();

    if (!std.math.isFinite(probability) or probability <= 0.0) {
        return error.InvalidQuantumState;
    }

    state.normalize();
    try validateState(state.*);
}

fn parseBoolean(value: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(value, "true") or
        std.mem.eql(u8, value, "1"))
    {
        return true;
    }

    if (std.ascii.eqlIgnoreCase(value, "false") or
        std.mem.eql(u8, value, "0"))
    {
        return false;
    }

    return null;
}

fn encodeState(value: []const u8) QuantumState {
    if (parseBoolean(value)) |boolean| {
        return QuantumState.initBasis(boolean, 0.0, 0.0);
    }

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(value, &digest, .{});

    const a = std.mem.readInt(u64, digest[0..8], .little);
    const b = std.mem.readInt(u64, digest[8..16], .little);

    const scale: f64 = 9007199254740992.0;

    const probability = @as(f64, @floatFromInt(a >> 11)) / scale;
    const phase = 2.0 * std.math.pi *
        @as(f64, @floatFromInt(b >> 11)) / scale;

    const alpha = @sqrt(1.0 - probability);
    const beta = @sqrt(probability);

    return QuantumState.init(
        alpha,
        0.0,
        beta * @cos(phase),
        beta * @sin(phase),
        phase,
        0.0,
    );
}

fn stateToQubit(state: QuantumState) Qubit {
    return Qubit.init(state.amplitudes[0], state.amplitudes[1]);
}

fn qubitToState(qubit: Qubit, phase: f64) QuantumState {
    return QuantumState.init(
        qubit.a.re,
        qubit.a.im,
        qubit.b.re,
        qubit.b.im,
        phase,
        0.0,
    );
}

fn serializeState(allocator: Allocator, state: QuantumState) ![]const u8 {
    try validateState(state);

    if (state.prob1() <= 1e-15) {
        return allocator.dupe(u8, "false");
    }

    if (state.prob0() <= 1e-15) {
        return allocator.dupe(u8, "true");
    }

    return std.fmt.allocPrint(
        allocator,
        "{{\"alpha\":[{e},{e}],\"beta\":[{e},{e}],\"phase\":{e},\"entanglement\":{e}}}",
        .{
            state.amplitudes[0].re,
            state.amplitudes[0].im,
            state.amplitudes[1].re,
            state.amplitudes[1].im,
            state.phase,
            state.entanglement_degree,
        },
    );
}

fn serializeMeasurement(
    allocator: Allocator,
    result: MeasurementResult,
) ![]const u8 {
    return std.fmt.allocPrint(
        allocator,
        "{{\"result\":{d},\"probability_zero\":{e},\"probability_one\":{e},\"collapsed_state\":{{\"alpha\":[{e},{e}],\"beta\":[{e},{e}],\"phase\":{e},\"entanglement\":{e}}}}}",
        .{
            result.result,
            result.probability_zero,
            result.probability_one,
            result.collapsed_state.amplitudes[0].re,
            result.collapsed_state.amplitudes[0].im,
            result.collapsed_state.amplitudes[1].re,
            result.collapsed_state.amplitudes[1].im,
            result.collapsed_state.phase,
            result.collapsed_state.entanglement_degree,
        },
    );
}

fn createGraph(allocator: Allocator) !*SelfSimilarRelationalGraph {
    const graph = try allocator.create(SelfSimilarRelationalGraph);
    errdefer allocator.destroy(graph);

    graph.* = try SelfSimilarRelationalGraph.init(allocator);

    return graph;
}

fn destroyGraph(
    allocator: Allocator,
    graph: *SelfSimilarRelationalGraph,
) void {
    graph.deinit();
    allocator.destroy(graph);
}

fn createLogic(allocator: Allocator) !*RelationalQuantumLogic {
    const logic = try allocator.create(RelationalQuantumLogic);
    logic.* = RelationalQuantumLogic.init(allocator);
    return logic;
}

fn destroyLogic(
    allocator: Allocator,
    logic: *RelationalQuantumLogic,
) void {
    logic.deinit();
    allocator.destroy(logic);
}

fn insertNodeOwned(
    graph: *SelfSimilarRelationalGraph,
    node: Node,
) !void {
    if (graph.nodes.contains(node.id) or
        graph.quantum_register.contains(node.id))
    {
        return error.DuplicateNode;
    }

    const allocator = graph.allocator;

    const node_key = try allocator.dupe(u8, node.id);
    errdefer allocator.free(node_key);

    const quantum_key = try allocator.dupe(u8, node.id);
    errdefer allocator.free(quantum_key);

    try graph.nodes.ensureUnusedCapacity(1);
    try graph.quantum_register.ensureUnusedCapacity(1);

    graph.nodes.putAssumeCapacity(node_key, node);
    graph.quantum_register.putAssumeCapacity(quantum_key, node.qubit);

    graph.topology_hash_dirty = true;
}

fn importNode(
    graph: *SelfSimilarRelationalGraph,
    source: *const Node,
) !void {
    if (graph.nodes.getPtr(source.id)) |existing| {
        if (!std.mem.eql(u8, existing.data, source.data)) {
            return error.NodeIdentityCollision;
        }
        return;
    }

    var node = try source.clone(graph.allocator);
    errdefer node.deinit();

    try insertNodeOwned(graph, node);
}

fn insertEdgeOwned(
    graph: *SelfSimilarRelationalGraph,
    edge: Edge,
) !void {
    const source = graph.nodes.getPtr(edge.source) orelse
        return error.SourceNodeNotFound;

    const target = graph.nodes.getPtr(edge.target) orelse
        return error.TargetNodeNotFound;

    const key = nsir.EdgeKey{
        .source = source.id,
        .target = target.id,
    };

    if (graph.edges.getPtr(key)) |list| {
        try list.append(edge);
    } else {
        var list = ArrayList(Edge).init(graph.allocator);
        errdefer list.deinit();

        try list.append(edge);
        try graph.edges.put(key, list);
    }

    graph.topology_hash_dirty = true;
}

fn insertRelation(
    graph: *SelfSimilarRelationalGraph,
    source: []const u8,
    target: []const u8,
    quality: EdgeQuality,
    weight: f64,
    correlation: Complex(f64),
    dimension: f64,
) !void {
    if (!std.math.isFinite(weight) or
        !std.math.isFinite(correlation.re) or
        !std.math.isFinite(correlation.im) or
        !std.math.isFinite(dimension) or
        dimension < 0.0)
    {
        return error.InvalidEdge;
    }

    if (graph.getEdgesConst(source, target)) |edges| {
        for (edges) |edge| {
            if (edge.quality == quality) {
                return;
            }
        }
    }

    var edge = try Edge.init(
        graph.allocator,
        source,
        target,
        quality,
        weight,
        correlation,
        dimension,
    );
    errdefer edge.deinit();

    try insertEdgeOwned(graph, edge);
}

fn mergeGraph(
    destination: *SelfSimilarRelationalGraph,
    source: *const SelfSimilarRelationalGraph,
) !void {
    if (destination == source) return;

    var node_iterator = source.nodes.iterator();

    while (node_iterator.next()) |entry| {
        try importNode(destination, entry.value_ptr);
    }

    var edge_iterator = source.edges.iterator();

    while (edge_iterator.next()) |entry| {
        for (entry.value_ptr.items) |*source_edge| {
            var edge = try source_edge.clone(destination.allocator);
            errdefer edge.deinit();

            try insertEdgeOwned(destination, edge);
        }
    }

    var entanglement_iterator = source.entanglements.iterator();

    while (entanglement_iterator.next()) |entry| {
        const a = destination.nodes.getPtr(entry.key_ptr.a) orelse
            return error.InvalidGraph;

        const b = destination.nodes.getPtr(entry.key_ptr.b) orelse
            return error.InvalidGraph;

        const key = nsir.PairKey{
            .a = a.id,
            .b = b.id,
        };

        try destination.entanglements.put(key, entry.value_ptr.*);
    }

    destination.topology_hash_dirty = true;
}

fn cloneGraph(
    allocator: Allocator,
    source: *const SelfSimilarRelationalGraph,
) !*SelfSimilarRelationalGraph {
    const graph = try createGraph(allocator);
    errdefer destroyGraph(allocator, graph);

    try mergeGraph(graph, source);

    return graph;
}

fn cloneLogic(
    allocator: Allocator,
    source: *const RelationalQuantumLogic,
) !*RelationalQuantumLogic {
    const logic = try createLogic(allocator);
    errdefer destroyLogic(allocator, logic);

    logic.coherence_threshold = source.coherence_threshold;
    logic.max_entanglement_depth = source.max_entanglement_depth;
    logic.max_states = source.max_states;

    try logic.states.appendSlice(source.states.items);

    for (source.gate_history.items) |entry| {
        var indices = ArrayList(usize).init(allocator);
        errdefer indices.deinit();

        try indices.appendSlice(entry.indices.items);

        var params: ?ArrayList(f64) = null;

        errdefer {
            if (params) |*values| {
                values.deinit();
            }
        }

        if (entry.params) |values| {
            params = ArrayList(f64).init(allocator);
            try params.?.appendSlice(values.items);
        }

        try logic.gate_history.append(.{
            .gate = entry.gate,
            .indices = indices,
            .params = params,
            .timestamp = entry.timestamp,
        });
    }

    return logic;
}

fn validateGate(
    logic: *const RelationalQuantumLogic,
    gate: LogicGate,
    indices: []const usize,
    params: ?[]const f64,
) !void {
    if (indices.len != gate.requiredQubits()) {
        return error.InvalidGateArity;
    }

    for (indices, 0..) |index, position| {
        if (index >= logic.states.items.len) {
            return error.InvalidQubitIndex;
        }

        for (indices[0..position]) |previous| {
            if (previous == index) {
                return error.DuplicateQubitIndex;
            }
        }

        try validateState(logic.states.items[index]);
    }

    if (params) |values| {
        for (values) |value| {
            if (!std.math.isFinite(value)) {
                return error.InvalidGateParameter;
            }
        }

        switch (gate) {
            .PHASE => {
                if (values.len != 1) {
                    return error.InvalidGateParameterCount;
                }
            },
            .FRACTAL_TRANSFORM => {
                if (values.len != 1) {
                    return error.InvalidGateParameterCount;
                }

                const depth = values[0];

                if (depth < 0.0 or
                    depth > 100.0 or
                    @floor(depth) != depth)
                {
                    return error.InvalidFractalDepth;
                }
            },
            else => {
                if (values.len != 0) {
                    return error.UnexpectedGateParameters;
                }
            },
        }
    }
}

fn executeGate(
    logic: *RelationalQuantumLogic,
    gate: LogicGate,
    indices: []const usize,
    params: ?[]const f64,
) !void {
    try validateGate(logic, gate, indices, params);

    var arena = std.heap.ArenaAllocator.init(logic.allocator);
    defer arena.deinit();

    const scratch = try cloneLogic(arena.allocator(), logic);

    try scratch.applyGate(gate, indices, params);

    for (scratch.states.items) |*state| {
        try normalizeState(state);
    }

    const replacement = try cloneLogic(logic.allocator, scratch);

    std.mem.swap(RelationalQuantumLogic, logic, replacement);

    destroyLogic(logic.allocator, replacement);
}

fn appendQuantumState(
    logic: *RelationalQuantumLogic,
    state: QuantumState,
) !usize {
    try validateState(state);

    if (logic.states.items.len >= logic.max_states) {
        return error.TooManyStates;
    }

    try logic.states.append(state);

    return logic.states.items.len - 1;
}

fn synchronizeNode(
    graph: *SelfSimilarRelationalGraph,
    node_id: []const u8,
    state: QuantumState,
) !void {
    try validateState(state);

    const node = graph.nodes.getPtr(node_id) orelse
        return error.NodeNotFound;

    const registered = graph.quantum_register.getPtr(node_id) orelse
        return error.MissingQuantumRegisterEntry;

    const qubit = stateToQubit(state);

    node.qubit = qubit;
    node.phase = state.phase;
    registered.* = qubit;

    graph.topology_hash_dirty = true;
}

fn stateCorrelation(a: QuantumState, b: QuantumState) Complex(f64) {
    return a.amplitudes[0].mul(b.amplitudes[0].conjugate()).add(
        a.amplitudes[1].mul(b.amplitudes[1].conjugate()),
    );
}

fn correlationWeight(correlation: Complex(f64)) f64 {
    return std.math.clamp(
        correlation.re * correlation.re +
            correlation.im * correlation.im,
        0.0,
        1.0,
    );
}

fn allocateNodeId(
    allocator: Allocator,
    name: []const u8,
    value: []const u8,
    sequence: u64,
    identity: u128,
) ![]const u8 {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});

    var buffer: [16]u8 = undefined;

    std.mem.writeInt(u128, &buffer, identity, .little);
    hash.update(&buffer);

    std.mem.writeInt(u128, &buffer, @intCast(name.len), .little);
    hash.update(&buffer);
    hash.update(name);

    std.mem.writeInt(u128, &buffer, sequence, .little);
    hash.update(&buffer);

    std.mem.writeInt(u128, &buffer, @intCast(value.len), .little);
    hash.update(&buffer);
    hash.update(value);

    var digest: [32]u8 = undefined;
    hash.final(&digest);

    return std.fmt.allocPrint(
        allocator,
        "{s}",
        .{std.fmt.fmtSliceHexLower(&digest)},
    );
}

fn randomIdentity() u128 {
    return std.crypto.random.int(u128);
}

fn formatGate(
    allocator: Allocator,
    gate: LogicGate,
    indices: []const usize,
    params: ?[]const f64,
) ![]const u8 {
    var output = ArrayList(u8).init(allocator);
    errdefer output.deinit();

    const writer = output.writer();

    try writer.print("{{\"gate\":\"{s}\",\"indices\":[", .{gate.toString()});

    for (indices, 0..) |index, position| {
        if (position != 0) try writer.writeByte(',');
        try writer.print("{d}", .{index});
    }

    try writer.writeAll("],\"params\":");

    if (params) |values| {
        try writer.writeByte('[');

        for (values, 0..) |value, position| {
            if (position != 0) try writer.writeByte(',');
            try writer.print("{e}", .{value});
        }

        try writer.writeByte(']');
    } else {
        try writer.writeAll("null");
    }

    try writer.writeByte('}');

    return output.toOwnedSlice();
}

pub const HistoryEntryType = enum(u8) {
    assign = 0,
    transform = 1,
    relate = 2,
    measure = 3,
    entangle = 4,

    pub fn toString(self: HistoryEntryType) []const u8 {
        return @tagName(self);
    }
};

pub const HistoryEntry = struct {
    entry_type: HistoryEntryType,
    value: []const u8,
    timestamp: i128,
    allocator: Allocator,
    active: bool = true,

    const Self = @This();

    pub fn init(
        allocator: Allocator,
        entry_type: HistoryEntryType,
        value: []const u8,
    ) !Self {
        return .{
            .entry_type = entry_type,
            .value = try allocator.dupe(u8, value),
            .timestamp = std.time.nanoTimestamp(),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        if (!self.active) return;

        self.allocator.free(self.value);
        self.value = "";
        self.active = false;
    }

    pub fn clone(self: *const Self, allocator: Allocator) !Self {
        if (!self.active) return error.DestroyedHistoryEntry;

        var result = try Self.init(
            allocator,
            self.entry_type,
            self.value,
        );

        result.timestamp = self.timestamp;

        return result;
    }
};

pub const ExecutionAction = enum(u8) {
    create_variable = 0,
    delete_variable = 1,
    relational_operation = 2,
    entangle_variables = 3,
    propagate_information = 4,
    fractal_transform = 5,
    measure = 6,
    quantum_circuit = 7,
    relational_expression = 8,
    global_gate = 9,
    global_initialize = 10,
    global_measure = 11,

    pub fn toString(self: ExecutionAction) []const u8 {
        return @tagName(self);
    }
};

pub const ExecutionHistoryEntry = struct {
    action: ExecutionAction,
    primary_target: []const u8,
    secondary_targets: ArrayList([]const u8),
    operation_type: ?[]const u8,
    result_value: ?[]const u8,
    result_int: ?i32,
    result_float: ?f64,
    measurement: ?MeasurementResult,
    timestamp: i128,
    allocator: Allocator,
    active: bool = true,

    const Self = @This();

    pub fn init(
        allocator: Allocator,
        action: ExecutionAction,
        primary_target: []const u8,
    ) !Self {
        return .{
            .action = action,
            .primary_target = try allocator.dupe(u8, primary_target),
            .secondary_targets = ArrayList([]const u8).init(allocator),
            .operation_type = null,
            .result_value = null,
            .result_int = null,
            .result_float = null,
            .measurement = null,
            .timestamp = std.time.nanoTimestamp(),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        if (!self.active) return;

        self.allocator.free(self.primary_target);
        freeStrings(&self.secondary_targets, self.allocator);

        if (self.operation_type) |value| {
            self.allocator.free(value);
        }

        if (self.result_value) |value| {
            self.allocator.free(value);
        }

        self.primary_target = "";
        self.operation_type = null;
        self.result_value = null;
        self.result_int = null;
        self.result_float = null;
        self.measurement = null;
        self.active = false;
    }

    pub fn addSecondaryTarget(self: *Self, target: []const u8) !void {
        if (!self.active) return error.DestroyedHistoryEntry;

        try appendString(
            &self.secondary_targets,
            self.allocator,
            target,
        );
    }

    pub fn setOperationType(self: *Self, value: []const u8) !void {
        if (!self.active) return error.DestroyedHistoryEntry;

        try replaceString(
            self.allocator,
            &self.operation_type,
            value,
        );
    }

    pub fn setResultValue(self: *Self, value: []const u8) !void {
        if (!self.active) return error.DestroyedHistoryEntry;

        try replaceString(
            self.allocator,
            &self.result_value,
            value,
        );
    }

    pub fn setResultInt(self: *Self, value: i32) void {
        std.debug.assert(self.active);
        self.result_int = value;
    }

    pub fn setResultFloat(self: *Self, value: f64) void {
        std.debug.assert(self.active);
        self.result_float = value;
    }

    pub fn setMeasurement(self: *Self, value: MeasurementResult) !void {
        if (!self.active) return error.DestroyedHistoryEntry;

        const encoded = try serializeMeasurement(self.allocator, value);
        defer self.allocator.free(encoded);

        try self.setResultValue(encoded);

        self.result_int = value.result;
        self.result_float = value.probability_zero;
        self.measurement = value;
    }

    pub fn clone(self: *const Self, allocator: Allocator) !Self {
        if (!self.active) return error.DestroyedHistoryEntry;

        var result = try Self.init(
            allocator,
            self.action,
            self.primary_target,
        );
        errdefer result.deinit();

        result.timestamp = self.timestamp;
        result.result_int = self.result_int;
        result.result_float = self.result_float;
        result.measurement = self.measurement;

        for (self.secondary_targets.items) |target| {
            try result.addSecondaryTarget(target);
        }

        if (self.operation_type) |value| {
            try result.setOperationType(value);
        }

        if (self.result_value) |value| {
            try result.setResultValue(value);
        }

        return result;
    }
};

pub const ZVariable = struct {
    name: []const u8,
    graph: *SelfSimilarRelationalGraph,
    logic: *RelationalQuantumLogic,
    history: ArrayList(HistoryEntry),
    creation_order: ArrayList([]const u8),
    state_nodes: ArrayList(?[]const u8),
    allocator: Allocator,
    identity: u128,
    sequence: u64,
    current_state_index: ?usize,

    const Self = @This();

    pub fn init(allocator: Allocator, name: []const u8) !*Self {
        if (name.len == 0) return error.InvalidVariableName;

        const self = try allocator.create(Self);
        errdefer allocator.destroy(self);

        const graph = try createGraph(allocator);
        errdefer destroyGraph(allocator, graph);

        const logic = try createLogic(allocator);
        errdefer destroyLogic(allocator, logic);

        const name_copy = try allocator.dupe(u8, name);
        errdefer allocator.free(name_copy);

        self.* = .{
            .name = name_copy,
            .graph = graph,
            .logic = logic,
            .history = ArrayList(HistoryEntry).init(allocator),
            .creation_order = ArrayList([]const u8).init(allocator),
            .state_nodes = ArrayList(?[]const u8).init(allocator),
            .allocator = allocator,
            .identity = randomIdentity(),
            .sequence = 0,
            .current_state_index = null,
        };

        return self;
    }

    pub fn initWithValue(
        allocator: Allocator,
        name: []const u8,
        value: []const u8,
    ) !*Self {
        const self = try Self.init(allocator, name);
        errdefer self.deinit();

        try self.assign(value);

        return self;
    }

    pub fn deinit(self: *Self) void {
        const allocator = self.allocator;

        self.clearHistory();
        self.history.deinit();

        for (self.state_nodes.items) |node_id| {
            if (node_id) |id| allocator.free(id);
        }

        self.state_nodes.deinit();

        freeStrings(&self.creation_order, allocator);

        destroyGraph(allocator, self.graph);
        destroyLogic(allocator, self.logic);

        allocator.free(self.name);
        allocator.destroy(self);
    }

    pub fn clone(self: *const Self, allocator: Allocator) !*Self {
        const result = try Self.init(allocator, self.name);
        errdefer result.deinit();

        const graph = try cloneGraph(allocator, self.graph);
        destroyGraph(allocator, result.graph);
        result.graph = graph;

        const logic = try cloneLogic(allocator, self.logic);
        destroyLogic(allocator, result.logic);
        result.logic = logic;

        result.identity = self.identity;
        result.sequence = self.sequence;
        result.current_state_index = self.current_state_index;

        for (self.creation_order.items) |id| {
            try appendString(&result.creation_order, allocator, id);
        }

        for (self.state_nodes.items) |node_id| {
            const copy = if (node_id) |id|
                try allocator.dupe(u8, id)
            else
                null;

            errdefer {
                if (copy) |id| allocator.free(id);
            }

            try result.state_nodes.append(copy);
        }

        for (self.history.items) |*entry| {
            var copy = try entry.clone(allocator);
            errdefer copy.deinit();

            try result.history.append(copy);
        }

        return result;
    }

    fn commit(self: *Self, replacement: *Self) void {
        std.mem.swap(Self, self, replacement);
        replacement.deinit();
    }

    fn addHistory(
        self: *Self,
        entry_type: HistoryEntryType,
        value: []const u8,
    ) !void {
        var entry = try HistoryEntry.init(
            self.allocator,
            entry_type,
            value,
        );
        errdefer entry.deinit();

        try self.history.append(entry);
    }

    fn bindState(
        self: *Self,
        index: usize,
        node_id: []const u8,
    ) !void {
        if (index >= self.logic.stateCount()) {
            return error.InvalidQubitIndex;
        }

        while (self.state_nodes.items.len <= index) {
            try self.state_nodes.append(null);
        }

        const copy = try self.allocator.dupe(u8, node_id);

        if (self.state_nodes.items[index]) |previous| {
            self.allocator.free(previous);
        }

        self.state_nodes.items[index] = copy;
    }

    fn addValueNode(
        self: *Self,
        value: []const u8,
        state: QuantumState,
        state_index: usize,
    ) !void {
        try validateState(state);

        if (self.sequence == std.math.maxInt(u64)) {
            return error.SequenceOverflow;
        }

        const id = try allocateNodeId(
            self.allocator,
            self.name,
            value,
            self.sequence,
            self.identity,
        );
        defer self.allocator.free(id);

        const previous = self.getLatestNodeId();

        var node = try Node.init(
            self.allocator,
            id,
            value,
            stateToQubit(state),
            state.phase,
        );

        {
            errdefer node.deinit();

            try insertNodeOwned(self.graph, node);
        }

        if (previous) |previous_id| {
            const previous_qubit = self.graph.getQuantumState(previous_id) orelse
                return error.MissingQuantumState;

            const previous_state = qubitToState(previous_qubit, 0.0);
            const correlation = stateCorrelation(state, previous_state);

            try insertRelation(
                self.graph,
                id,
                previous_id,
                .coherent,
                correlationWeight(correlation),
                correlation,
                0.0,
            );
        }

        try appendString(&self.creation_order, self.allocator, id);
        try self.bindState(state_index, id);

        self.current_state_index = state_index;
        self.sequence += 1;
    }

    fn assignInternal(self: *Self, value: []const u8) !void {
        const state = encodeState(value);
        const index = try appendQuantumState(self.logic, state);

        try self.addValueNode(value, state, index);
        try self.addHistory(.assign, value);
    }

    pub fn assign(self: *Self, value: []const u8) !void {
        const replacement = try self.clone(self.allocator);
        errdefer replacement.deinit();

        try replacement.assignInternal(value);

        self.commit(replacement);
    }

    pub fn getValue(self: *const Self) ?[]const u8 {
        const id = self.getLatestNodeId() orelse return null;

        return self.graph.decodeInformation(id);
    }

    pub fn getValueOwned(
        self: *const Self,
        allocator: Allocator,
    ) !?[]const u8 {
        const value = self.getValue() orelse return null;

        return try allocator.dupe(u8, value);
    }

    pub fn getLatestNodeId(self: *const Self) ?[]const u8 {
        if (self.creation_order.items.len == 0) return null;

        return self.creation_order.items[
            self.creation_order.items.len - 1
        ];
    }

    pub fn getLatestNodeIdOwned(
        self: *const Self,
        allocator: Allocator,
    ) !?[]const u8 {
        const id = self.getLatestNodeId() orelse return null;

        return try allocator.dupe(u8, id);
    }

    pub fn getCurrentState(self: *const Self) ?QuantumState {
        const index = self.current_state_index orelse return null;

        return self.logic.getState(index);
    }

    fn addRelatedNode(
        self: *Self,
        other: *const Self,
        relationship_type: EdgeQuality,
    ) !void {
        const source_id = self.getLatestNodeId() orelse
            return error.UninitializedVariable;

        const target_id = other.getLatestNodeId() orelse
            return error.UninitializedVariable;

        const source_state = self.getCurrentState() orelse
            return error.MissingQuantumState;

        const target_state = other.getCurrentState() orelse
            return error.MissingQuantumState;

        const target_node = other.graph.nodes.getPtr(target_id) orelse
            return error.NodeNotFound;

        try importNode(self.graph, target_node);

        const correlation = stateCorrelation(source_state, target_state);

        try insertRelation(
            self.graph,
            source_id,
            target_id,
            relationship_type,
            correlationWeight(correlation),
            correlation,
            self.getFractalDimension(),
        );

        if (relationship_type == .entangled) {
            if (std.mem.eql(u8, source_id, target_id)) {
                return error.SelfEntanglement;
            }

            const source_node = self.graph.nodes.getPtr(source_id).?;
            const target_graph_node = self.graph.nodes.getPtr(target_id).?;

            const ordered = std.mem.lessThan(
                u8,
                source_node.id,
                target_graph_node.id,
            );

            const pair = nsir.PairKey{
                .a = if (ordered) source_node.id else target_graph_node.id,
                .b = if (ordered) target_graph_node.id else source_node.id,
            };

            try self.graph.entanglements.put(
                pair,
                nsir.TwoQubit.initBellPhiPlus(),
            );

            self.graph.topology_hash_dirty = true;

            const source_index = self.current_state_index.?;

            const target_index = blk: {
                for (self.state_nodes.items, 0..) |bound, index| {
                    if (bound) |bound_id| {
                        if (std.mem.eql(u8, bound_id, target_id)) {
                            break :blk index;
                        }
                    }
                }

                const index = try appendQuantumState(
                    self.logic,
                    target_state,
                );

                try self.bindState(index, target_id);

                break :blk index;
            };

            try self.logic.entangle(source_index, target_index);

            try validateState(self.logic.states.items[source_index]);
            try validateState(self.logic.states.items[target_index]);

            try synchronizeNode(
                self.graph,
                source_id,
                self.logic.states.items[source_index],
            );

            try synchronizeNode(
                self.graph,
                target_id,
                self.logic.states.items[target_index],
            );
        }

        const description = try std.fmt.allocPrint(
            self.allocator,
            "{s}:{s}:{s}",
            .{
                relationship_type.toString(),
                source_id,
                target_id,
            },
        );
        defer self.allocator.free(description);

        try self.addHistory(
            if (relationship_type == .entangled) .entangle else .relate,
            description,
        );
    }

    pub fn relateTo(
        self: *Self,
        other: *const Self,
        relationship_type: EdgeQuality,
    ) !void {
        if (self == other and relationship_type == .entangled) {
            return error.SelfEntanglement;
        }

        const replacement = try self.clone(self.allocator);
        errdefer replacement.deinit();

        try replacement.addRelatedNode(other, relationship_type);

        self.commit(replacement);
    }

    fn transformIndicesInternal(
        self: *Self,
        gate: LogicGate,
        indices: []const usize,
        params: ?[]const f64,
    ) !void {
        const previous_count = self.logic.stateCount();

        try executeGate(self.logic, gate, indices, params);

        for (self.state_nodes.items, 0..) |node_id, index| {
            if (node_id) |id| {
                const state = self.logic.getState(index) orelse
                    return error.InvalidStateBinding;

                try synchronizeNode(self.graph, id, state);
            }
        }

        if (self.logic.stateCount() > previous_count) {
            const index = self.logic.stateCount() - 1;
            const state = self.logic.states.items[index];

            const value = try serializeState(self.allocator, state);
            defer self.allocator.free(value);

            try self.addValueNode(value, state, index);
        }

        const description = try formatGate(
            self.allocator,
            gate,
            indices,
            params,
        );
        defer self.allocator.free(description);

        try self.addHistory(.transform, description);
    }

    pub fn transformIndices(
        self: *Self,
        gate: LogicGate,
        indices: []const usize,
        params: ?[]const f64,
    ) !void {
        const replacement = try self.clone(self.allocator);
        errdefer replacement.deinit();

        try replacement.transformIndicesInternal(gate, indices, params);

        self.commit(replacement);
    }

    pub fn transform(
        self: *Self,
        gate: LogicGate,
        params: ?[]const f64,
    ) !void {
        const current = self.current_state_index orelse
            return error.UninitializedVariable;

        const count = gate.requiredQubits();

        if (count != 1) {
            return error.ExplicitQubitIndicesRequired;
        }

        const indices = [_]usize{current};

        try self.transformIndices(gate, &indices, params);
    }

    fn measureInternal(self: *Self) !MeasurementResult {
        const index = self.current_state_index orelse
            return error.UninitializedVariable;

        const state = self.logic.getState(index) orelse
            return error.InvalidQubitIndex;

        try validateState(state);

        const result = self.logic.measure(index);

        try validateState(result.collapsed_state);

        const id = self.getLatestNodeId() orelse
            return error.NodeNotFound;

        try synchronizeNode(self.graph, id, result.collapsed_state);

        const description = try serializeMeasurement(
            self.allocator,
            result,
        );
        defer self.allocator.free(description);

        try self.addHistory(.measure, description);

        return result;
    }

    pub fn measure(self: *Self) !MeasurementResult {
        const replacement = try self.clone(self.allocator);
        errdefer replacement.deinit();

        const result = try replacement.measureInternal();

        self.commit(replacement);

        return result;
    }

    pub fn getTopologySignature(self: *const Self) ![]const u8 {
        return self.graph.getTopologyHashHex();
    }

    pub fn getFractalDimension(self: *const Self) f64 {
        var mean: f64 = 0.0;
        var count: usize = 0;

        var iterator = self.graph.edges.iterator();

        while (iterator.next()) |entry| {
            for (entry.value_ptr.items) |edge| {
                const value = edge.fractal_dimension;

                if (!std.math.isFinite(value) or value <= 0.0) {
                    continue;
                }

                count += 1;

                mean += (value - mean) /
                    @as(f64, @floatFromInt(count));
            }
        }

        return if (count == 0) 0.0 else mean;
    }

    pub fn historyCount(self: *const Self) usize {
        return self.history.items.len;
    }

    pub fn getHistoryEntry(
        self: *const Self,
        index: usize,
    ) !?HistoryEntry {
        if (index >= self.history.items.len) return null;

        return try self.history.items[index].clone(self.allocator);
    }

    pub fn clearHistory(self: *Self) void {
        for (self.history.items) |*entry| {
            entry.deinit();
        }

        self.history.clearRetainingCapacity();
    }

    pub fn copyStatesFrom(self: *Self, other: *const Self) !void {
        const replacement = try self.clone(self.allocator);
        errdefer replacement.deinit();

        const source_states = other.logic.states.items;

        if (source_states.len >
            replacement.logic.max_states -| replacement.logic.stateCount())
        {
            return error.TooManyStates;
        }

        try replacement.logic.states.ensureUnusedCapacity(source_states.len);
        try replacement.state_nodes.ensureUnusedCapacity(source_states.len);

        for (source_states) |state| {
            try validateState(state);
        }

        for (source_states) |state| {
            replacement.logic.states.appendAssumeCapacity(state);
            replacement.state_nodes.appendAssumeCapacity(null);
        }

        self.commit(replacement);
    }
};

pub const RelationalOperationType = enum(u8) {
    op_and = 0,
    op_or = 1,
    op_xor = 2,
    op_entangle = 3,

    pub fn toString(self: RelationalOperationType) []const u8 {
        return switch (self) {
            .op_and => "and",
            .op_or => "or",
            .op_xor => "xor",
            .op_entangle => "entangle",
        };
    }

    pub fn fromString(value: []const u8) ?RelationalOperationType {
        inline for (std.meta.fields(RelationalOperationType)) |field| {
            const operation: RelationalOperationType = @enumFromInt(
                field.value,
            );

            if (std.ascii.eqlIgnoreCase(value, operation.toString())) {
                return operation;
            }
        }

        return null;
    }

    pub fn toGate(self: RelationalOperationType) ?LogicGate {
        return switch (self) {
            .op_and => .RELATIONAL_AND,
            .op_or => .RELATIONAL_OR,
            .op_xor => .RELATIONAL_XOR,
            .op_entangle => null,
        };
    }
};

fn basisBoolean(state: QuantumState) ?bool {
    if (state.prob1() <= 1e-15) return false;
    if (state.prob0() <= 1e-15) return true;

    return null;
}

fn evaluateStates(
    allocator: Allocator,
    left: QuantumState,
    right: QuantumState,
    operation: RelationalOperationType,
) !QuantumState {
    try validateState(left);
    try validateState(right);

    if (operation != .op_entangle) {
        if (basisBoolean(left)) |a| {
            if (basisBoolean(right)) |b| {
                const value = switch (operation) {
                    .op_and => a and b,
                    .op_or => a or b,
                    .op_xor => a != b,
                    .op_entangle => unreachable,
                };

                return QuantumState.initBasis(value, 0.0, 0.0);
            }
        }
    }

    const logic = try createLogic(allocator);
    defer destroyLogic(allocator, logic);

    _ = try appendQuantumState(logic, left);
    _ = try appendQuantumState(logic, right);

    if (operation.toGate()) |gate| {
        const indices = [_]usize{ 0, 1 };

        try executeGate(logic, gate, &indices, null);

        if (logic.stateCount() != 3) {
            return error.MissingRelationalResult;
        }

        return logic.states.items[2];
    }

    return error.EntanglementRequiresNamedVariables;
}

pub const VariableState = struct {
    name: []const u8,
    value: ?[]const u8,
    node_count: usize,
    edge_count: usize,
    fractal_dimension: f64,
    topology_hash: []const u8,
    state_count: usize,
    history_count: usize,
    quantum_state: ?QuantumState,
};

pub const SystemState = struct {
    variable_count: usize,
    total_nodes: usize,
    total_edges: usize,
    average_fractal_dimension: f64,
    execution_history_length: usize,
    global_node_count: usize,
    global_edge_count: usize,
    global_qubit_count: usize,
    variables: ArrayList(VariableState),
    allocator: Allocator,
    active: bool = true,

    const Self = @This();

    pub fn init(allocator: Allocator) Self {
        return .{
            .variable_count = 0,
            .total_nodes = 0,
            .total_edges = 0,
            .average_fractal_dimension = 0.0,
            .execution_history_length = 0,
            .global_node_count = 0,
            .global_edge_count = 0,
            .global_qubit_count = 0,
            .variables = ArrayList(VariableState).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        if (!self.active) return;

        for (self.variables.items) |state| {
            self.allocator.free(state.name);

            if (state.value) |value| {
                self.allocator.free(value);
            }

            self.allocator.free(state.topology_hash);
        }

        self.variables.deinit();
        self.variables = ArrayList(VariableState).init(self.allocator);
        self.active = false;
    }
};

pub const GateSpec = struct {
    gate_name: []const u8,
    indices: []const usize,
    params: ?[]const f64,
};

const ExpressionOperator = enum {
    logical_not,
    logical_and,
    logical_xor,
    logical_or,
    entangle,
    left_parenthesis,

    fn precedence(self: ExpressionOperator) u8 {
        return switch (self) {
            .logical_not => 4,
            .logical_and => 3,
            .logical_xor => 2,
            .logical_or => 1,
            .entangle => 0,
            .left_parenthesis => 0,
        };
    }

    fn fromString(value: []const u8) ?ExpressionOperator {
        if (std.ascii.eqlIgnoreCase(value, "not")) {
            return .logical_not;
        }

        const operation = RelationalOperationType.fromString(value) orelse
            return null;

        return switch (operation) {
            .op_and => .logical_and,
            .op_or => .logical_or,
            .op_xor => .logical_xor,
            .op_entangle => .entangle,
        };
    }
};

const ExpressionValue = struct {
    state: QuantumState,
    name: ?[]const u8,
};

const EntanglementRequest = struct {
    left: []const u8,
    right: []const u8,
};

fn applyExpressionOperator(
    allocator: Allocator,
    values: *ArrayList(ExpressionValue),
    requests: *ArrayList(EntanglementRequest),
    operator: ExpressionOperator,
) !void {
    if (operator == .logical_not) {
        if (values.items.len == 0) {
            return error.MissingOperand;
        }

        const operand = &values.items[values.items.len - 1];

        std.mem.swap(
            Complex(f64),
            &operand.state.amplitudes[0],
            &operand.state.amplitudes[1],
        );

        operand.name = null;

        try validateState(operand.state);

        return;
    }

    if (operator == .left_parenthesis) {
        return error.UnbalancedParentheses;
    }

    if (values.items.len < 2) {
        return error.MissingOperand;
    }

    const right = values.items[values.items.len - 1];
    const left = values.items[values.items.len - 2];

    const state = switch (operator) {
        .logical_and => try evaluateStates(
            allocator,
            left.state,
            right.state,
            .op_and,
        ),
        .logical_or => try evaluateStates(
            allocator,
            left.state,
            right.state,
            .op_or,
        ),
        .logical_xor => try evaluateStates(
            allocator,
            left.state,
            right.state,
            .op_xor,
        ),
        .entangle => blk: {
            const left_name = left.name orelse
                return error.EntanglementRequiresNamedVariables;

            const right_name = right.name orelse
                return error.EntanglementRequiresNamedVariables;

            if (std.mem.eql(u8, left_name, right_name)) {
                return error.SelfEntanglement;
            }

            try requests.append(.{
                .left = left_name,
                .right = right_name,
            });

            break :blk QuantumState.initBasis(true, 0.0, 0.0);
        },
        else => return error.InvalidOperator,
    };

    values.items.len -= 2;

    values.appendAssumeCapacity(.{
        .state = state,
        .name = null,
    });
}

pub const ZRuntime = struct {
    variables: StringHashMap(*ZVariable),
    global_graph: *SelfSimilarRelationalGraph,
    global_logic: *RelationalQuantumLogic,
    execution_history: ArrayList(ExecutionHistoryEntry),
    allocator: Allocator,

    const Self = @This();

    pub fn init(allocator: Allocator) !*Self {
        const self = try allocator.create(Self);
        errdefer allocator.destroy(self);

        const graph = try createGraph(allocator);
        errdefer destroyGraph(allocator, graph);

        const logic = try createLogic(allocator);
        errdefer destroyLogic(allocator, logic);

        self.* = .{
            .variables = StringHashMap(*ZVariable).init(allocator),
            .global_graph = graph,
            .global_logic = logic,
            .execution_history = ArrayList(ExecutionHistoryEntry).init(
                allocator,
            ),
            .allocator = allocator,
        };

        return self;
    }

    pub fn deinit(self: *Self) void {
        const allocator = self.allocator;

        self.destroyVariables();
        self.variables.deinit();

        self.clearExecutionHistory();
        self.execution_history.deinit();

        destroyGraph(allocator, self.global_graph);
        destroyLogic(allocator, self.global_logic);

        allocator.destroy(self);
    }

    fn destroyVariables(self: *Self) void {
        var iterator = self.variables.iterator();

        while (iterator.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.*.deinit();
        }

        self.variables.clearRetainingCapacity();
    }

    fn clone(self: *const Self) !*Self {
        const replacement = try Self.init(self.allocator);
        errdefer replacement.deinit();

        const graph = try cloneGraph(self.allocator, self.global_graph);
        destroyGraph(self.allocator, replacement.global_graph);
        replacement.global_graph = graph;

        const logic = try cloneLogic(self.allocator, self.global_logic);
        destroyLogic(self.allocator, replacement.global_logic);
        replacement.global_logic = logic;

        var iterator = self.variables.iterator();

        while (iterator.next()) |entry| {
            const variable = try entry.value_ptr.*.clone(self.allocator);
            errdefer variable.deinit();

            const name = try self.allocator.dupe(u8, entry.key_ptr.*);
            errdefer self.allocator.free(name);

            try replacement.variables.put(name, variable);
        }

        for (self.execution_history.items) |*entry| {
            var copy = try entry.clone(self.allocator);
            errdefer copy.deinit();

            try replacement.execution_history.append(copy);
        }

        return replacement;
    }

    fn refreshGraph(self: *Self) !void {
        const replacement = try createGraph(self.allocator);
        errdefer destroyGraph(self.allocator, replacement);

        var names = try self.getAllVariableNames(self.allocator);
        defer freeStrings(&names, self.allocator);

        for (names.items) |name| {
            const variable = self.variables.get(name) orelse
                return error.VariableNotFound;

            try mergeGraph(replacement, variable.graph);
        }

        for (names.items) |name| {
            const variable = self.variables.get(name).?;

            const id = variable.getLatestNodeId() orelse continue;
            const state = variable.getCurrentState() orelse continue;

            try synchronizeNode(replacement, id, state);
        }

        destroyGraph(self.allocator, self.global_graph);
        self.global_graph = replacement;
    }

    fn commit(self: *Self, replacement: *Self) void {
        var iterator = replacement.variables.iterator();

        while (iterator.next()) |entry| {
            if (self.variables.get(entry.key_ptr.*)) |existing| {
                const staged = entry.value_ptr.*;

                std.mem.swap(ZVariable, existing, staged);

                entry.value_ptr.* = existing;

                const old_entry = self.variables.getPtr(entry.key_ptr.*).?;
                old_entry.* = staged;
            }
        }

        std.mem.swap(Self, self, replacement);
        replacement.deinit();
    }

    fn appendHistory(
        self: *Self,
        entry: ExecutionHistoryEntry,
    ) !void {
        try self.execution_history.append(entry);
    }

    fn createVariableInternal(
        self: *Self,
        name: []const u8,
        initial_value: ?[]const u8,
    ) !*ZVariable {
        if (name.len == 0) return error.InvalidVariableName;

        const variable = if (initial_value) |value|
            try ZVariable.initWithValue(self.allocator, name, value)
        else
            try ZVariable.init(self.allocator, name);

        errdefer variable.deinit();

        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .create_variable,
            name,
        );
        errdefer history.deinit();

        if (initial_value) |value| {
            try history.setResultValue(value);
        }

        try self.variables.ensureUnusedCapacity(1);
        try self.execution_history.ensureUnusedCapacity(1);

        if (self.variables.fetchRemove(name)) |previous| {
            self.allocator.free(previous.key);
            previous.value.deinit();
        }

        self.variables.putAssumeCapacity(key, variable);
        self.execution_history.appendAssumeCapacity(history);

        return variable;
    }

    pub fn createVariable(
        self: *Self,
        name: []const u8,
        initial_value: ?[]const u8,
    ) !*ZVariable {
        const stable_name = try self.allocator.dupe(u8, name);
        defer self.allocator.free(stable_name);

        const replacement = try self.clone();
        errdefer replacement.deinit();

        _ = try replacement.createVariableInternal(
            stable_name,
            initial_value,
        );

        try replacement.refreshGraph();

        self.commit(replacement);

        return self.variables.get(stable_name).?;
    }

    pub fn getVariable(self: *Self, name: []const u8) ?*ZVariable {
        return self.variables.get(name);
    }

    pub fn getVariableConst(
        self: *const Self,
        name: []const u8,
    ) ?*const ZVariable {
        return self.variables.get(name);
    }

    pub fn deleteVariable(self: *Self, name: []const u8) !bool {
        if (!self.variables.contains(name)) return false;

        const stable_name = try self.allocator.dupe(u8, name);
        defer self.allocator.free(stable_name);

        const replacement = try self.clone();
        errdefer replacement.deinit();

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .delete_variable,
            stable_name,
        );

        {
            errdefer history.deinit();

            try replacement.appendHistory(history);
        }

        const removed = replacement.variables.fetchRemove(
            stable_name,
        ) orelse return error.VariableNotFound;

        defer {
            replacement.allocator.free(removed.key);
            removed.value.deinit();
        }

        var iterator = replacement.variables.iterator();

        while (iterator.next()) |entry| {
            const variable = entry.value_ptr.*;

            for (removed.value.creation_order.items) |id| {
                if (variable.graph.nodes.contains(id)) {
                    try variable.graph.removeNode(id);
                }

                for (variable.state_nodes.items) |*bound| {
                    if (bound.*) |bound_id| {
                        if (std.mem.eql(u8, bound_id, id)) {
                            variable.allocator.free(bound_id);
                            bound.* = null;
                        }
                    }
                }
            }
        }

        try replacement.refreshGraph();

        self.commit(replacement);

        return true;
    }

    fn allocateResultName(
        self: *const Self,
        left: []const u8,
        operation: RelationalOperationType,
        right: []const u8,
    ) ![]const u8 {
        const base = try std.fmt.allocPrint(
            self.allocator,
            "{d}:{s}:{s}:{d}:{s}",
            .{
                left.len,
                left,
                operation.toString(),
                right.len,
                right,
            },
        );

        if (!self.variables.contains(base)) {
            return base;
        }

        defer self.allocator.free(base);

        var suffix: usize = 1;

        while (true) {
            const candidate = try std.fmt.allocPrint(
                self.allocator,
                "{s}#{d}",
                .{ base, suffix },
            );

            if (!self.variables.contains(candidate)) {
                return candidate;
            }

            self.allocator.free(candidate);

            suffix = std.math.add(usize, suffix, 1) catch
                return error.IdentifierOverflow;
        }
    }

    fn entangleInternal(
        self: *Self,
        left_name: []const u8,
        right_name: []const u8,
    ) !void {
        const left = self.variables.get(left_name) orelse
            return error.VariableNotFound;

        const right = self.variables.get(right_name) orelse
            return error.VariableNotFound;

        if (left == right) return error.SelfEntanglement;

        const left_original = try left.clone(self.allocator);
        defer left_original.deinit();

        const right_original = try right.clone(self.allocator);
        defer right_original.deinit();

        try left.addRelatedNode(right_original, .entangled);
        try right.addRelatedNode(left_original, .entangled);

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .entangle_variables,
            left_name,
        );
        errdefer history.deinit();

        try history.addSecondaryTarget(right_name);
        try history.setResultValue("true");
        try self.appendHistory(history);
    }

    pub fn relationalOperation(
        self: *Self,
        left_name: []const u8,
        right_name: []const u8,
        operation: RelationalOperationType,
    ) !?*ZVariable {
        if (!self.variables.contains(left_name) or
            !self.variables.contains(right_name))
        {
            return null;
        }

        const replacement = try self.clone();
        errdefer replacement.deinit();

        const left = replacement.variables.get(left_name).?;
        const right = replacement.variables.get(right_name).?;

        const left_state = left.getCurrentState() orelse
            return error.UninitializedVariable;

        const right_state = right.getCurrentState() orelse
            return error.UninitializedVariable;

        const result_name = try replacement.allocateResultName(
            left_name,
            operation,
            right_name,
        );
        defer self.allocator.free(result_name);

        const state = if (operation == .op_entangle) blk: {
            try replacement.entangleInternal(left_name, right_name);

            break :blk QuantumState.initBasis(true, 0.0, 0.0);
        } else try evaluateStates(
            self.allocator,
            left_state,
            right_state,
            operation,
        );

        const value = try serializeState(self.allocator, state);
        defer self.allocator.free(value);

        const result = try replacement.createVariableInternal(
            result_name,
            null,
        );

        const index = try appendQuantumState(result.logic, state);

        try result.addValueNode(value, state, index);
        try result.addHistory(.assign, value);

        try result.addRelatedNode(left, .coherent);
        try result.addRelatedNode(right, .coherent);

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .relational_operation,
            result_name,
        );

        {
            errdefer history.deinit();

            try history.setOperationType(operation.toString());
            try history.addSecondaryTarget(left_name);
            try history.addSecondaryTarget(right_name);
            try history.setResultValue(value);
            try replacement.appendHistory(history);
        }

        try replacement.refreshGraph();

        self.commit(replacement);

        return self.variables.get(result_name).?;
    }

    pub fn entangleVariables(
        self: *Self,
        left_name: []const u8,
        right_name: []const u8,
    ) !bool {
        if (!self.variables.contains(left_name) or
            !self.variables.contains(right_name))
        {
            return false;
        }

        const replacement = try self.clone();
        errdefer replacement.deinit();

        try replacement.entangleInternal(left_name, right_name);
        try replacement.refreshGraph();

        self.commit(replacement);

        return true;
    }

    pub fn propagateInformation(
        self: *Self,
        source_var_name: []const u8,
        depth: usize,
    ) !ArrayList([]const u8) {
        if (!self.variables.contains(source_var_name)) {
            return error.VariableNotFound;
        }

        const replacement = try self.clone();
        errdefer replacement.deinit();

        try replacement.refreshGraph();

        const source = replacement.variables.get(source_var_name).?;

        const source_id = source.getLatestNodeId() orelse
            return error.UninitializedVariable;

        const source_state = source.getCurrentState() orelse
            return error.MissingQuantumState;

        var affected = ArrayList([]const u8).init(self.allocator);
        errdefer freeStrings(&affected, self.allocator);

        var reached = try replacement.global_graph.propagateInformation(
            source_id,
            depth,
        );

        defer {
            for (reached.items) |id| {
                replacement.global_graph.allocator.free(id);
            }

            reached.deinit();
        }

        var reached_set = StringHashMap(void).init(self.allocator);
        defer reached_set.deinit();

        for (reached.items) |id| {
            try reached_set.put(id, {});
        }

        var iterator = replacement.variables.iterator();

        while (iterator.next()) |entry| {
            const name = entry.key_ptr.*;
            const variable = entry.value_ptr.*;

            if (std.mem.eql(u8, name, source_var_name)) {
                continue;
            }

            var found = false;

            for (variable.creation_order.items) |id| {
                if (reached_set.contains(id)) {
                    found = true;
                    break;
                }
            }

            if (!found) continue;

            const target_id = variable.getLatestNodeId() orelse continue;
            const target_state = variable.getCurrentState() orelse continue;

            const source_node = source.graph.nodes.getPtr(source_id) orelse
                return error.NodeNotFound;

            try importNode(variable.graph, source_node);

            const correlation = stateCorrelation(
                target_state,
                source_state,
            );

            try insertRelation(
                variable.graph,
                target_id,
                source_id,
                .coherent,
                correlationWeight(correlation),
                correlation,
                0.0,
            );

            try appendString(&affected, self.allocator, name);
        }

        std.mem.sort([]const u8, affected.items, {}, lessString);

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .propagate_information,
            source_var_name,
        );

        {
            errdefer history.deinit();

            for (affected.items) |name| {
                try history.addSecondaryTarget(name);
            }

            const depth_string = try std.fmt.allocPrint(
                self.allocator,
                "{d}",
                .{depth},
            );
            defer self.allocator.free(depth_string);

            try history.setOperationType(depth_string);
            try replacement.appendHistory(history);
        }

        try replacement.refreshGraph();

        self.commit(replacement);

        return affected;
    }

    pub fn applyFractalTransform(
        self: *Self,
        var_name: []const u8,
        depth: i32,
    ) !bool {
        if (depth < 0 or depth > 100) {
            return error.InvalidFractalDepth;
        }

        if (!self.variables.contains(var_name)) return false;

        const replacement = try self.clone();
        errdefer replacement.deinit();

        const variable = replacement.variables.get(var_name).?;

        const index = variable.current_state_index orelse
            return error.UninitializedVariable;

        const indices = [_]usize{index};
        const params = [_]f64{@floatFromInt(depth)};

        try variable.transformIndicesInternal(
            .FRACTAL_TRANSFORM,
            &indices,
            &params,
        );

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .fractal_transform,
            var_name,
        );

        {
            errdefer history.deinit();

            history.setResultInt(depth);
            try replacement.appendHistory(history);
        }

        try replacement.refreshGraph();

        self.commit(replacement);

        return true;
    }

    pub fn measureVariable(
        self: *Self,
        var_name: []const u8,
    ) !?MeasurementResult {
        if (!self.variables.contains(var_name)) return null;

        const replacement = try self.clone();
        errdefer replacement.deinit();

        const variable = replacement.variables.get(var_name).?;

        const result = try variable.measureInternal();

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .measure,
            var_name,
        );

        {
            errdefer history.deinit();

            try history.setMeasurement(result);
            try replacement.appendHistory(history);
        }

        try replacement.refreshGraph();

        self.commit(replacement);

        return result;
    }

    pub fn getSystemState(self: *const Self) !SystemState {
        var state = SystemState.init(self.allocator);
        errdefer state.deinit();

        const graph = try createGraph(self.allocator);
        defer destroyGraph(self.allocator, graph);

        var names = try self.getAllVariableNames(self.allocator);
        defer freeStrings(&names, self.allocator);

        var total_dimension: f64 = 0.0;
        var dimension_count: usize = 0;

        for (names.items) |name| {
            const variable = self.variables.get(name).?;

            try mergeGraph(graph, variable.graph);

            const name_copy = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(name_copy);

            const value = try variable.getValueOwned(self.allocator);
            errdefer {
                if (value) |owned| self.allocator.free(owned);
            }

            const topology = try variable.getTopologySignature();

            const topology_copy = try self.allocator.dupe(
                u8,
                topology,
            );
            errdefer self.allocator.free(topology_copy);

            const dimension = variable.getFractalDimension();

            try state.variables.append(.{
                .name = name_copy,
                .value = value,
                .node_count = variable.graph.nodeCount(),
                .edge_count = variable.graph.edgeCount(),
                .fractal_dimension = dimension,
                .topology_hash = topology_copy,
                .state_count = variable.logic.stateCount(),
                .history_count = variable.historyCount(),
                .quantum_state = variable.getCurrentState(),
            });

            if (dimension > 0.0 and std.math.isFinite(dimension)) {
                total_dimension += dimension;
                dimension_count += 1;
            }
        }

        state.variable_count = state.variables.items.len;
        state.total_nodes = graph.nodeCount();
        state.total_edges = graph.edgeCount();

        state.global_node_count = graph.nodeCount();
        state.global_edge_count = graph.edgeCount();
        state.global_qubit_count = self.global_logic.stateCount();

        state.execution_history_length = self.execution_history.items.len;

        if (dimension_count != 0) {
            state.average_fractal_dimension = total_dimension /
                @as(f64, @floatFromInt(dimension_count));
        }

        return state;
    }

    pub fn executeQuantumCircuit(
        self: *Self,
        var_name: []const u8,
        circuit: []const GateSpec,
    ) !bool {
        if (!self.variables.contains(var_name)) return false;

        if (circuit.len > std.math.maxInt(i32)) {
            return error.CircuitLengthOverflow;
        }

        const replacement = try self.clone();
        errdefer replacement.deinit();

        const variable = replacement.variables.get(var_name).?;

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .quantum_circuit,
            var_name,
        );

        {
            errdefer history.deinit();

            for (circuit) |spec| {
                const gate = LogicGate.fromString(spec.gate_name) orelse
                    return error.UnknownGate;

                try variable.transformIndicesInternal(
                    gate,
                    spec.indices,
                    spec.params,
                );

                const description = try formatGate(
                    self.allocator,
                    gate,
                    spec.indices,
                    spec.params,
                );
                defer self.allocator.free(description);

                try history.addSecondaryTarget(description);
            }

            history.setResultInt(@intCast(circuit.len));

            try replacement.appendHistory(history);
        }

        try replacement.refreshGraph();

        self.commit(replacement);

        return true;
    }

    pub fn computeRelationalExpression(
        self: *Self,
        expression: []const u8,
    ) !?[]const u8 {
        const replacement = try self.clone();
        errdefer replacement.deinit();

        var operators = ArrayList(ExpressionOperator).init(self.allocator);
        defer operators.deinit();

        var values = ArrayList(ExpressionValue).init(self.allocator);
        defer values.deinit();

        var requests = ArrayList(EntanglementRequest).init(self.allocator);
        defer requests.deinit();

        var position: usize = 0;
        var expecting_operand = true;
        var consumed_token = false;

        while (position < expression.len) {
            const byte = expression[position];

            if (std.ascii.isWhitespace(byte)) {
                position += 1;
                continue;
            }

            consumed_token = true;

            if (byte == '(') {
                if (!expecting_operand) {
                    return error.MissingOperator;
                }

                try operators.append(.left_parenthesis);
                position += 1;
                continue;
            }

            if (byte == ')') {
                if (expecting_operand) {
                    return error.MissingOperand;
                }

                var matched = false;

                while (operators.items.len != 0) {
                    const operator = operators.pop().?;

                    if (operator == .left_parenthesis) {
                        matched = true;
                        break;
                    }

                    try applyExpressionOperator(
                        self.allocator,
                        &values,
                        &requests,
                        operator,
                    );
                }

                if (!matched) {
                    return error.UnbalancedParentheses;
                }

                expecting_operand = false;
                position += 1;
                continue;
            }

            const start = position;

            while (position < expression.len) : (position += 1) {
                const current = expression[position];

                if (std.ascii.isWhitespace(current) or
                    current == '(' or current == ')')
                {
                    break;
                }
            }

            const token = expression[start..position];

            if (ExpressionOperator.fromString(token)) |operator| {
                if (operator == .logical_not) {
                    if (!expecting_operand) {
                        return error.UnexpectedUnaryOperator;
                    }

                    try operators.append(operator);
                    continue;
                }

                if (expecting_operand) {
                    return error.MissingOperand;
                }

                while (operators.items.len != 0) {
                    const top = operators.items[
                        operators.items.len - 1
                    ];

                    if (top == .left_parenthesis or
                        top.precedence() < operator.precedence())
                    {
                        break;
                    }

                    _ = operators.pop();

                    try applyExpressionOperator(
                        self.allocator,
                        &values,
                        &requests,
                        top,
                    );
                }

                try operators.append(operator);
                expecting_operand = true;
                continue;
            }

            if (!expecting_operand) {
                return error.MissingOperator;
            }

            if (replacement.variables.get(token)) |variable| {
                const state = variable.getCurrentState() orelse
                    return error.UninitializedVariable;

                try validateState(state);

                try values.append(.{
                    .state = state,
                    .name = variable.name,
                });
            } else if (parseBoolean(token)) |boolean| {
                try values.append(.{
                    .state = QuantumState.initBasis(
                        boolean,
                        0.0,
                        0.0,
                    ),
                    .name = null,
                });
            } else {
                return error.VariableNotFound;
            }

            expecting_operand = false;
        }

        if (!consumed_token) return null;

        if (expecting_operand) {
            return error.MissingOperand;
        }

        while (operators.items.len != 0) {
            const operator = operators.pop().?;

            try applyExpressionOperator(
                self.allocator,
                &values,
                &requests,
                operator,
            );
        }

        if (values.items.len != 1) {
            return error.InvalidExpression;
        }

        const result = try serializeState(
            self.allocator,
            values.items[0].state,
        );
        errdefer self.allocator.free(result);

        for (requests.items) |request| {
            try replacement.entangleInternal(
                request.left,
                request.right,
            );
        }

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .relational_expression,
            expression,
        );

        {
            errdefer history.deinit();

            try history.setResultValue(result);
            try replacement.appendHistory(history);
        }

        try replacement.refreshGraph();

        self.commit(replacement);

        return result;
    }

    pub fn variableCount(self: *const Self) usize {
        return self.variables.count();
    }

    pub fn executionHistoryLength(self: *const Self) usize {
        return self.execution_history.items.len;
    }

    pub fn getExecutionHistoryEntry(
        self: *const Self,
        index: usize,
    ) !?ExecutionHistoryEntry {
        if (index >= self.execution_history.items.len) {
            return null;
        }

        return try self.execution_history.items[index].clone(
            self.allocator,
        );
    }

    pub fn clearExecutionHistory(self: *Self) void {
        for (self.execution_history.items) |*entry| {
            entry.deinit();
        }

        self.execution_history.clearRetainingCapacity();
    }

    pub fn reset(self: *Self) !void {
        const replacement = try Self.init(self.allocator);

        self.commit(replacement);
    }

    pub fn getAllVariableNames(
        self: *const Self,
        allocator: Allocator,
    ) !ArrayList([]const u8) {
        var names = ArrayList([]const u8).init(allocator);
        errdefer freeStrings(&names, allocator);

        try names.ensureTotalCapacity(self.variables.count());

        var iterator = self.variables.iterator();

        while (iterator.next()) |entry| {
            try appendString(
                &names,
                allocator,
                entry.key_ptr.*,
            );
        }

        std.mem.sort([]const u8, names.items, {}, lessString);

        return names;
    }

    pub fn freeVariableNames(
        names: *ArrayList([]const u8),
        allocator: Allocator,
    ) void {
        freeStrings(names, allocator);
    }

    pub fn hasVariable(self: *const Self, name: []const u8) bool {
        return self.variables.contains(name);
    }

    pub fn applyGlobalQuantumGate(
        self: *Self,
        gate: LogicGate,
        qubit_indices: []const usize,
        params: ?[]const f64,
    ) !void {
        const replacement = try cloneLogic(
            self.allocator,
            self.global_logic,
        );
        errdefer destroyLogic(self.allocator, replacement);

        try executeGate(
            replacement,
            gate,
            qubit_indices,
            params,
        );

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .global_gate,
            "global",
        );
        errdefer history.deinit();

        const description = try formatGate(
            self.allocator,
            gate,
            qubit_indices,
            params,
        );
        defer self.allocator.free(description);

        try history.setOperationType(gate.toString());
        try history.setResultValue(description);

        try self.execution_history.ensureUnusedCapacity(1);

        const previous = self.global_logic;
        self.global_logic = replacement;

        self.execution_history.appendAssumeCapacity(history);

        destroyLogic(self.allocator, previous);
    }

    pub fn initializeGlobalQubit(
        self: *Self,
        amp_real: f64,
        amp_imag: f64,
        phase: f64,
    ) !usize {
        if (!std.math.isFinite(amp_real) or
            !std.math.isFinite(amp_imag) or
            !std.math.isFinite(phase))
        {
            return error.InvalidQuantumState;
        }

        const probability = amp_real * amp_real +
            amp_imag * amp_imag;

        if (!std.math.isFinite(probability) or probability > 1.0) {
            return error.InvalidQuantumState;
        }

        const beta = @sqrt(1.0 - probability);

        return self.initializeGlobalState(
            amp_real,
            amp_imag,
            beta * @cos(phase),
            beta * @sin(phase),
            phase,
        );
    }

    pub fn initializeGlobalState(
        self: *Self,
        alpha_real: f64,
        alpha_imag: f64,
        beta_real: f64,
        beta_imag: f64,
        phase: f64,
    ) !usize {
        var state = QuantumState.init(
            alpha_real,
            alpha_imag,
            beta_real,
            beta_imag,
            phase,
            0.0,
        );

        try normalizeState(&state);

        const replacement = try cloneLogic(
            self.allocator,
            self.global_logic,
        );
        errdefer destroyLogic(self.allocator, replacement);

        const index = try appendQuantumState(replacement, state);

        const index_string = try std.fmt.allocPrint(
            self.allocator,
            "{d}",
            .{index},
        );
        defer self.allocator.free(index_string);

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .global_initialize,
            index_string,
        );
        errdefer history.deinit();

        const value = try serializeState(self.allocator, state);
        defer self.allocator.free(value);

        try history.setResultValue(value);

        try self.execution_history.ensureUnusedCapacity(1);

        const previous = self.global_logic;
        self.global_logic = replacement;

        self.execution_history.appendAssumeCapacity(history);

        destroyLogic(self.allocator, previous);

        return index;
    }

    pub fn measureGlobalQubit(
        self: *Self,
        qubit_index: usize,
    ) !MeasurementResult {
        const state = self.global_logic.getState(qubit_index) orelse
            return error.InvalidQubitIndex;

        try validateState(state);

        const replacement = try cloneLogic(
            self.allocator,
            self.global_logic,
        );
        errdefer destroyLogic(self.allocator, replacement);

        const result = replacement.measure(qubit_index);

        try validateState(result.collapsed_state);

        const index_string = try std.fmt.allocPrint(
            self.allocator,
            "{d}",
            .{qubit_index},
        );
        defer self.allocator.free(index_string);

        var history = try ExecutionHistoryEntry.init(
            self.allocator,
            .global_measure,
            index_string,
        );
        errdefer history.deinit();

        try history.setMeasurement(result);

        try self.execution_history.ensureUnusedCapacity(1);

        const previous = self.global_logic;
        self.global_logic = replacement;

        self.execution_history.appendAssumeCapacity(history);

        destroyLogic(self.allocator, previous);

        return result;
    }

    pub fn globalQubitCount(self: *const Self) usize {
        return self.global_logic.stateCount();
    }

    pub fn synchronizeGlobalGraph(self: *Self) !void {
        try self.refreshGraph();
    }

    pub fn freeReturnedString(self: *const Self, value: []const u8) void {
        self.allocator.free(value);
    }
};
