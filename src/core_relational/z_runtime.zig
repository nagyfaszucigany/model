const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const StringHashMap = std.StringHashMap;
const Complex = std.math.Complex;

const nsir = @import("nsir_core.zig");
const chaos = @import("chaos_core.zig");

const SelfSimilarRelationalGraph = nsir.SelfSimilarRelationalGraph;
const Node = nsir.Node;
const DataFlowAnalyzer = chaos.DataFlowAnalyzer;

const TAU: f64 = 2.0 * std.math.pi;
const NORMALIZATION_TOLERANCE: f64 = 1.0e-12;

fn safeTimestampI64(timestamp: i128) i64 {
    const minimum: i128 = std.math.minInt(i64);
    const maximum: i128 = std.math.maxInt(i64);

    return @intCast(std.math.clamp(timestamp, minimum, maximum));
}

fn checkedAdd(a: usize, b: usize) !usize {
    const result = @addWithOverflow(a, b);

    if (result[1] != 0) {
        return error.CounterOverflow;
    }

    return result[0];
}

fn checkedFloat(value: f128) !f64 {
    const maximum: f128 = std.math.floatMax(f64);

    if (!std.math.isFinite(value)) {
        return error.NumericalOverflow;
    }

    if (value > maximum or value < -maximum) {
        return error.NumericalOverflow;
    }

    return @floatCast(value);
}

fn wrapPhase(phase: f64) f64 {
    const wrapped = @mod(phase, TAU);

    if (wrapped == 0.0 or wrapped >= TAU) {
        return 0.0;
    }

    return wrapped;
}

fn stringLessThan(
    _: void,
    left: []const u8,
    right: []const u8,
) bool {
    return std.mem.order(u8, left, right) == .lt;
}

pub const SignalState = struct {
    amplitude: f64,
    phase: f64,
    frequency: f64,
    timestamp: i128,

    const Self = @This();

    pub fn init(
        amplitude: f64,
        phase: f64,
        frequency: f64,
    ) !Self {
        return initAt(
            amplitude,
            phase,
            frequency,
            std.time.nanoTimestamp(),
        );
    }

    pub fn initAt(
        amplitude: f64,
        phase: f64,
        frequency: f64,
        timestamp: i128,
    ) !Self {
        const signal = Self{
            .amplitude = amplitude,
            .phase = phase,
            .frequency = frequency,
            .timestamp = timestamp,
        };

        return signal.canonicalized();
    }

    pub fn validate(self: *const Self) !void {
        if (!std.math.isFinite(self.amplitude)) {
            return error.InvalidAmplitude;
        }

        if (self.amplitude < 0.0) {
            return error.InvalidAmplitude;
        }

        if (!std.math.isFinite(self.phase)) {
            return error.InvalidPhase;
        }

        if (!std.math.isFinite(self.frequency)) {
            return error.InvalidFrequency;
        }
    }

    pub fn canonicalized(self: Self) !Self {
        try self.validate();

        var result = self;

        result.phase = wrapPhase(result.phase);

        if (result.amplitude == 0.0) {
            result.amplitude = 0.0;
        }

        if (result.frequency == 0.0) {
            result.frequency = 0.0;
        }

        return result;
    }

    fn advancePhase(
        self: *Self,
        delta_time: f128,
    ) !void {
        try self.validate();

        if (!std.math.isFinite(delta_time) or delta_time < 0.0) {
            return error.InvalidTimeInterval;
        }

        const cycles = @as(f128, self.frequency) * delta_time;

        if (!std.math.isFinite(cycles)) {
            return error.NumericalOverflow;
        }

        const fractional_cycles: f64 = @floatCast(
            @mod(cycles, @as(f128, 1.0)),
        );

        const next_phase =
            wrapPhase(self.phase) + TAU * fractional_cycles;

        if (!std.math.isFinite(next_phase)) {
            return error.NumericalOverflow;
        }

        self.phase = wrapPhase(next_phase);
    }

    pub fn advance(
        self: *Self,
        delta_time: f64,
    ) !void {
        try self.advancePhase(@as(f128, delta_time));

        self.timestamp = std.time.nanoTimestamp();
    }

    pub fn timestampI64(self: *const Self) i64 {
        return safeTimestampI64(self.timestamp);
    }

    pub fn combine(
        self: *const Self,
        other: *const Self,
    ) !Self {
        const left = try self.*.canonicalized();
        const right = try other.*.canonicalized();

        if (left.frequency != right.frequency) {
            return error.IncompatibleFrequencies;
        }

        var sum = Phasor{};

        sum.add(left);
        sum.add(right);

        return sum.toSignal(
            left.frequency,
            @max(left.timestamp, right.timestamp),
        );
    }

    pub fn getComplexRepresentation(
        self: *const Self,
    ) Complex(f64) {
        return Complex(f64).init(
            self.amplitude * @cos(self.phase),
            self.amplitude * @sin(self.phase),
        );
    }
};

const Phasor = struct {
    real: f128 = 0.0,
    imaginary: f128 = 0.0,

    const Self = @This();

    fn add(
        self: *Self,
        signal: SignalState,
    ) void {
        const amplitude: f128 = signal.amplitude;

        self.real += amplitude * @as(f128, @cos(signal.phase));
        self.imaginary += amplitude * @as(f128, @sin(signal.phase));
    }

    fn scale(self: *const Self) f128 {
        return @max(
            @abs(self.real),
            @abs(self.imaginary),
        );
    }

    fn phase(self: *const Self) f64 {
        const magnitude_scale = self.scale();

        if (magnitude_scale == 0.0) {
            return 0.0;
        }

        const real: f64 = @floatCast(
            self.real / magnitude_scale,
        );

        const imaginary: f64 = @floatCast(
            self.imaginary / magnitude_scale,
        );

        return wrapPhase(
            std.math.atan2(imaginary, real),
        );
    }

    fn magnitude(self: *const Self) !f64 {
        if (!std.math.isFinite(self.real) or
            !std.math.isFinite(self.imaginary))
        {
            return error.NumericalOverflow;
        }

        const magnitude_scale = self.scale();

        if (magnitude_scale == 0.0) {
            return 0.0;
        }

        const real: f64 = @floatCast(
            self.real / magnitude_scale,
        );

        const imaginary: f64 = @floatCast(
            self.imaginary / magnitude_scale,
        );

        const normalized_magnitude = @sqrt(
            real * real + imaginary * imaginary,
        );

        return checkedFloat(
            magnitude_scale *
                @as(f128, normalized_magnitude),
        );
    }

    fn toSignal(
        self: *const Self,
        frequency: f64,
        timestamp: i128,
    ) !SignalState {
        return SignalState.initAt(
            try self.magnitude(),
            self.phase(),
            frequency,
            timestamp,
        );
    }
};

pub const ActivationTraceSummary = struct {
    activation_count: usize,
    retained_signal_count: usize,
    first_activation_time: i128,
    last_activation_time: i128,
    average_amplitude: f64,
    average_frequency: f64,
    duration: i128,

    const Self = @This();

    pub fn getAverageAmplitude(self: *const Self) f64 {
        return self.average_amplitude;
    }

    pub fn getAverageFrequency(self: *const Self) f64 {
        return self.average_frequency;
    }

    pub fn getDuration(self: *const Self) i128 {
        return self.duration;
    }
};

pub const ActivationTrace = struct {
    node_id: []const u8,
    signal_history: ArrayList(SignalState),
    activation_count: usize,
    first_activation_time: i128,
    last_activation_time: i128,
    amplitude_sum: f128,
    frequency_sum: f128,
    history_limit: ?usize,
    history_start: usize,
    allocator: Allocator,

    const Self = @This();

    pub fn init(
        allocator: Allocator,
        node_id: []const u8,
    ) !Self {
        return initWithLimit(allocator, node_id, null);
    }

    pub fn initWithLimit(
        allocator: Allocator,
        node_id: []const u8,
        history_limit: ?usize,
    ) !Self {
        if (history_limit) |limit| {
            if (limit == 0) {
                return error.InvalidHistoryLimit;
            }
        }

        const owned_node_id = try allocator.dupe(u8, node_id);

        return Self{
            .node_id = owned_node_id,
            .signal_history = ArrayList(SignalState).init(allocator),
            .activation_count = 0,
            .first_activation_time = 0,
            .last_activation_time = 0,
            .amplitude_sum = 0.0,
            .frequency_sum = 0.0,
            .history_limit = history_limit,
            .history_start = 0,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        self.signal_history.deinit();
        self.allocator.free(self.node_id);

        self.* = undefined;
    }

    fn prepareAdditional(
        self: *Self,
        additional: usize,
    ) !void {
        _ = try checkedAdd(
            self.activation_count,
            additional,
        );

        const required_capacity = if (self.history_limit) |limit|
            try checkedAdd(
                self.signal_history.items.len,
                @min(
                    additional,
                    limit - self.signal_history.items.len,
                ),
            )
        else
            try checkedAdd(
                self.signal_history.items.len,
                additional,
            );

        try self.signal_history.ensureTotalCapacity(
            required_capacity,
        );
    }

    fn recordPrepared(
        self: *Self,
        signal: SignalState,
    ) void {
        if (self.activation_count == 0) {
            self.first_activation_time = signal.timestamp;
            self.last_activation_time = signal.timestamp;
        } else {
            self.first_activation_time = @min(
                self.first_activation_time,
                signal.timestamp,
            );

            self.last_activation_time = @max(
                self.last_activation_time,
                signal.timestamp,
            );
        }

        if (self.history_limit) |limit| {
            if (self.signal_history.items.len == limit) {
                self.signal_history.items[self.history_start] =
                    signal;

                self.history_start =
                    if (self.history_start + 1 == limit)
                        0
                    else
                        self.history_start + 1;
            } else {
                self.signal_history.appendAssumeCapacity(signal);
            }
        } else {
            self.signal_history.appendAssumeCapacity(signal);
        }

        self.activation_count += 1;
        self.amplitude_sum += @as(f128, signal.amplitude);
        self.frequency_sum += @as(f128, signal.frequency);
    }

    pub fn recordSignal(
        self: *Self,
        signal: SignalState,
    ) !void {
        const validated = try signal.canonicalized();

        try self.prepareAdditional(1);

        self.recordPrepared(validated);
    }

    pub fn getAverageAmplitude(self: *const Self) f64 {
        if (self.activation_count == 0) {
            return 0.0;
        }

        return @floatCast(
            self.amplitude_sum /
                @as(f128, @floatFromInt(self.activation_count)),
        );
    }

    pub fn getAverageFrequency(self: *const Self) f64 {
        if (self.activation_count == 0) {
            return 0.0;
        }

        return @floatCast(
            self.frequency_sum /
                @as(f128, @floatFromInt(self.activation_count)),
        );
    }

    pub fn getDuration(self: *const Self) i128 {
        if (self.activation_count == 0) {
            return 0;
        }

        return self.last_activation_time -|
            self.first_activation_time;
    }

    pub fn getSummary(self: *const Self) ActivationTraceSummary {
        return .{
            .activation_count = self.activation_count,
            .retained_signal_count = self.signal_history.items.len,
            .first_activation_time = self.first_activation_time,
            .last_activation_time = self.last_activation_time,
            .average_amplitude = self.getAverageAmplitude(),
            .average_frequency = self.getAverageFrequency(),
            .duration = self.getDuration(),
        };
    }

    pub fn copyHistory(
        self: *const Self,
        allocator: Allocator,
    ) ![]SignalState {
        const length = self.signal_history.items.len;
        const result = try allocator.alloc(SignalState, length);

        if (length == 0) {
            return result;
        }

        const tail_length = length - self.history_start;

        for (result, 0..) |*destination, index| {
            const source_index = if (index < tail_length)
                self.history_start + index
            else
                index - tail_length;

            destination.* =
                self.signal_history.items[source_index];
        }

        return result;
    }

    pub fn clone(
        self: *const Self,
        allocator: Allocator,
    ) !Self {
        var result = try Self.initWithLimit(
            allocator,
            self.node_id,
            self.history_limit,
        );

        errdefer result.deinit();

        try result.signal_history.appendSlice(
            self.signal_history.items,
        );

        result.activation_count = self.activation_count;
        result.first_activation_time = self.first_activation_time;
        result.last_activation_time = self.last_activation_time;
        result.amplitude_sum = self.amplitude_sum;
        result.frequency_sum = self.frequency_sum;
        result.history_start = self.history_start;

        return result;
    }
};

pub const PropagationStatistics = struct {
    total_steps: usize,
    total_activations: usize,
    unique_nodes_activated: usize,
    delivered_transmissions: usize,
    pending_transmissions: usize,
    active_signal_components: usize,
    average_signal_amplitude: f64,
    average_propagation_speed: f64,
    total_propagation_time: i128,
    total_simulation_time: f128,
    total_traversed_hops: usize,
    total_transmission_time: f128,

    pub fn init() PropagationStatistics {
        return .{
            .total_steps = 0,
            .total_activations = 0,
            .unique_nodes_activated = 0,
            .delivered_transmissions = 0,
            .pending_transmissions = 0,
            .active_signal_components = 0,
            .average_signal_amplitude = 0.0,
            .average_propagation_speed = 0.0,
            .total_propagation_time = 0,
            .total_simulation_time = 0.0,
            .total_traversed_hops = 0,
            .total_transmission_time = 0.0,
        };
    }
};

pub const InferenceMode = enum {
    independent,
    cumulative,
};

const QuantumState = struct {
    a_real: f64,
    a_imaginary: f64,
    b_real: f64,
    b_imaginary: f64,
    phase: f64,

    const Self = @This();

    fn capture(node: *const Node) Self {
        return .{
            .a_real = node.qubit.a.re,
            .a_imaginary = node.qubit.a.im,
            .b_real = node.qubit.b.re,
            .b_imaginary = node.qubit.b.im,
            .phase = node.phase,
        };
    }

    fn isFinite(self: *const Self) bool {
        return std.math.isFinite(self.a_real) and
            std.math.isFinite(self.a_imaginary) and
            std.math.isFinite(self.b_real) and
            std.math.isFinite(self.b_imaginary) and
            std.math.isFinite(self.phase);
    }

    fn componentScale(self: *const Self) f64 {
        return @max(
            @max(
                @abs(self.a_real),
                @abs(self.a_imaginary),
            ),
            @max(
                @abs(self.b_real),
                @abs(self.b_imaginary),
            ),
        );
    }

    fn normalized(self: Self) !Self {
        if (!self.isFinite()) {
            return error.InvalidQuantumState;
        }

        const scale = self.componentScale();

        if (scale == 0.0) {
            return error.ZeroQuantumNorm;
        }

        var result = self;

        result.a_real /= scale;
        result.a_imaginary /= scale;
        result.b_real /= scale;
        result.b_imaginary /= scale;

        const norm = @sqrt(
            result.a_real * result.a_real +
                result.a_imaginary * result.a_imaginary +
                result.b_real * result.b_real +
                result.b_imaginary * result.b_imaginary,
        );

        if (!std.math.isFinite(norm) or norm == 0.0) {
            return error.InvalidQuantumState;
        }

        result.a_real /= norm;
        result.a_imaginary /= norm;
        result.b_real /= norm;
        result.b_imaginary /= norm;
        result.phase = wrapPhase(result.phase);

        return result;
    }

    fn rotatedTo(
        self: Self,
        target_phase: f64,
    ) !Self {
        if (!std.math.isFinite(target_phase)) {
            return error.InvalidPhase;
        }

        var result = try self.normalized();

        const normalized_target = wrapPhase(target_phase);
        const delta = normalized_target - result.phase;

        const cosine = @cos(delta);
        const sine = @sin(delta);

        const a_real = result.a_real;
        const a_imaginary = result.a_imaginary;
        const b_real = result.b_real;
        const b_imaginary = result.b_imaginary;

        result.a_real =
            a_real * cosine - a_imaginary * sine;

        result.a_imaginary =
            a_real * sine + a_imaginary * cosine;

        result.b_real =
            b_real * cosine - b_imaginary * sine;

        result.b_imaginary =
            b_real * sine + b_imaginary * cosine;

        result.phase = normalized_target;

        return result.normalized();
    }

    fn isNormalized(
        self: *const Self,
        tolerance: f64,
    ) bool {
        if (!self.isFinite()) {
            return false;
        }

        const scale = self.componentScale();

        if (scale == 0.0 or scale > 1.0 + tolerance) {
            return false;
        }

        const a_real = self.a_real / scale;
        const a_imaginary = self.a_imaginary / scale;
        const b_real = self.b_real / scale;
        const b_imaginary = self.b_imaginary / scale;

        const norm = scale * @sqrt(
            a_real * a_real +
                a_imaginary * a_imaginary +
                b_real * b_real +
                b_imaginary * b_imaginary,
        );

        return std.math.isFinite(norm) and
            @abs(norm - 1.0) <= tolerance;
    }

    fn apply(
        self: *const Self,
        node: *Node,
    ) void {
        node.qubit.a.re = self.a_real;
        node.qubit.a.im = self.a_imaginary;
        node.qubit.b.re = self.b_real;
        node.qubit.b.im = self.b_imaginary;
        node.phase = self.phase;
    }
};

const NodeTrace = struct {
    trace: ActivationTrace,
    original_state: QuantumState,
};

const Emission = struct {
    node_id: []const u8,
    signal: SignalState,
};

const Transmission = struct {
    node_id: []const u8,
    signal: SignalState,
    sent_at: f128,
    arrival_at: f128,
    travel_duration: f128,
};

const PreparedUpdate = struct {
    node_id: []const u8,
    node: *Node,
    state: QuantumState,
    first_signal: usize,
    end_signal: usize,
    new_trace: ?NodeTrace,
};

fn emissionLessThan(
    _: void,
    left: Emission,
    right: Emission,
) bool {
    const order = std.mem.order(
        u8,
        left.node_id,
        right.node_id,
    );

    if (order != .eq) {
        return order == .lt;
    }

    if (left.signal.frequency != right.signal.frequency) {
        return left.signal.frequency < right.signal.frequency;
    }

    if (left.signal.phase != right.signal.phase) {
        return left.signal.phase < right.signal.phase;
    }

    if (left.signal.amplitude != right.signal.amplitude) {
        return left.signal.amplitude < right.signal.amplitude;
    }

    return left.signal.timestamp < right.signal.timestamp;
}

fn clearEmissions(
    allocator: Allocator,
    emissions: *ArrayList(Emission),
) void {
    for (emissions.items) |emission| {
        allocator.free(emission.node_id);
    }

    emissions.clearRetainingCapacity();
}

fn deinitEmissions(
    allocator: Allocator,
    emissions: *ArrayList(Emission),
) void {
    clearEmissions(allocator, emissions);
    emissions.deinit();
}

fn clearTransmissions(
    allocator: Allocator,
    transmissions: *ArrayList(Transmission),
) void {
    for (transmissions.items) |transmission| {
        allocator.free(transmission.node_id);
    }

    transmissions.clearRetainingCapacity();
}

fn deinitTransmissions(
    allocator: Allocator,
    transmissions: *ArrayList(Transmission),
) void {
    clearTransmissions(allocator, transmissions);
    transmissions.deinit();
}

fn deinitPreparedUpdates(
    updates: *ArrayList(PreparedUpdate),
) void {
    for (updates.items) |*update| {
        if (update.new_trace) |*new_trace| {
            new_trace.trace.deinit();
        }
    }

    updates.deinit();
}

fn analyzerIdentifier(node_id: []const u8) [16]u8 {
    var identifier = [_]u8{0} ** 16;

    std.mem.writeInt(
        u64,
        identifier[0..8],
        std.hash_map.hashString(node_id),
        .little,
    );

    return identifier;
}

pub const SignalPropagationEngine = struct {
    graph: *SelfSimilarRelationalGraph,
    flow_analyzer: *DataFlowAnalyzer,
    activation_traces: StringHashMap(NodeTrace),
    active_signals: ArrayList(Emission),
    pending_transmissions: ArrayList(Transmission),
    analyzer_queue: ArrayList([16]u8),
    analyzer_head: usize,
    analyzer_uncertain: bool,
    time_step: f64,
    current_time: f128,
    propagation_speed: f64,
    statistics: PropagationStatistics,
    amplitude_sum: f128,
    history_limit: ?usize,
    inference_mode: InferenceMode,
    default_inference_steps: usize,
    busy: bool,
    allocator: Allocator,

    const Self = @This();

    pub const DEFAULT_TIME_STEP: f64 = 0.01;
    pub const DEFAULT_PROPAGATION_SPEED: f64 = 1.0;
    pub const DEFAULT_INFERENCE_STEPS: usize = 5;

    pub fn init(
        allocator: Allocator,
        graph: *SelfSimilarRelationalGraph,
        analyzer: *DataFlowAnalyzer,
    ) Self {
        return .{
            .graph = graph,
            .flow_analyzer = analyzer,
            .activation_traces = StringHashMap(NodeTrace).init(
                allocator,
            ),
            .active_signals = ArrayList(Emission).init(allocator),
            .pending_transmissions =
                ArrayList(Transmission).init(allocator),
            .analyzer_queue = ArrayList([16]u8).init(allocator),
            .analyzer_head = 0,
            .analyzer_uncertain = false,
            .time_step = DEFAULT_TIME_STEP,
            .current_time = 0.0,
            .propagation_speed = DEFAULT_PROPAGATION_SPEED,
            .statistics = PropagationStatistics.init(),
            .amplitude_sum = 0.0,
            .history_limit = null,
            .inference_mode = .independent,
            .default_inference_steps = DEFAULT_INFERENCE_STEPS,
            .busy = false,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        if (self.busy) {
            @panic("Cannot destroy an active propagation engine");
        }

        self.clearActivationTraces();

        self.activation_traces.deinit();

        deinitEmissions(
            self.allocator,
            &self.active_signals,
        );

        deinitTransmissions(
            self.allocator,
            &self.pending_transmissions,
        );

        self.analyzer_queue.deinit();

        self.* = undefined;
    }

    fn enter(self: *Self) !void {
        if (self.busy) {
            return error.ReentrantOperation;
        }

        self.busy = true;
    }

    fn leave(self: *Self) void {
        self.busy = false;
    }

    fn clearActivationTraces(self: *Self) void {
        var iterator = self.activation_traces.iterator();

        while (iterator.next()) |entry| {
            entry.value_ptr.trace.deinit();
        }

        self.activation_traces.clearRetainingCapacity();
    }

    pub fn setTimeStep(
        self: *Self,
        delta_time: f64,
    ) !void {
        try self.enter();
        defer self.leave();

        if (!std.math.isFinite(delta_time) or delta_time <= 0.0) {
            return error.InvalidTimeStep;
        }

        self.time_step = delta_time;
    }

    pub fn setPropagationSpeed(
        self: *Self,
        speed: f64,
    ) !void {
        try self.enter();
        defer self.leave();

        if (!std.math.isFinite(speed) or speed <= 0.0) {
            return error.InvalidPropagationSpeed;
        }

        self.propagation_speed = speed;
    }

    pub fn setHistoryLimit(
        self: *Self,
        limit: ?usize,
    ) !void {
        try self.enter();
        defer self.leave();

        if (limit) |value| {
            if (value == 0) {
                return error.InvalidHistoryLimit;
            }
        }

        if (self.activation_traces.count() != 0) {
            return error.HistoryAlreadyInitialized;
        }

        self.history_limit = limit;
    }

    pub fn setInferenceMode(
        self: *Self,
        mode: InferenceMode,
    ) !void {
        try self.enter();
        defer self.leave();

        self.inference_mode = mode;
    }

    pub fn setDefaultInferenceSteps(
        self: *Self,
        steps: usize,
    ) !void {
        try self.enter();
        defer self.leave();

        self.default_inference_steps = steps;
    }

    pub fn getPendingAnalyzerCount(self: *const Self) usize {
        return self.analyzer_queue.items.len -
            self.analyzer_head;
    }

    pub fn hasUncertainAnalyzerDelivery(
        self: *const Self,
    ) bool {
        return self.analyzer_uncertain;
    }

    fn drainAnalyzerLocked(self: *Self) !void {
        if (self.analyzer_uncertain) {
            return error.AnalyzerDeliveryUncertain;
        }

        while (self.analyzer_head < self.analyzer_queue.items.len) {
            const identifier =
                self.analyzer_queue.items[self.analyzer_head];

            self.flow_analyzer.recordAccess(
                identifier,
                0,
            ) catch |err| {
                self.analyzer_uncertain = true;

                return err;
            };

            self.analyzer_head += 1;
        }

        self.analyzer_queue.clearRetainingCapacity();
        self.analyzer_head = 0;
    }

    pub fn flushAnalyzer(self: *Self) !void {
        try self.enter();
        defer self.leave();

        try self.drainAnalyzerLocked();
    }

    pub fn resolveAnalyzerFailure(
        self: *Self,
        access_was_recorded: bool,
    ) !void {
        try self.enter();
        defer self.leave();

        if (!self.analyzer_uncertain) {
            return error.NoUncertainAnalyzerDelivery;
        }

        if (self.analyzer_head >= self.analyzer_queue.items.len) {
            return error.InvalidAnalyzerQueueState;
        }

        if (access_was_recorded) {
            self.analyzer_head += 1;
        }

        self.analyzer_uncertain = false;

        try self.drainAnalyzerLocked();
    }

    fn prepareUpdates(
        self: *Self,
        emissions: []const Emission,
        updates: *ArrayList(PreparedUpdate),
    ) !void {
        _ = try checkedAdd(
            self.statistics.total_activations,
            emissions.len,
        );

        try updates.ensureTotalCapacity(emissions.len);

        try self.analyzer_queue.ensureUnusedCapacity(
            emissions.len,
        );

        var new_trace_count: usize = 0;
        var index: usize = 0;

        while (index < emissions.len) {
            const node_id = emissions[index].node_id;

            if (!self.activation_traces.contains(node_id)) {
                new_trace_count = try checkedAdd(
                    new_trace_count,
                    1,
                );
            }

            index += 1;

            while (index < emissions.len and
                std.mem.eql(
                    u8,
                    node_id,
                    emissions[index].node_id,
                ))
            {
                index += 1;
            }
        }

        const additional_capacity = std.math.cast(
            u32,
            new_trace_count,
        ) orelse return error.CapacityOverflow;

        if (additional_capacity >
            std.math.maxInt(u32) -
                self.activation_traces.count())
        {
            return error.CapacityOverflow;
        }

        try self.activation_traces.ensureUnusedCapacity(
            additional_capacity,
        );

        index = 0;

        while (index < emissions.len) {
            const first = index;
            const node_id = emissions[first].node_id;

            var combined = Phasor{};

            while (index < emissions.len and
                std.mem.eql(
                    u8,
                    node_id,
                    emissions[index].node_id,
                ))
            {
                combined.add(emissions[index].signal);
                index += 1;
            }

            const node = self.graph.getNode(node_id) orelse
                return error.NodeNotFound;

            const original_state = QuantumState.capture(node);

            const target_phase =
                if (combined.scale() == 0.0)
                    original_state.phase
                else
                    combined.phase();

            const next_state = try original_state.rotatedTo(
                target_phase,
            );

            var update = PreparedUpdate{
                .node_id = node_id,
                .node = node,
                .state = next_state,
                .first_signal = first,
                .end_signal = index,
                .new_trace = null,
            };

            errdefer {
                if (update.new_trace) |*new_trace| {
                    new_trace.trace.deinit();
                }
            }

            const additional_signals = index - first;

            if (self.activation_traces.getPtr(node_id)) |existing| {
                try existing.trace.prepareAdditional(
                    additional_signals,
                );
            } else {
                update.new_trace = .{
                    .trace = try ActivationTrace.initWithLimit(
                        self.allocator,
                        node_id,
                        self.history_limit,
                    ),
                    .original_state = original_state,
                };

                if (update.new_trace) |*new_trace| {
                    try new_trace.trace.prepareAdditional(
                        additional_signals,
                    );
                }
            }

            updates.appendAssumeCapacity(update);
        }
    }

    fn commitUpdates(
        self: *Self,
        emissions: []const Emission,
        updates: []PreparedUpdate,
    ) void {
        for (updates) |*update| {
            if (update.new_trace) |new_trace| {
                self.activation_traces.putAssumeCapacityNoClobber(
                    new_trace.trace.node_id,
                    new_trace,
                );

                update.new_trace = null;
            }

            const node_trace = self.activation_traces.getPtr(
                update.node_id,
            ).?;

            for (
                emissions[update.first_signal..update.end_signal]
            ) |emission| {
                node_trace.trace.recordPrepared(
                    emission.signal,
                );

                self.amplitude_sum +=
                    @as(f128, emission.signal.amplitude);

                self.statistics.total_activations += 1;

                self.analyzer_queue.appendAssumeCapacity(
                    analyzerIdentifier(update.node_id),
                );
            }

            update.state.apply(update.node);
        }

        self.refreshStatistics();
    }

    fn refreshStatistics(self: *Self) void {
        self.statistics.unique_nodes_activated =
            self.activation_traces.count();

        self.statistics.pending_transmissions =
            self.pending_transmissions.items.len;

        self.statistics.active_signal_components =
            self.active_signals.items.len;

        self.statistics.total_simulation_time =
            self.current_time;

        self.statistics.average_signal_amplitude =
            if (self.statistics.total_activations == 0)
                0.0
            else
                @floatCast(
                    self.amplitude_sum /
                        @as(
                            f128,
                            @floatFromInt(
                                self.statistics.total_activations,
                            ),
                        ),
                );
    }

    fn initiateLocked(
        self: *Self,
        source_node_id: []const u8,
        initial_signal: SignalState,
    ) !void {
        try self.drainAnalyzerLocked();

        const signal = try initial_signal.canonicalized();

        _ = self.graph.getNode(source_node_id) orelse
            return error.NodeNotFound;

        if (signal.amplitude == 0.0) {
            return;
        }

        var emissions = ArrayList(Emission).init(self.allocator);

        defer deinitEmissions(
            self.allocator,
            &emissions,
        );

        try emissions.ensureTotalCapacity(1);

        const owned_node_id = try self.allocator.dupe(
            u8,
            source_node_id,
        );

        emissions.appendAssumeCapacity(.{
            .node_id = owned_node_id,
            .signal = signal,
        });

        try self.active_signals.ensureUnusedCapacity(1);

        var updates = ArrayList(PreparedUpdate).init(
            self.allocator,
        );

        defer deinitPreparedUpdates(&updates);

        try self.prepareUpdates(
            emissions.items,
            &updates,
        );

        self.commitUpdates(
            emissions.items,
            updates.items,
        );

        self.active_signals.appendAssumeCapacity(
            emissions.items[0],
        );

        emissions.clearRetainingCapacity();

        self.refreshStatistics();

        try self.drainAnalyzerLocked();
    }

    pub fn initiateSignal(
        self: *Self,
        source_node_id: []const u8,
        initial_signal: SignalState,
    ) !void {
        try self.enter();
        defer self.leave();

        try self.initiateLocked(
            source_node_id,
            initial_signal,
        );
    }

    fn lowerBound(
        emissions: []const Emission,
        node_id: []const u8,
    ) usize {
        var lower: usize = 0;
        var upper: usize = emissions.len;

        while (lower < upper) {
            const midpoint = lower + (upper - lower) / 2;

            if (std.mem.order(
                u8,
                emissions[midpoint].node_id,
                node_id,
            ) == .lt) {
                lower = midpoint + 1;
            } else {
                upper = midpoint;
            }
        }

        return lower;
    }

    fn scheduleTransmissions(
        self: *Self,
        destination: *ArrayList(Transmission),
    ) !void {
        if (self.active_signals.items.len == 0) {
            return;
        }

        if (!std.math.isFinite(self.propagation_speed) or
            self.propagation_speed <= 0.0)
        {
            return error.InvalidPropagationSpeed;
        }

        const travel_duration =
            @as(f128, 1.0) /
            @as(f128, self.propagation_speed);

        const arrival_time =
            self.current_time + travel_duration;

        if (!std.math.isFinite(travel_duration) or
            !std.math.isFinite(arrival_time) or
            arrival_time <= self.current_time)
        {
            return error.InvalidTransmissionTime;
        }

        const ordered = try self.allocator.dupe(
            Emission,
            self.active_signals.items,
        );

        defer self.allocator.free(ordered);

        std.mem.sort(
            Emission,
            ordered,
            {},
            emissionLessThan,
        );

        for (ordered) |emission| {
            _ = self.graph.getNodeConst(
                emission.node_id,
            ) orelse return error.NodeNotFound;

            try emission.signal.validate();
        }

        var edge_iterator = self.graph.edges.iterator();

        while (edge_iterator.next()) |entry| {
            const source_id = entry.key_ptr.source;

            const first = lowerBound(
                ordered,
                source_id,
            );

            if (first == ordered.len) {
                continue;
            }

            if (!std.mem.eql(
                u8,
                ordered[first].node_id,
                source_id,
            )) {
                continue;
            }

            var end = first;

            while (end < ordered.len and
                std.mem.eql(
                    u8,
                    ordered[end].node_id,
                    source_id,
                ))
            {
                end += 1;
            }

            for (entry.value_ptr.items) |edge| {
                const weight = edge.weight;

                if (!std.math.isFinite(weight) or
                    weight < 0.0 or
                    weight > 1.0)
                {
                    return error.InvalidEdgeWeight;
                }

                if (!std.math.isFinite(
                    edge.quantum_correlation.re,
                ) or !std.math.isFinite(
                    edge.quantum_correlation.im,
                )) {
                    return error.InvalidQuantumCorrelation;
                }

                if (weight == 0.0) {
                    continue;
                }

                _ = self.graph.getNodeConst(
                    edge.target,
                ) orelse return error.NodeNotFound;

                const phase_shift =
                    if (edge.quantum_correlation.re == 0.0 and
                        edge.quantum_correlation.im == 0.0)
                        0.0
                    else
                        std.math.atan2(
                            edge.quantum_correlation.im,
                            edge.quantum_correlation.re,
                        );

                for (ordered[first..end]) |emission| {
                    var signal = emission.signal;

                    signal.amplitude = try checkedFloat(
                        @as(f128, signal.amplitude) *
                            @as(f128, weight),
                    );

                    if (signal.amplitude == 0.0) {
                        continue;
                    }

                    signal.phase = wrapPhase(
                        signal.phase + phase_shift,
                    );

                    const target_id = try self.allocator.dupe(
                        u8,
                        edge.target,
                    );

                    errdefer self.allocator.free(target_id);

                    try destination.append(.{
                        .node_id = target_id,
                        .signal = signal,
                        .sent_at = self.current_time,
                        .arrival_at = arrival_time,
                        .travel_duration = travel_duration,
                    });
                }
            }
        }
    }

    fn collectArrivals(
        self: *Self,
        transmissions: []const Transmission,
        end_time: f128,
        timestamp: i128,
        arrivals: *ArrayList(Emission),
        delivered_count: *usize,
        transmission_time: *f128,
    ) !void {
        for (transmissions) |transmission| {
            if (transmission.arrival_at > end_time) {
                continue;
            }

            _ = self.graph.getNodeConst(
                transmission.node_id,
            ) orelse return error.NodeNotFound;

            var signal = transmission.signal;

            const elapsed = end_time - transmission.sent_at;

            try signal.advancePhase(elapsed);

            signal.timestamp = timestamp;

            try arrivals.append(.{
                .node_id = transmission.node_id,
                .signal = signal,
            });

            delivered_count.* = try checkedAdd(
                delivered_count.*,
                1,
            );

            transmission_time.* += transmission.travel_duration;

            if (!std.math.isFinite(transmission_time.*)) {
                return error.NumericalOverflow;
            }
        }
    }

    fn aggregateArrivals(
        self: *Self,
        arrivals: []Emission,
        destination: *ArrayList(Emission),
        timestamp: i128,
    ) !void {
        std.mem.sort(
            Emission,
            arrivals,
            {},
            emissionLessThan,
        );

        try destination.ensureTotalCapacity(arrivals.len);

        var index: usize = 0;

        while (index < arrivals.len) {
            const first = index;
            const node_id = arrivals[first].node_id;
            const frequency = arrivals[first].signal.frequency;

            var combined = Phasor{};

            while (index < arrivals.len and
                std.mem.eql(
                    u8,
                    node_id,
                    arrivals[index].node_id,
                ) and
                arrivals[index].signal.frequency == frequency)
            {
                combined.add(arrivals[index].signal);
                index += 1;
            }

            const signal = try combined.toSignal(
                frequency,
                timestamp,
            );

            if (signal.amplitude == 0.0) {
                continue;
            }

            const owned_node_id = try self.allocator.dupe(
                u8,
                node_id,
            );

            destination.appendAssumeCapacity(.{
                .node_id = owned_node_id,
                .signal = signal,
            });
        }
    }

    fn commitTransmissions(
        self: *Self,
        new_transmissions: *ArrayList(Transmission),
        end_time: f128,
    ) void {
        var write_index: usize = 0;

        for (self.pending_transmissions.items) |transmission| {
            if (transmission.arrival_at <= end_time) {
                self.allocator.free(transmission.node_id);
            } else {
                self.pending_transmissions.items[write_index] =
                    transmission;

                write_index += 1;
            }
        }

        self.pending_transmissions.items =
            self.pending_transmissions.items[0..write_index];

        for (new_transmissions.items) |transmission| {
            if (transmission.arrival_at <= end_time) {
                self.allocator.free(transmission.node_id);
            } else {
                self.pending_transmissions.appendAssumeCapacity(
                    transmission,
                );
            }
        }

        new_transmissions.clearRetainingCapacity();
    }

    fn stepLocked(self: *Self) !void {
        try self.drainAnalyzerLocked();

        if (!std.math.isFinite(self.time_step) or
            self.time_step <= 0.0)
        {
            return error.InvalidTimeStep;
        }

        var timer = try std.time.Timer.start();

        const end_time =
            self.current_time + @as(f128, self.time_step);

        if (!std.math.isFinite(end_time) or
            end_time <= self.current_time)
        {
            return error.SimulationTimeOverflow;
        }

        const next_step_count = try checkedAdd(
            self.statistics.total_steps,
            1,
        );

        var new_transmissions = ArrayList(Transmission).init(
            self.allocator,
        );

        defer deinitTransmissions(
            self.allocator,
            &new_transmissions,
        );

        try self.scheduleTransmissions(
            &new_transmissions,
        );

        var arrivals = ArrayList(Emission).init(
            self.allocator,
        );

        defer arrivals.deinit();

        var delivered_count: usize = 0;
        var transmission_time: f128 = 0.0;

        const timestamp = std.time.nanoTimestamp();

        try self.collectArrivals(
            self.pending_transmissions.items,
            end_time,
            timestamp,
            &arrivals,
            &delivered_count,
            &transmission_time,
        );

        try self.collectArrivals(
            new_transmissions.items,
            end_time,
            timestamp,
            &arrivals,
            &delivered_count,
            &transmission_time,
        );

        const next_delivered_count = try checkedAdd(
            self.statistics.delivered_transmissions,
            delivered_count,
        );

        const next_traversed_hops = try checkedAdd(
            self.statistics.total_traversed_hops,
            delivered_count,
        );

        const next_transmission_time =
            self.statistics.total_transmission_time +
            transmission_time;

        if (!std.math.isFinite(next_transmission_time)) {
            return error.NumericalOverflow;
        }

        const next_average_speed =
            if (next_transmission_time == 0.0)
                0.0
            else
                try checkedFloat(
                    @as(
                        f128,
                        @floatFromInt(next_traversed_hops),
                    ) / next_transmission_time,
                );

        var next_active_signals = ArrayList(Emission).init(
            self.allocator,
        );

        defer deinitEmissions(
            self.allocator,
            &next_active_signals,
        );

        try self.aggregateArrivals(
            arrivals.items,
            &next_active_signals,
            timestamp,
        );

        try self.pending_transmissions.ensureUnusedCapacity(
            new_transmissions.items.len,
        );

        var updates = ArrayList(PreparedUpdate).init(
            self.allocator,
        );

        defer deinitPreparedUpdates(&updates);

        try self.prepareUpdates(
            next_active_signals.items,
            &updates,
        );

        self.commitUpdates(
            next_active_signals.items,
            updates.items,
        );

        self.commitTransmissions(
            &new_transmissions,
            end_time,
        );

        std.mem.swap(
            ArrayList(Emission),
            &self.active_signals,
            &next_active_signals,
        );

        self.current_time = end_time;

        self.statistics.total_steps =
            next_step_count;

        self.statistics.delivered_transmissions =
            next_delivered_count;

        self.statistics.total_traversed_hops =
            next_traversed_hops;

        self.statistics.total_transmission_time =
            next_transmission_time;

        self.statistics.average_propagation_speed =
            next_average_speed;

        self.statistics.total_propagation_time +|=
            @as(i128, timer.read());

        self.refreshStatistics();

        try self.drainAnalyzerLocked();
    }

    pub fn propagateStep(self: *Self) !void {
        try self.enter();
        defer self.leave();

        try self.stepLocked();
    }

    fn stepAndNotifyLocked(
        self: *Self,
        hooks: ?*const InferenceHooks,
    ) !void {
        const previous_step_count =
            self.statistics.total_steps;

        self.stepLocked() catch |err| {
            if (self.statistics.total_steps != previous_step_count) {
                if (hooks) |registered| {
                    if (registered.on_step_complete) |callback| {
                        callback(
                            self,
                            self.statistics.total_steps,
                        );
                    }
                }
            }

            return err;
        };

        if (hooks) |registered| {
            if (registered.on_step_complete) |callback| {
                callback(
                    self,
                    self.statistics.total_steps,
                );
            }
        }
    }

    fn propagateMultipleLocked(
        self: *Self,
        number_of_steps: usize,
        hooks: ?*const InferenceHooks,
    ) !void {
        _ = try checkedAdd(
            self.statistics.total_steps,
            number_of_steps,
        );

        var step: usize = 0;

        while (step < number_of_steps) : (step += 1) {
            try self.stepAndNotifyLocked(hooks);
        }
    }

    pub fn propagateMultipleSteps(
        self: *Self,
        number_of_steps: usize,
    ) !void {
        try self.enter();
        defer self.leave();

        try self.propagateMultipleLocked(
            number_of_steps,
            null,
        );
    }

    pub fn getCurrentActivationAmplitude(
        self: *const Self,
    ) !f64 {
        var total: f128 = 0.0;

        for (self.active_signals.items) |emission| {
            total += @as(f128, emission.signal.amplitude);
        }

        return checkedFloat(total);
    }

    pub fn getAverageNodeAmplitude(
        self: *const Self,
    ) f64 {
        const count = self.activation_traces.count();

        if (count == 0) {
            return 0.0;
        }

        var total: f128 = 0.0;
        var iterator = self.activation_traces.iterator();

        while (iterator.next()) |entry| {
            total += @as(
                f128,
                entry.value_ptr.trace.getAverageAmplitude(),
            );
        }

        return @floatCast(
            total / @as(f128, @floatFromInt(count)),
        );
    }

    fn runInferenceLocked(
        self: *Self,
        source_node_id: []const u8,
        initial_signal: SignalState,
        number_of_steps: usize,
        hooks: ?*const InferenceHooks,
    ) !f64 {
        const validated_signal =
            try initial_signal.canonicalized();

        _ = self.graph.getNode(source_node_id) orelse
            return error.NodeNotFound;

        if (self.inference_mode == .independent) {
            try self.resetLocked();
        }

        _ = try checkedAdd(
            self.statistics.total_steps,
            number_of_steps,
        );

        const previous_activation_count =
            self.statistics.total_activations;

        self.initiateLocked(
            source_node_id,
            validated_signal,
        ) catch |err| {
            if (self.statistics.total_activations !=
                previous_activation_count)
            {
                if (hooks) |registered| {
                    if (registered.on_signal_initiated) |callback| {
                        callback(
                            self,
                            source_node_id,
                            validated_signal,
                        );
                    }
                }
            }

            return err;
        };

        if (hooks) |registered| {
            if (registered.on_signal_initiated) |callback| {
                callback(
                    self,
                    source_node_id,
                    validated_signal,
                );
            }
        }

        try self.propagateMultipleLocked(
            number_of_steps,
            hooks,
        );

        const result = try self.getCurrentActivationAmplitude();

        if (hooks) |registered| {
            if (registered.on_propagation_complete) |callback| {
                callback(self, result);
            }
        }

        return result;
    }

    pub fn propagateInferenceSignal(
        self: *Self,
        source_node_id: []const u8,
        initial_signal: SignalState,
    ) !f64 {
        try self.enter();
        defer self.leave();

        return self.runInferenceLocked(
            source_node_id,
            initial_signal,
            self.default_inference_steps,
            null,
        );
    }

    pub fn propagateForInference(
        self: *Self,
        source_node_id: []const u8,
        initial_signal: SignalState,
        number_of_steps: usize,
    ) !f64 {
        try self.enter();
        defer self.leave();

        return self.runInferenceLocked(
            source_node_id,
            initial_signal,
            number_of_steps,
            null,
        );
    }

    pub fn getActivationTrace(
        self: *const Self,
        node_id: []const u8,
    ) ?ActivationTraceSummary {
        const node_trace =
            self.activation_traces.getPtr(node_id) orelse
            return null;

        return node_trace.trace.getSummary();
    }

    pub fn getActivationTraceConst(
        self: *const Self,
        node_id: []const u8,
    ) ?ActivationTraceSummary {
        return self.getActivationTrace(node_id);
    }

    pub fn copyActivationTrace(
        self: *const Self,
        allocator: Allocator,
        node_id: []const u8,
    ) !?ActivationTrace {
        const node_trace =
            self.activation_traces.getPtr(node_id) orelse
            return null;

        return try node_trace.trace.clone(allocator);
    }

    pub fn copySignalHistory(
        self: *const Self,
        allocator: Allocator,
        node_id: []const u8,
    ) !?[]SignalState {
        const node_trace =
            self.activation_traces.getPtr(node_id) orelse
            return null;

        return try node_trace.trace.copyHistory(allocator);
    }

    pub fn deinitInferenceActivationMap(
        map: *StringHashMap(f64),
    ) void {
        const allocator = map.allocator;

        var iterator = map.iterator();

        while (iterator.next()) |entry| {
            allocator.free(entry.key_ptr.*);
        }

        map.deinit();
    }

    pub fn getInferenceActivationMap(
        self: *const Self,
        allocator: Allocator,
    ) !StringHashMap(f64) {
        var result = StringHashMap(f64).init(allocator);

        errdefer deinitInferenceActivationMap(&result);

        try result.ensureTotalCapacity(
            self.activation_traces.count(),
        );

        var iterator = self.activation_traces.iterator();

        while (iterator.next()) |entry| {
            const key = try allocator.dupe(
                u8,
                entry.key_ptr.*,
            );

            result.putAssumeCapacityNoClobber(
                key,
                entry.value_ptr.trace.getAverageAmplitude(),
            );
        }

        return result;
    }

    pub fn getStatistics(
        self: *const Self,
    ) PropagationStatistics {
        return self.statistics;
    }

    pub fn hasPendingPropagation(
        self: *const Self,
    ) bool {
        return self.active_signals.items.len != 0 or
            self.pending_transmissions.items.len != 0;
    }

    fn resetLocked(self: *Self) !void {
        try self.drainAnalyzerLocked();

        var validation_iterator =
            self.activation_traces.iterator();

        while (validation_iterator.next()) |entry| {
            _ = self.graph.getNodeConst(
                entry.key_ptr.*,
            ) orelse return error.NodeNotFound;
        }

        var restoration_iterator =
            self.activation_traces.iterator();

        while (restoration_iterator.next()) |entry| {
            const node = self.graph.getNode(
                entry.key_ptr.*,
            ).?;

            entry.value_ptr.original_state.apply(node);
        }

        self.clearActivationTraces();

        clearEmissions(
            self.allocator,
            &self.active_signals,
        );

        clearTransmissions(
            self.allocator,
            &self.pending_transmissions,
        );

        self.current_time = 0.0;
        self.amplitude_sum = 0.0;
        self.statistics = PropagationStatistics.init();
    }

    pub fn reset(self: *Self) !void {
        try self.enter();
        defer self.leave();

        try self.resetLocked();
    }

    pub fn resetForInference(self: *Self) !void {
        try self.reset();
    }

    fn writeEscapedIdentifier(
        writer: anytype,
        identifier: []const u8,
    ) !void {
        const hexadecimal = "0123456789abcdef";

        for (identifier) |byte| {
            if (byte >= 32 and
                byte <= 126 and
                byte != '\\' and
                byte != ',' and
                byte != ':')
            {
                try writer.writeByte(byte);
            } else {
                const encoded = [_]u8{
                    '\\',
                    'x',
                    hexadecimal[byte >> 4],
                    hexadecimal[byte & 0x0f],
                };

                try writer.writeAll(&encoded);
            }
        }
    }

    pub fn exportActivationPattern(
        self: *const Self,
        allocator: Allocator,
    ) ![]u8 {
        var buffer = ArrayList(u8).init(allocator);

        errdefer buffer.deinit();

        const identifiers = try allocator.alloc(
            []const u8,
            self.activation_traces.count(),
        );

        defer allocator.free(identifiers);

        var iterator = self.activation_traces.iterator();
        var index: usize = 0;

        while (iterator.next()) |entry| {
            identifiers[index] = entry.key_ptr.*;
            index += 1;
        }

        std.mem.sort(
            []const u8,
            identifiers,
            {},
            stringLessThan,
        );

        const writer = buffer.writer();

        try writer.writeAll(
            "SignalPropagationEngine Activation Pattern\n",
        );

        for (identifiers) |node_id| {
            const node_trace =
                self.activation_traces.getPtr(node_id).?;

            const trace = &node_trace.trace;

            try writer.writeAll("Node: ");

            try writeEscapedIdentifier(
                writer,
                node_id,
            );

            try writer.print(
                ", AvgAmp: {d}, AvgFreq: {d}, Count: {d}\n",
                .{
                    trace.getAverageAmplitude(),
                    trace.getAverageFrequency(),
                    trace.activation_count,
                },
            );
        }

        return buffer.toOwnedSlice();
    }

    fn verifyNodeNormalization(
        self: *const Self,
        node_id: []const u8,
        tolerance: f64,
    ) bool {
        const node = self.graph.getNodeConst(node_id) orelse
            return false;

        const state = QuantumState.capture(node);

        return state.isNormalized(tolerance);
    }

    pub fn verifyNormalizationWithTolerance(
        self: *const Self,
        tolerance: f64,
    ) bool {
        if (!std.math.isFinite(tolerance) or
            tolerance <= 0.0 or
            tolerance >= 1.0)
        {
            return false;
        }

        var edge_iterator = self.graph.edges.iterator();

        while (edge_iterator.next()) |entry| {
            if (!self.verifyNodeNormalization(
                entry.key_ptr.source,
                tolerance,
            )) {
                return false;
            }

            for (entry.value_ptr.items) |edge| {
                if (!self.verifyNodeNormalization(
                    edge.target,
                    tolerance,
                )) {
                    return false;
                }
            }
        }

        var trace_iterator =
            self.activation_traces.iterator();

        while (trace_iterator.next()) |entry| {
            if (!self.verifyNodeNormalization(
                entry.key_ptr.*,
                tolerance,
            )) {
                return false;
            }
        }

        return true;
    }

    pub fn verifyNormalization(self: *const Self) bool {
        return self.verifyNormalizationWithTolerance(
            NORMALIZATION_TOLERANCE,
        );
    }

    pub fn createInferenceHooks(
        self: *Self,
    ) InferenceHooks {
        return InferenceHooks.init(self);
    }

    pub const InferenceHooks = struct {
        engine: *SignalPropagationEngine,
        on_step_complete: ?*const fn (
            *SignalPropagationEngine,
            usize,
        ) void,
        on_signal_initiated: ?*const fn (
            *SignalPropagationEngine,
            []const u8,
            SignalState,
        ) void,
        on_propagation_complete: ?*const fn (
            *SignalPropagationEngine,
            f64,
        ) void,

        const Hooks = @This();

        pub fn init(
            engine: *SignalPropagationEngine,
        ) Hooks {
            return .{
                .engine = engine,
                .on_step_complete = null,
                .on_signal_initiated = null,
                .on_propagation_complete = null,
            };
        }

        pub fn initWithCallbacks(
            engine: *SignalPropagationEngine,
            on_step: ?*const fn (
                *SignalPropagationEngine,
                usize,
            ) void,
            on_signal: ?*const fn (
                *SignalPropagationEngine,
                []const u8,
                SignalState,
            ) void,
            on_complete: ?*const fn (
                *SignalPropagationEngine,
                f64,
            ) void,
        ) Hooks {
            return .{
                .engine = engine,
                .on_step_complete = on_step,
                .on_signal_initiated = on_signal,
                .on_propagation_complete = on_complete,
            };
        }

        pub fn propagateInference(
            self: *Hooks,
            source_id: []const u8,
            signal: SignalState,
        ) !f64 {
            try self.engine.enter();
            defer self.engine.leave();

            const callbacks = self.*;

            return self.engine.runInferenceLocked(
                source_id,
                signal,
                self.engine.default_inference_steps,
                &callbacks,
            );
        }

        pub fn propagateForInference(
            self: *Hooks,
            source_id: []const u8,
            signal: SignalState,
            number_of_steps: usize,
        ) !f64 {
            try self.engine.enter();
            defer self.engine.leave();

            const callbacks = self.*;

            return self.engine.runInferenceLocked(
                source_id,
                signal,
                number_of_steps,
                &callbacks,
            );
        }

        pub fn stepPropagation(self: *Hooks) !void {
            try self.engine.enter();
            defer self.engine.leave();

            const callbacks = self.*;

            try self.engine.stepAndNotifyLocked(
                &callbacks,
            );
        }

        pub fn getActivationMap(
            self: *const Hooks,
            allocator: Allocator,
        ) !StringHashMap(f64) {
            return self.engine.getInferenceActivationMap(
                allocator,
            );
        }

        pub fn getSignalTrace(
            self: *const Hooks,
            node_id: []const u8,
        ) ?ActivationTraceSummary {
            return self.engine.getActivationTrace(node_id);
        }

        pub fn copySignalTrace(
            self: *const Hooks,
            allocator: Allocator,
            node_id: []const u8,
        ) !?ActivationTrace {
            return self.engine.copyActivationTrace(
                allocator,
                node_id,
            );
        }

        pub fn copySignalHistory(
            self: *const Hooks,
            allocator: Allocator,
            node_id: []const u8,
        ) !?[]SignalState {
            return self.engine.copySignalHistory(
                allocator,
                node_id,
            );
        }

        pub fn getInferenceStats(
            self: *const Hooks,
        ) PropagationStatistics {
            return self.engine.getStatistics();
        }

        pub fn resetEngine(self: *Hooks) !void {
            try self.engine.resetForInference();
        }

        pub fn verifyNormalization(
            self: *const Hooks,
        ) bool {
            return self.engine.verifyNormalization();
        }

        pub fn verifyNormalizationWithTolerance(
            self: *const Hooks,
            tolerance: f64,
        ) bool {
            return self.engine.verifyNormalizationWithTolerance(
                tolerance,
            );
        }
    };
};

test "timestamp conversion preserves representable values and clamps overflow" {
    try std.testing.expectEqual(
        @as(i64, 0),
        safeTimestampI64(0),
    );

    try std.testing.expectEqual(
        std.math.maxInt(i64),
        safeTimestampI64(std.math.maxInt(i128)),
    );

    try std.testing.expectEqual(
        std.math.minInt(i64),
        safeTimestampI64(std.math.minInt(i128)),
    );

    const timestamp: i128 =
        @as(i128, std.math.maxInt(i64)) + 100;

    const signal = try SignalState.initAt(
        1.0,
        0.0,
        1.0,
        timestamp,
    );

    try std.testing.expectEqual(
        timestamp,
        signal.timestamp,
    );

    try std.testing.expectEqual(
        std.math.maxInt(i64),
        signal.timestampI64(),
    );
}

test "signal input validation" {
    try std.testing.expectError(
        error.InvalidAmplitude,
        SignalState.init(-1.0, 0.0, 1.0),
    );

    try std.testing.expectError(
        error.InvalidAmplitude,
        SignalState.init(std.math.inf(f64), 0.0, 1.0),
    );

    try std.testing.expectError(
        error.InvalidPhase,
        SignalState.init(1.0, std.math.nan(f64), 1.0),
    );

    try std.testing.expectError(
        error.InvalidFrequency,
        SignalState.init(1.0, 0.0, std.math.inf(f64)),
    );
}

test "phase normalization and forward advancement" {
    var signal = try SignalState.initAt(
        2.0,
        -std.math.pi / 2.0,
        1.0,
        0,
    );

    try std.testing.expectApproxEqAbs(
        @as(f64, 1.5 * std.math.pi),
        signal.phase,
        1.0e-12,
    );

    try signal.advance(0.25);

    try std.testing.expect(
        signal.phase < 1.0e-12 or
            @abs(signal.phase - TAU) < 1.0e-12,
    );

    try std.testing.expectEqual(
        @as(f64, 2.0),
        signal.amplitude,
    );

    try std.testing.expectEqual(
        @as(f64, 1.0),
        signal.frequency,
    );

    try std.testing.expectError(
        error.InvalidTimeInterval,
        signal.advance(-1.0),
    );
}

test "negative frequency produces reverse phase evolution" {
    var signal = try SignalState.initAt(
        1.0,
        0.0,
        -1.0,
        0,
    );

    try signal.advance(0.25);

    try std.testing.expectApproxEqAbs(
        @as(f64, 1.5 * std.math.pi),
        signal.phase,
        1.0e-12,
    );
}

test "constructive interference preserves frequency and timestamp" {
    const left = try SignalState.initAt(
        2.0,
        0.0,
        10.0,
        100,
    );

    const right = try SignalState.initAt(
        3.0,
        0.0,
        10.0,
        200,
    );

    const combined = try left.combine(&right);

    try std.testing.expectApproxEqAbs(
        @as(f64, 5.0),
        combined.amplitude,
        1.0e-12,
    );

    try std.testing.expectEqual(
        @as(f64, 10.0),
        combined.frequency,
    );

    try std.testing.expectEqual(
        @as(i128, 200),
        combined.timestamp,
    );
}

test "destructive interference" {
    const left = try SignalState.initAt(
        1.0,
        0.0,
        1.0,
        0,
    );

    const right = try SignalState.initAt(
        1.0,
        std.math.pi,
        1.0,
        0,
    );

    const combined = try left.combine(&right);

    try std.testing.expect(
        combined.amplitude < 1.0e-12,
    );
}

test "distinct frequencies cannot be collapsed into one component" {
    const left = try SignalState.initAt(
        1.0,
        0.0,
        1.0,
        0,
    );

    const right = try SignalState.initAt(
        1.0,
        0.0,
        2.0,
        0,
    );

    try std.testing.expectError(
        error.IncompatibleFrequencies,
        left.combine(&right),
    );
}

test "signal combination rejects unrepresentable amplitude" {
    const amplitude = std.math.floatMax(f64);

    const left = try SignalState.initAt(
        amplitude,
        0.0,
        1.0,
        0,
    );

    const right = try SignalState.initAt(
        amplitude,
        0.0,
        1.0,
        0,
    );

    try std.testing.expectError(
        error.NumericalOverflow,
        left.combine(&right),
    );
}

test "activation trace handles zero and out of order timestamps" {
    const allocator = std.testing.allocator;

    var trace = try ActivationTrace.init(
        allocator,
        "activation-node",
    );

    defer trace.deinit();

    try trace.recordSignal(
        try SignalState.initAt(
            2.0,
            0.0,
            4.0,
            0,
        ),
    );

    try trace.recordSignal(
        try SignalState.initAt(
            4.0,
            0.0,
            6.0,
            -10,
        ),
    );

    try trace.recordSignal(
        try SignalState.initAt(
            6.0,
            0.0,
            8.0,
            20,
        ),
    );

    try std.testing.expectEqual(
        @as(usize, 3),
        trace.activation_count,
    );

    try std.testing.expectEqual(
        @as(i128, -10),
        trace.first_activation_time,
    );

    try std.testing.expectEqual(
        @as(i128, 20),
        trace.last_activation_time,
    );

    try std.testing.expectEqual(
        @as(i128, 30),
        trace.getDuration(),
    );

    try std.testing.expectApproxEqAbs(
        @as(f64, 4.0),
        trace.getAverageAmplitude(),
        1.0e-12,
    );

    try std.testing.expectApproxEqAbs(
        @as(f64, 6.0),
        trace.getAverageFrequency(),
        1.0e-12,
    );
}

test "activation duration saturates instead of overflowing" {
    var trace = try ActivationTrace.init(
        std.testing.allocator,
        "duration-node",
    );

    defer trace.deinit();

    try trace.recordSignal(
        try SignalState.initAt(
            1.0,
            0.0,
            1.0,
            std.math.minInt(i128),
        ),
    );

    try trace.recordSignal(
        try SignalState.initAt(
            1.0,
            0.0,
            1.0,
            std.math.maxInt(i128),
        ),
    );

    try std.testing.expectEqual(
        std.math.maxInt(i128),
        trace.getDuration(),
    );
}

test "bounded history preserves cumulative statistics and chronological order" {
    const allocator = std.testing.allocator;

    var trace = try ActivationTrace.initWithLimit(
        allocator,
        "bounded-history-node",
        3,
    );

    defer trace.deinit();

    for (0..10) |index| {
        try trace.recordSignal(
            try SignalState.initAt(
                @floatFromInt(index + 1),
                0.0,
                1.0,
                @intCast(index),
            ),
        );
    }

    try std.testing.expectEqual(
        @as(usize, 10),
        trace.activation_count,
    );

    try std.testing.expectEqual(
        @as(usize, 3),
        trace.signal_history.items.len,
    );

    try std.testing.expectApproxEqAbs(
        @as(f64, 5.5),
        trace.getAverageAmplitude(),
        1.0e-12,
    );

    const history = try trace.copyHistory(allocator);

    defer allocator.free(history);

    try std.testing.expectEqual(
        @as(i128, 7),
        history[0].timestamp,
    );

    try std.testing.expectEqual(
        @as(i128, 8),
        history[1].timestamp,
    );

    try std.testing.expectEqual(
        @as(i128, 9),
        history[2].timestamp,
    );
}

test "activation trace clones own independent allocations" {
    const allocator = std.testing.allocator;

    var original = try ActivationTrace.init(
        allocator,
        "clone-node",
    );

    defer original.deinit();

    try original.recordSignal(
        try SignalState.initAt(
            2.0,
            0.0,
            1.0,
            100,
        ),
    );

    var cloned = try original.clone(allocator);

    defer cloned.deinit();

    try cloned.recordSignal(
        try SignalState.initAt(
            4.0,
            0.0,
            1.0,
            200,
        ),
    );

    try std.testing.expectEqual(
        @as(usize, 1),
        original.activation_count,
    );

    try std.testing.expectEqual(
        @as(usize, 2),
        cloned.activation_count,
    );

    try std.testing.expectApproxEqAbs(
        @as(f64, 2.0),
        original.getAverageAmplitude(),
        1.0e-12,
    );

    try std.testing.expectApproxEqAbs(
        @as(f64, 3.0),
        cloned.getAverageAmplitude(),
        1.0e-12,
    );
}

fn activationAllocationFailureTest(
    allocator: Allocator,
) !void {
    var trace = try ActivationTrace.initWithLimit(
        allocator,
        "allocation-failure-node",
        8,
    );

    defer trace.deinit();

    for (0..32) |index| {
        try trace.recordSignal(
            try SignalState.initAt(
                @floatFromInt(index + 1),
                0.0,
                1.0,
                @intCast(index),
            ),
        );
    }

    var cloned = try trace.clone(allocator);

    defer cloned.deinit();

    const history = try cloned.copyHistory(allocator);

    defer allocator.free(history);

    try std.testing.expectEqual(
        @as(usize, 8),
        history.len,
    );

    try std.testing.expectEqual(
        @as(usize, 32),
        cloned.activation_count,
    );
}

test "activation trace allocation failure cleanup" {
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        activationAllocationFailureTest,
        .{},
    );
}

test "analyzer identifiers are reproducible and little endian" {
    const identifier = analyzerIdentifier(
        "deterministic-node",
    );

    const repeated = analyzerIdentifier(
        "deterministic-node",
    );

    try std.testing.expectEqualSlices(
        u8,
        &identifier,
        &repeated,
    );

    try std.testing.expectEqual(
        std.hash_map.hashString("deterministic-node"),
        std.mem.readInt(
            u64,
            identifier[0..8],
            .little,
        ),
    );

    try std.testing.expectEqual(
        @as(u64, 0),
        std.mem.readInt(
            u64,
            identifier[8..16],
            .little,
        ),
    );
}

test "activation map destruction releases owned keys" {
    const allocator = std.testing.allocator;

    var map = StringHashMap(f64).init(allocator);

    defer SignalPropagationEngine.deinitInferenceActivationMap(
        &map,
    );

    try map.ensureTotalCapacity(2);

    const first = try allocator.dupe(
        u8,
        "first-node",
    );

    map.putAssumeCapacityNoClobber(first, 1.0);

    const second = try allocator.dupe(
        u8,
        "second-node",
    );

    map.putAssumeCapacityNoClobber(second, 2.0);

    try std.testing.expectEqual(
        @as(f64, 1.0),
        map.get("first-node").?,
    );

    try std.testing.expectEqual(
        @as(f64, 2.0),
        map.get("second-node").?,
    );
}

const runtime_state = @import("z_runtime_state.zig");
pub const HistoryEntryType = runtime_state.HistoryEntryType;
pub const HistoryEntry = runtime_state.HistoryEntry;
pub const ExecutionAction = runtime_state.ExecutionAction;
pub const ExecutionHistoryEntry = runtime_state.ExecutionHistoryEntry;
pub const ZVariable = runtime_state.ZVariable;
pub const RelationalOperationType = runtime_state.RelationalOperationType;
pub const VariableState = runtime_state.VariableState;
pub const SystemState = runtime_state.SystemState;
pub const GateSpec = runtime_state.GateSpec;
pub const ZRuntime = runtime_state.ZRuntime;
