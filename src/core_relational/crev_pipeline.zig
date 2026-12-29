const std = @import("std");
const nsir_core = @import("nsir_core.zig");
const chaos_core = @import("chaos_core.zig");

const ArrayList = std.ArrayList;
const Allocator = std.mem.Allocator;
const StringHashMap = std.StringHashMap;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Complex = std.math.Complex;

pub const SelfSimilarRelationalGraph = nsir_core.SelfSimilarRelationalGraph;
pub const Node = nsir_core.Node;
pub const Edge = nsir_core.Edge;
pub const EdgeQuality = nsir_core.EdgeQuality;
pub const ChaosCoreKernel = chaos_core.ChaosCoreKernel;

fn clamp01(x: f64) f64 {
    if (!std.math.isFinite(x) or x < 0.0) return 0.0;
    if (x > 1.0) return 1.0;
    return x;
}

fn hashTripletFields(subject: []const u8, relation: []const u8, object: []const u8, confidence: f64, extraction_time: i128) [32]u8 {
    var h = Sha256.init(.{});
    h.update(subject);
    h.update(&[_]u8{0});
    h.update(relation);
    h.update(&[_]u8{0});
    h.update(object);
    h.update(&[_]u8{0});
    const conf_bits: u64 = @bitCast(confidence);
    var conf_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &conf_le, conf_bits, .little);
    h.update(&conf_le);
    var time_le: [16]u8 = undefined;
    std.mem.writeInt(i128, &time_le, extraction_time, .little);
    h.update(&time_le);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn hashTripletIdentity(subject: []const u8, relation: []const u8, object: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    h.update(subject);
    h.update(&[_]u8{0});
    h.update(relation);
    h.update(&[_]u8{0});
    h.update(object);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub const ExtractionStage = enum(u8) {
    tokenization = 0,
    triplet_extraction = 1,
    validation = 2,
    integration = 3,
    indexing = 4,

    pub fn toString(self: ExtractionStage) []const u8 {
        return switch (self) {
            .tokenization => "tokenization",
            .triplet_extraction => "triplet_extraction",
            .validation => "validation",
            .integration => "integration",
            .indexing => "indexing",
        };
    }

    pub fn fromString(s: []const u8) ?ExtractionStage {
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(t, "tokenization")) return .tokenization;
        if (std.ascii.eqlIgnoreCase(t, "triplet_extraction")) return .triplet_extraction;
        if (std.ascii.eqlIgnoreCase(t, "validation")) return .validation;
        if (std.ascii.eqlIgnoreCase(t, "integration")) return .integration;
        if (std.ascii.eqlIgnoreCase(t, "indexing")) return .indexing;
        return null;
    }

    pub fn next(self: ExtractionStage) ?ExtractionStage {
        return switch (self) {
            .tokenization => .triplet_extraction,
            .triplet_extraction => .validation,
            .validation => .integration,
            .integration => .indexing,
            .indexing => null,
        };
    }
};

const WordToken = struct {
    text: []const u8,
    start: usize,
    end: usize,
};

const MorphemeMatch = struct {
    match_start: usize,
    match_end: usize,
};

fn tokenizeIntoWords(text: []const u8, tokens: *ArrayList(WordToken)) !void {
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and (text[i] == ' ' or text[i] == '\t' or text[i] == '\n' or text[i] == '\r' or text[i] == ',' or text[i] == ';' or text[i] == ':')) {
            i += 1;
        }
        if (i >= text.len) break;
        const start = i;
        while (i < text.len and text[i] != ' ' and text[i] != '\t' and text[i] != '\n' and text[i] != '\r' and text[i] != ',' and text[i] != ';' and text[i] != ':') {
            i += 1;
        }
        if (start < i) {
            try tokens.append(.{ .text = text[start..i], .start = start, .end = i });
        }
    }
}

fn stemWord(word: []const u8) []const u8 {
    if (word.len > 5 and std.mem.endsWith(u8, word, "ting")) {
        return word[0 .. word.len - 4];
    }
    if (word.len > 4 and std.mem.endsWith(u8, word, "ing")) {
        if (word.len > 5 and word[word.len - 4] == word[word.len - 5]) {
            return word[0 .. word.len - 4];
        }
        return word[0 .. word.len - 3];
    }
    if (word.len > 4 and std.mem.endsWith(u8, word, "ated")) {
        return word[0 .. word.len - 4];
    }
    if (word.len > 3 and std.mem.endsWith(u8, word, "ed")) {
        if (word.len > 4 and word[word.len - 3] == word[word.len - 4]) {
            return word[0 .. word.len - 3];
        }
        return word[0 .. word.len - 2];
    }
    if (word.len > 4 and std.mem.endsWith(u8, word, "ies")) {
        return word[0 .. word.len - 3];
    }
    if (word.len > 4 and std.mem.endsWith(u8, word, "ches") or (word.len > 4 and std.mem.endsWith(u8, word, "shes")) or (word.len > 4 and std.mem.endsWith(u8, word, "sses"))) {
        return word[0 .. word.len - 2];
    }
    if (word.len > 3 and std.mem.endsWith(u8, word, "es")) {
        return word[0 .. word.len - 2];
    }
    if (word.len > 2 and std.mem.endsWith(u8, word, "s") and !std.mem.endsWith(u8, word, "ss") and !std.mem.endsWith(u8, word, "us")) {
        return word[0 .. word.len - 1];
    }
    if (word.len > 4 and std.mem.endsWith(u8, word, "ally")) {
        return word[0 .. word.len - 4];
    }
    if (word.len > 3 and std.mem.endsWith(u8, word, "ly")) {
        return word[0 .. word.len - 2];
    }
    if (word.len > 4 and std.mem.endsWith(u8, word, "ment")) {
        return word[0 .. word.len - 4];
    }
    if (word.len > 4 and std.mem.endsWith(u8, word, "ness")) {
        return word[0 .. word.len - 4];
    }
    if (word.len > 3 and std.mem.endsWith(u8, word, "er") and !std.mem.endsWith(u8, word, "ver") and !std.mem.endsWith(u8, word, "her")) {
        if (word.len > 4 and word[word.len - 3] == word[word.len - 4]) {
            return word[0 .. word.len - 3];
        }
        return word[0 .. word.len - 2];
    }
    if (word.len > 4 and std.mem.endsWith(u8, word, "est")) {
        return word[0 .. word.len - 3];
    }
    return word;
}

fn wordsMatchStem(a: []const u8, b: []const u8) bool {
    if (std.mem.eql(u8, a, b)) return true;
    var a_buf: [256]u8 = undefined;
    var b_buf: [256]u8 = undefined;
    if (a.len >= a_buf.len or b.len >= b_buf.len) return std.mem.eql(u8, a, b);
    const a_lower = std.ascii.lowerString(&a_buf, a);
    const b_lower = std.ascii.lowerString(&b_buf, b);
    if (std.mem.eql(u8, a_lower, b_lower)) return true;
    if (a_lower.len > 3 and std.mem.endsWith(u8, a_lower, "s") and
        std.mem.eql(u8, a_lower[0 .. a_lower.len - 1], b_lower)) return true;
    if (b_lower.len > 3 and std.mem.endsWith(u8, b_lower, "s") and
        std.mem.eql(u8, b_lower[0 .. b_lower.len - 1], a_lower)) return true;
    const a_stem = stemWord(a_lower);
    const b_stem = stemWord(b_lower);
    if (a_stem.len > 0 and b_stem.len > 0 and std.mem.eql(u8, a_stem, b_stem)) return true;
    return false;
}

fn matchPatternMorphemeAware(sentence: []const u8, pattern: []const u8, allocator: Allocator) !?MorphemeMatch {
    var sent_tokens = ArrayList(WordToken).init(allocator);
    defer sent_tokens.deinit();
    try tokenizeIntoWords(sentence, &sent_tokens);

    var pat_tokens = ArrayList(WordToken).init(allocator);
    defer pat_tokens.deinit();
    try tokenizeIntoWords(pattern, &pat_tokens);

    if (pat_tokens.items.len == 0 or sent_tokens.items.len == 0) return null;
    if (pat_tokens.items.len > sent_tokens.items.len) return null;

    var si: usize = 0;
    while (si <= sent_tokens.items.len - pat_tokens.items.len) {
        var all_match = true;
        for (pat_tokens.items, 0..) |pat_tok, pi| {
            if (!wordsMatchStem(sent_tokens.items[si + pi].text, pat_tok.text)) {
                all_match = false;
                break;
            }
        }
        if (all_match) {
            const last_idx = si + pat_tokens.items.len - 1;
            return MorphemeMatch{
                .match_start = sent_tokens.items[si].start,
                .match_end = sent_tokens.items[last_idx].end,
            };
        }
        si += 1;
    }
    return null;
}

fn entityGraphId(entity: []const u8) [64]u8 {
    var hash: [32]u8 = undefined;
    Sha256.hash(entity, &hash, .{});
    return std.fmt.bytesToHex(hash, .lower);
}

pub const RelationalTriplet = struct {
    subject: []u8,
    relation: []u8,
    object: []u8,
    confidence: f64,
    evidence_confidence: f64 = 0,
    source_hash: [32]u8,
    extraction_time: i128,
    allocator: Allocator,
    metadata: StringHashMap([]u8),
    memory_block: ?[chaos_core.ChaosCoreConfig.BLOCK_ID_SIZE]u8 = null,
    graph_nodes_added: [2]bool = .{ false, false },

    pub fn init(
        allocator: Allocator,
        subject: []const u8,
        relation: []const u8,
        object: []const u8,
        confidence_in: f64,
    ) !RelationalTriplet {
        const now = @as(i64, @truncate(std.time.nanoTimestamp()));

        const s = try allocator.dupe(u8, subject);
        errdefer allocator.free(s);
        const r = try allocator.dupe(u8, relation);
        errdefer allocator.free(r);
        const o = try allocator.dupe(u8, object);
        errdefer allocator.free(o);

        return RelationalTriplet{
            .subject = s,
            .relation = r,
            .object = o,
            .confidence = clamp01(confidence_in),
            .evidence_confidence = clamp01(confidence_in),
            .source_hash = hashTripletIdentity(subject, relation, object),
            .extraction_time = now,
            .allocator = allocator,
            .metadata = StringHashMap([]u8).init(allocator),
        };
    }

    pub fn initWithHash(
        allocator: Allocator,
        subject: []const u8,
        relation: []const u8,
        object: []const u8,
        confidence_in: f64,
        source_hash: [32]u8,
        extraction_time: i128,
    ) !RelationalTriplet {
        const s = try allocator.dupe(u8, subject);
        errdefer allocator.free(s);
        const r = try allocator.dupe(u8, relation);
        errdefer allocator.free(r);
        const o = try allocator.dupe(u8, object);
        errdefer allocator.free(o);

        return RelationalTriplet{
            .subject = s,
            .relation = r,
            .object = o,
            .confidence = clamp01(confidence_in),
            .evidence_confidence = clamp01(confidence_in),
            .source_hash = source_hash,
            .extraction_time = extraction_time,
            .allocator = allocator,
            .metadata = StringHashMap([]u8).init(allocator),
        };
    }

    pub fn deinit(self: *RelationalTriplet) void {
        self.allocator.free(self.subject);
        self.allocator.free(self.relation);
        self.allocator.free(self.object);

        var it = self.metadata.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.*);
        }
        self.metadata.deinit();

        self.subject = &[_]u8{};
        self.relation = &[_]u8{};
        self.object = &[_]u8{};
    }

    pub fn clone(self: *const RelationalTriplet, allocator: Allocator) !RelationalTriplet {
        var copy = try RelationalTriplet.initWithHash(
            allocator,
            self.subject,
            self.relation,
            self.object,
            self.confidence,
            self.source_hash,
            self.extraction_time,
        );
        errdefer copy.deinit();
        copy.evidence_confidence = self.evidence_confidence;
        var it = self.metadata.iterator();
        while (it.next()) |entry| try copy.setMetadata(entry.key_ptr.*, entry.value_ptr.*);
        return copy;
    }

    pub fn computeHash(self: *const RelationalTriplet) [32]u8 {
        return hashTripletFields(self.subject, self.relation, self.object, self.confidence, self.extraction_time);
    }

    pub fn setMetadata(self: *RelationalTriplet, key: []const u8, value: []const u8) !void {
        const v_copy = try self.allocator.dupe(u8, value);
        errdefer self.allocator.free(v_copy);

        if (self.metadata.getPtr(key)) |existing_v| {
            self.allocator.free(existing_v.*);
            existing_v.* = v_copy;
            return;
        }

        const k_copy = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(k_copy);

        try self.metadata.put(k_copy, v_copy);
    }

    pub fn getMetadata(self: *const RelationalTriplet, key: []const u8) ?[]const u8 {
        if (self.metadata.get(key)) |v| return v;
        return null;
    }

    pub fn equals(self: *const RelationalTriplet, other: *const RelationalTriplet) bool {
        return std.mem.eql(u8, self.subject, other.subject) and
            std.mem.eql(u8, self.relation, other.relation) and
            std.mem.eql(u8, self.object, other.object);
    }

    pub fn hashEquals(self: *const RelationalTriplet, other: *const RelationalTriplet) bool {
        return std.mem.eql(u8, self.source_hash[0..], other.source_hash[0..]);
    }

    pub fn toGraphElements(self: *const RelationalTriplet, allocator: Allocator) !struct {
        subject_node: Node,
        object_node: Node,
        edge: Edge,
    } {
        const subject_id_str = entityGraphId(self.subject);
        const object_id_str = entityGraphId(self.object);

        const c = clamp01(self.confidence);
        const imag_sq = 1.0 - c * c;
        const imag = @sqrt(@max(0.0, imag_sq));
        const quantum_state = Complex(f64).init(c, imag);

        const period_ns: i128 = 360 * 1_000_000_000;
        const mod_ns: i128 = @mod(self.extraction_time, period_ns);
        const phase = @as(f64, @floatFromInt(mod_ns)) / @as(f64, @floatFromInt(period_ns)) * std.math.pi * 2.0;

        var subject_node = try Node.initWithComplex(
            allocator,
            subject_id_str[0..],
            self.subject,
            quantum_state,
            phase,
        );
        errdefer subject_node.deinit();
        try subject_node.setMetadata("type", "entity");
        try subject_node.setMetadata("role", "subject");

        var object_node = try Node.initWithComplex(
            allocator,
            object_id_str[0..],
            self.object,
            quantum_state,
            phase,
        );
        errdefer object_node.deinit();
        try object_node.setMetadata("type", "entity");
        try object_node.setMetadata("role", "object");

        var edge = try Edge.init(
            allocator,
            subject_id_str[0..],
            object_id_str[0..],
            .coherent,
            c,
            quantum_state,
            1.0,
        );
        errdefer edge.deinit();
        try edge.setMetadata("relation", self.relation);

        var conf_buf: [64]u8 = undefined;
        const conf_str = try std.fmt.bufPrint(conf_buf[0..], "{d:.6}", .{c});
        try edge.setMetadata("confidence", conf_str);

        return .{
            .subject_node = subject_node,
            .object_node = object_node,
            .edge = edge,
        };
    }
};

pub const ValidationResult = struct {
    triplet: *RelationalTriplet,
    is_valid: bool,
    confidence_adjusted: f64,
    validation_method: []const u8,
    conflicts: ArrayList(*RelationalTriplet),
    anomaly_score: f64,
    validation_time: i128,
    allocator: Allocator,

    pub fn init(allocator: Allocator, triplet: *RelationalTriplet) ValidationResult {
        return ValidationResult{
            .triplet = triplet,
            .is_valid = true,
            .confidence_adjusted = triplet.confidence,
            .validation_method = "",
            .conflicts = ArrayList(*RelationalTriplet).init(allocator),
            .anomaly_score = 0.0,
            .validation_time = @as(i64, @truncate(std.time.nanoTimestamp())),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *ValidationResult) void {
        self.conflicts.deinit();
    }

    pub fn addConflict(self: *ValidationResult, conflict: *RelationalTriplet) !void {
        try self.conflicts.append(conflict);
    }

    pub fn hasConflicts(self: *const ValidationResult) bool {
        return self.conflicts.items.len > 0;
    }

    pub fn conflictCount(self: *const ValidationResult) usize {
        return self.conflicts.items.len;
    }

    pub fn setValidationMethod(self: *ValidationResult, method: []const u8) void {
        self.validation_method = method;
    }
};

pub const KnowledgeGraphIndex = struct {
    subject_index: StringHashMap(ArrayList(*RelationalTriplet)),
    relation_index: StringHashMap(ArrayList(*RelationalTriplet)),
    object_index: StringHashMap(ArrayList(*RelationalTriplet)),
    all_triplets: ArrayList(*RelationalTriplet),
    allocator: Allocator,

    pub fn init(allocator: Allocator) KnowledgeGraphIndex {
        return KnowledgeGraphIndex{
            .subject_index = StringHashMap(ArrayList(*RelationalTriplet)).init(allocator),
            .relation_index = StringHashMap(ArrayList(*RelationalTriplet)).init(allocator),
            .object_index = StringHashMap(ArrayList(*RelationalTriplet)).init(allocator),
            .all_triplets = ArrayList(*RelationalTriplet).init(allocator),
            .allocator = allocator,
        };
    }

    fn deinitIndexMap(self: *KnowledgeGraphIndex, map: *StringHashMap(ArrayList(*RelationalTriplet))) void {
        var it = map.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.*.deinit();
        }
        map.deinit();
    }

    pub fn deinit(self: *KnowledgeGraphIndex) void {
        self.deinitIndexMap(&self.subject_index);
        self.deinitIndexMap(&self.relation_index);
        self.deinitIndexMap(&self.object_index);

        for (self.all_triplets.items) |triplet| {
            triplet.deinit();
            self.allocator.destroy(triplet);
        }
        self.all_triplets.deinit();
    }

    fn indexIntoMap(
        self: *KnowledgeGraphIndex,
        map: *StringHashMap(ArrayList(*RelationalTriplet)),
        key: []const u8,
        triplet: *RelationalTriplet,
    ) !void {
        if (map.getPtr(key)) |list| {
            try list.append(triplet);
            return;
        }

        const key_copy = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(key_copy);
        var list = ArrayList(*RelationalTriplet).init(self.allocator);
        errdefer list.deinit();
        try list.append(triplet);
        try map.putNoClobber(key_copy, list);
    }

    pub fn index(self: *KnowledgeGraphIndex, triplet: *RelationalTriplet) !void {
        try self.all_triplets.ensureUnusedCapacity(1);
        try self.indexIntoMap(&self.subject_index, triplet.subject, triplet);
        errdefer _ = self.removeFromMap(&self.subject_index, triplet.subject, triplet);
        try self.indexIntoMap(&self.relation_index, triplet.relation, triplet);
        errdefer _ = self.removeFromMap(&self.relation_index, triplet.relation, triplet);
        try self.indexIntoMap(&self.object_index, triplet.object, triplet);
        self.all_triplets.appendAssumeCapacity(triplet);
    }

    pub fn query(
        self: *KnowledgeGraphIndex,
        subject: ?[]const u8,
        relation: ?[]const u8,
        object: ?[]const u8,
        allocator: Allocator,
    ) !ArrayList(*RelationalTriplet) {
        var results = ArrayList(*RelationalTriplet).init(allocator);
        errdefer results.deinit();

        if (subject == null and relation == null and object == null) {
            try results.appendSlice(self.all_triplets.items);
            return results;
        }

        var best: ?*ArrayList(*RelationalTriplet) = null;
        var best_len: usize = std.math.maxInt(usize);

        if (subject) |s| {
            if (self.subject_index.getPtr(s)) |list| {
                if (list.items.len < best_len) {
                    best = list;
                    best_len = list.items.len;
                }
            } else {
                return results;
            }
        }

        if (relation) |r| {
            if (self.relation_index.getPtr(r)) |list| {
                if (list.items.len < best_len) {
                    best = list;
                    best_len = list.items.len;
                }
            } else {
                return results;
            }
        }

        if (object) |o| {
            if (self.object_index.getPtr(o)) |list| {
                if (list.items.len < best_len) {
                    best = list;
                    best_len = list.items.len;
                }
            } else {
                return results;
            }
        }

        const cands = best orelse return results;

        for (cands.items) |t| {
            if (subject) |s| {
                if (!std.mem.eql(u8, t.subject, s)) continue;
            }
            if (relation) |r| {
                if (!std.mem.eql(u8, t.relation, r)) continue;
            }
            if (object) |o| {
                if (!std.mem.eql(u8, t.object, o)) continue;
            }
            try results.append(t);
        }

        return results;
    }

    fn queryMorphemeAware(
        self: *KnowledgeGraphIndex,
        subject: ?[]const u8,
        relation: ?[]const u8,
        object: ?[]const u8,
        allocator: Allocator,
    ) !ArrayList(*RelationalTriplet) {
        var results = ArrayList(*RelationalTriplet).init(allocator);
        errdefer results.deinit();

        for (self.all_triplets.items) |t| {
            if (subject) |value| if (!wordsMatchStem(value, t.subject)) continue;
            if (relation) |value| if (!wordsMatchStem(value, t.relation)) continue;
            if (object) |value| if (!wordsMatchStem(value, t.object)) continue;
            try results.append(t);
        }

        return results;
    }

    pub fn queryBySubject(self: *KnowledgeGraphIndex, subject: []const u8) []*RelationalTriplet {
        if (self.subject_index.getPtr(subject)) |list| return list.items;
        return &[_]*RelationalTriplet{};
    }

    pub fn queryByRelation(self: *KnowledgeGraphIndex, relation: []const u8) []*RelationalTriplet {
        if (self.relation_index.getPtr(relation)) |list| return list.items;
        return &[_]*RelationalTriplet{};
    }

    pub fn queryByObject(self: *KnowledgeGraphIndex, object: []const u8) []*RelationalTriplet {
        if (self.object_index.getPtr(object)) |list| return list.items;
        return &[_]*RelationalTriplet{};
    }

    fn removeFromList(list: *ArrayList(*RelationalTriplet), triplet: *RelationalTriplet) bool {
        var removed_any = false;
        var i: usize = 0;
        while (i < list.items.len) {
            if (list.items[i] == triplet) {
                _ = list.orderedRemove(i);
                removed_any = true;
            } else {
                i += 1;
            }
        }
        return removed_any;
    }

    fn removeFromMap(
        self: *KnowledgeGraphIndex,
        map: *StringHashMap(ArrayList(*RelationalTriplet)),
        key: []const u8,
        triplet: *RelationalTriplet,
    ) bool {
        if (map.getPtr(key)) |list| {
            const removed = removeFromList(list, triplet);
            if (removed and list.items.len == 0) {
                if (map.fetchRemove(key)) |kv| {
                    self.allocator.free(kv.key);
                    kv.value.deinit();
                }
            }
            return removed;
        }
        return false;
    }

    pub fn remove(self: *KnowledgeGraphIndex, triplet: *RelationalTriplet) bool {
        var removed_any = false;

        removed_any = self.removeFromMap(&self.subject_index, triplet.subject, triplet) or removed_any;
        removed_any = self.removeFromMap(&self.relation_index, triplet.relation, triplet) or removed_any;
        removed_any = self.removeFromMap(&self.object_index, triplet.object, triplet) or removed_any;

        var i: usize = 0;
        while (i < self.all_triplets.items.len) {
            if (self.all_triplets.items[i] == triplet) {
                _ = self.all_triplets.orderedRemove(i);
                removed_any = true;
            } else {
                i += 1;
            }
        }

        return removed_any;
    }

    pub fn count(self: *const KnowledgeGraphIndex) usize {
        return self.all_triplets.items.len;
    }

    pub fn getUniqueSubjects(self: *const KnowledgeGraphIndex) usize {
        return self.subject_index.count();
    }

    pub fn getUniqueRelations(self: *const KnowledgeGraphIndex) usize {
        return self.relation_index.count();
    }

    pub fn getUniqueObjects(self: *const KnowledgeGraphIndex) usize {
        return self.object_index.count();
    }
};

pub const StreamBuffer = struct {
    buffer: []?*RelationalTriplet,
    capacity: usize,
    head: usize,
    tail: usize,
    size: usize,
    allocator: Allocator,
    overflow_count: usize,
    total_pushed: usize,
    total_popped: usize,

    pub fn init(allocator: Allocator, capacity: usize) !StreamBuffer {
        const buf = try allocator.alloc(?*RelationalTriplet, capacity);
        @memset(buf, null);
        return StreamBuffer{
            .buffer = buf,
            .capacity = capacity,
            .head = 0,
            .tail = 0,
            .size = 0,
            .allocator = allocator,
            .overflow_count = 0,
            .total_pushed = 0,
            .total_popped = 0,
        };
    }

    pub fn deinit(self: *StreamBuffer) void {
        self.allocator.free(self.buffer);
        self.buffer = &[_]?*RelationalTriplet{};
        self.capacity = 0;
        self.head = 0;
        self.tail = 0;
        self.size = 0;
    }

    pub fn push(self: *StreamBuffer, triplet: *RelationalTriplet) bool {
        if (self.capacity == 0) {
            self.overflow_count += 1;
            return false;
        }
        if (self.isFull()) {
            self.overflow_count += 1;
            return false;
        }
        self.buffer[self.tail] = triplet;
        self.tail = (self.tail + 1) % self.capacity;
        self.size += 1;
        self.total_pushed += 1;
        return true;
    }

    pub fn pop(self: *StreamBuffer) ?*RelationalTriplet {
        if (self.isEmpty()) return null;
        const t = self.buffer[self.head];
        self.buffer[self.head] = null;
        self.head = (self.head + 1) % self.capacity;
        self.size -= 1;
        self.total_popped += 1;
        return t;
    }

    fn remove(self: *StreamBuffer, triplet: *RelationalTriplet) void {
        const count = self.getSize();
        for (0..count) |offset| {
            if (self.peekAt(offset) != triplet) continue;
            for (offset..count - 1) |index| {
                self.buffer[(self.head + index) % self.capacity] = self.peekAt(index + 1);
            }
            self.tail = (self.tail + self.capacity - 1) % self.capacity;
            self.buffer[self.tail] = null;
            self.size -= 1;
            return;
        }
    }

    pub fn peek(self: *const StreamBuffer) ?*RelationalTriplet {
        if (self.isEmpty()) return null;
        return self.buffer[self.head];
    }

    pub fn peekAt(self: *const StreamBuffer, offset: usize) ?*RelationalTriplet {
        if (offset >= self.size) return null;
        if (self.capacity == 0) return null;
        const idx = (self.head + offset) % self.capacity;
        return self.buffer[idx];
    }

    pub fn isFull(self: *const StreamBuffer) bool {
        return self.capacity != 0 and self.size >= self.capacity;
    }

    pub fn isEmpty(self: *const StreamBuffer) bool {
        return self.size == 0;
    }

    pub fn getSize(self: *const StreamBuffer) usize {
        return self.size;
    }

    pub fn getCapacity(self: *const StreamBuffer) usize {
        return self.capacity;
    }

    pub fn clear(self: *StreamBuffer) void {
        if (self.capacity != 0) {
            @memset(self.buffer, null);
        }
        self.head = 0;
        self.tail = 0;
        self.size = 0;
    }

    pub fn getUtilization(self: *const StreamBuffer) f64 {
        if (self.capacity == 0) return 0.0;
        return @as(f64, @floatFromInt(self.size)) / @as(f64, @floatFromInt(self.capacity));
    }
};

pub const PipelineResult = struct {
    triplets_extracted: usize,
    triplets_validated: usize,
    triplets_integrated: usize,
    conflicts_resolved: usize,
    processing_time_ns: i128,
    stage: ExtractionStage,
    success: bool,
    error_message: ?[]const u8,

    pub fn init() PipelineResult {
        return PipelineResult{
            .triplets_extracted = 0,
            .triplets_validated = 0,
            .triplets_integrated = 0,
            .conflicts_resolved = 0,
            .processing_time_ns = 0,
            .stage = .tokenization,
            .success = true,
            .error_message = null,
        };
    }

    pub fn merge(self: *PipelineResult, other: PipelineResult) void {
        self.triplets_extracted += other.triplets_extracted;
        self.triplets_validated += other.triplets_validated;
        self.triplets_integrated += other.triplets_integrated;
        self.conflicts_resolved += other.conflicts_resolved;
        self.processing_time_ns += other.processing_time_ns;
        self.success = self.success and other.success;
        if (self.error_message == null) self.error_message = other.error_message;
    }
};

pub const PipelineStatistics = struct {
    total_extractions: usize,
    total_validations: usize,
    total_integrations: usize,
    average_confidence: f64,
    conflict_rate: f64,
    throughput: f64,
    buffer_utilization: f64,
    unique_subjects: usize,
    unique_relations: usize,
    unique_objects: usize,
    uptime_ms: i64,

    pub fn init() PipelineStatistics {
        return PipelineStatistics{
            .total_extractions = 0,
            .total_validations = 0,
            .total_integrations = 0,
            .average_confidence = 0.0,
            .conflict_rate = 0.0,
            .throughput = 0.0,
            .buffer_utilization = 0.0,
            .unique_subjects = 0,
            .unique_relations = 0,
            .unique_objects = 0,
            .uptime_ms = 0,
        };
    }
};

pub const RelationPattern = struct {
    pattern: []const u8,
    relation_type: []const u8,
    weight: f64,
};

pub const TokenizerConfig = struct {
    min_entity_length: usize,
    max_entity_length: usize,
    min_confidence_threshold: f64,
    enable_coreference: bool,
    language: []const u8,

    pub fn default() TokenizerConfig {
        return TokenizerConfig{
            .min_entity_length = 2,
            .max_entity_length = 100,
            .min_confidence_threshold = 0.3,
            .enable_coreference = true,
            .language = "en",
        };
    }
};

pub const InferenceHook = struct {
    pre_process: ?*const fn (*anyopaque, []const u8) void,
    post_process: ?*const fn (*anyopaque, *PipelineResult) void,
    pre_query: ?*const fn (*anyopaque, ?[]const u8, ?[]const u8, ?[]const u8) void,
    post_query: ?*const fn (*anyopaque, usize) void,
    context: *anyopaque,
};

const KnowledgeStore = struct {
    path: []const u8,
    basename: []const u8,
    directory: std.fs.Dir,
    lock: std.fs.File,
    needs_sync: bool = false,

    const version: u32 = 1;
    const max_triplets = 10_000;
    const max_field_bytes = 256;
    const max_metadata = 8;
    const max_snapshot_bytes = 64 * 1024 * 1024;

    const Metadata = struct { key: []const u8, value: []const u8 };
    const Record = struct {
        subject: []const u8,
        relation: []const u8,
        object: []const u8,
        confidence: f64,
        evidence_confidence: ?f64 = null,
        source_hash: [32]u8,
        extraction_time: i128,
        metadata: []const Metadata,
    };
    const Snapshot = struct { version: u32, triplets: []const Record };

    fn init(allocator: Allocator, path: []const u8, previous: ?KnowledgeStore) !KnowledgeStore {
        const parent = std.fs.path.dirname(path) orelse ".";
        var directory = try std.fs.cwd().openDir(parent, .{ .iterate = true });
        errdefer directory.close();
        const canonical_parent = try directory.realpathAlloc(allocator, ".");
        defer allocator.free(canonical_parent);
        const basename = std.fs.path.basename(path);
        const canonical_path = try std.fs.path.join(allocator, &.{ canonical_parent, basename });
        errdefer allocator.free(canonical_path);

        const lock = if (previous != null and std.mem.eql(u8, previous.?.path, canonical_path)) blk: {
            const handle = try std.posix.dup(previous.?.lock.handle);
            errdefer std.posix.close(handle);
            _ = try std.posix.fcntl(handle, std.posix.F.SETFD, std.posix.FD_CLOEXEC);
            break :blk std.fs.File{ .handle = handle };
        } else blk: {
            const lock_name = try std.fmt.allocPrint(allocator, "{s}.lock", .{basename});
            defer allocator.free(lock_name);
            break :blk try directory.createFile(lock_name, .{
                .truncate = false,
                .mode = 0o600,
                .lock = .exclusive,
                .lock_nonblocking = true,
            });
        };
        return .{
            .path = canonical_path,
            .basename = std.fs.path.basename(canonical_path),
            .directory = directory,
            .lock = lock,
        };
    }

    fn deinit(self: *KnowledgeStore, allocator: Allocator) void {
        self.lock.close();
        self.directory.close();
        allocator.free(self.path);
    }

    fn validField(field: []const u8) bool {
        return field.len > 0 and field.len <= max_field_bytes and std.unicode.utf8ValidateSlice(field);
    }

    fn validateRecord(triplet: *const RelationalTriplet) !void {
        if (!validField(triplet.subject) or !validField(triplet.relation) or !validField(triplet.object) or
            !std.math.isFinite(triplet.confidence) or triplet.confidence <= 0 or
            !std.math.isFinite(triplet.evidence_confidence) or triplet.evidence_confidence < triplet.confidence or
            triplet.evidence_confidence > 1 or triplet.metadata.count() > max_metadata)
            return error.InvalidKnowledgeRecord;

        var metadata = triplet.metadata.iterator();
        while (metadata.next()) |entry| {
            if (!validField(entry.key_ptr.*) or entry.value_ptr.*.len > max_field_bytes or
                !std.unicode.utf8ValidateSlice(entry.value_ptr.*))
                return error.InvalidKnowledgeRecord;
        }
    }

    fn save(self: *KnowledgeStore, pipeline: *CREVPipeline, candidate: *RelationalTriplet, replaced: []*RelationalTriplet) !void {
        var file = try std.fs.AtomicFile.init(self.basename, 0o600, self.directory, false);
        defer file.deinit();
        var buffered = std.io.bufferedWriter(file.file.writer());
        const writer = buffered.writer();
        try writer.print("{{\"version\":{d},\"triplets\":[", .{version});
        var first = true;
        for (pipeline.knowledge_index.all_triplets.items) |triplet| {
            if (triplet != candidate and std.mem.indexOfScalar(*RelationalTriplet, replaced, triplet) != null) continue;
            if (!first) try writer.writeByte(',');
            first = false;

            var metadata_buffer: [max_metadata]Metadata = undefined;
            var metadata = triplet.metadata.iterator();
            var count: usize = 0;
            while (metadata.next()) |entry| : (count += 1) {
                metadata_buffer[count] = .{ .key = entry.key_ptr.*, .value = entry.value_ptr.* };
            }
            try std.json.stringify(Record{
                .subject = triplet.subject,
                .relation = triplet.relation,
                .object = triplet.object,
                .confidence = triplet.confidence,
                .evidence_confidence = triplet.evidence_confidence,
                .source_hash = triplet.source_hash,
                .extraction_time = triplet.extraction_time,
                .metadata = metadata_buffer[0..count],
            }, .{}, writer);
        }
        try writer.writeAll("]}");
        try buffered.flush();
        if (try file.file.getEndPos() > max_snapshot_bytes) return error.KnowledgeCapacityExceeded;
        try file.file.sync();
        try file.finish();
        self.needs_sync = true;
    }
};

const QueryWords = struct {
    text: []const u8,
    offset: usize = 0,

    fn isWordByte(byte: u8) bool {
        return std.ascii.isAlphanumeric(byte) or byte >= 0x80 or byte == '\'';
    }

    fn next(self: *QueryWords) ?[]const u8 {
        while (self.offset < self.text.len and !isWordByte(self.text[self.offset])) self.offset += 1;
        const start = self.offset;
        while (self.offset < self.text.len and isWordByte(self.text[self.offset])) self.offset += 1;
        return if (self.offset > start) self.text[start..self.offset] else null;
    }
};

fn startsWithQuestionWord(sentence: []const u8) bool {
    var words = QueryWords{ .text = sentence };
    const first = words.next() orelse return false;
    const question_words = [_][]const u8{ "what", "which", "who", "whom", "whose", "where", "when", "why", "how" };
    for (question_words) |word| {
        if (std.ascii.eqlIgnoreCase(first, word)) return true;
    }
    return false;
}

fn promptContains(terms: []const []const u8, phrase: []const u8) bool {
    var words = QueryWords{ .text = phrase };
    const first = words.next() orelse return false;
    for (terms, 0..) |term, index| {
        if (!wordsMatchStem(first, term)) continue;
        var rest = words;
        var remaining = index + 1;
        while (rest.next()) |word| : (remaining += 1) {
            if (remaining == terms.len or !wordsMatchStem(word, terms[remaining])) break;
        } else return true;
    }
    return false;
}

pub const InferenceCue = struct {
    text: []const u8,
    direct: bool = false,
    confidence: f64,
};

pub const CREVPipeline = struct {
    kernel: *ChaosCoreKernel,
    triplet_buffer: StreamBuffer,
    knowledge_index: KnowledgeGraphIndex,
    validation_threshold: f64,
    extraction_count: usize,
    validation_count: usize,
    integration_count: usize,
    conflict_count: usize,
    allocator: Allocator,
    start_time: i128,
    total_confidence_sum: f64,
    relation_patterns: ArrayList(RelationPattern),
    default_pattern_count: usize = 0,
    graph: ?*SelfSimilarRelationalGraph = null,
    store: ?KnowledgeStore = null,
    tokenizer_config: TokenizerConfig,
    relation_statistics: StringHashMap(RelationStatistics),
    entity_statistics: StringHashMap(EntityStatistics),
    is_running: bool,
    inference_hooks: ArrayList(InferenceHook),

    pub const RelationStatistics = struct {
        count: usize,
        total_confidence: f64,
        m2: f64,
        avg_confidence: f64,

        pub fn init() RelationStatistics {
            return RelationStatistics{
                .count = 0,
                .total_confidence = 0.0,
                .m2 = 0.0,
                .avg_confidence = 0.0,
            };
        }

        pub fn update(self: *RelationStatistics, confidence_in: f64) void {
            const x = clamp01(confidence_in);
            self.count += 1;
            self.total_confidence += x;
            const delta = x - self.avg_confidence;
            self.avg_confidence += delta / @as(f64, @floatFromInt(self.count));
            const delta2 = x - self.avg_confidence;
            self.m2 += delta * delta2;
        }

        fn remove(self: *RelationStatistics, confidence: f64) void {
            if (self.count <= 1) {
                self.* = RelationStatistics.init();
                return;
            }
            const delta = confidence - self.avg_confidence;
            self.count -= 1;
            self.avg_confidence -= delta / @as(f64, @floatFromInt(self.count));
            self.m2 = @max(0.0, self.m2 - delta * (confidence - self.avg_confidence));
            self.total_confidence -= confidence;
        }

        pub fn getVariance(self: *const RelationStatistics) f64 {
            if (self.count < 2) return 0.0;
            const v = self.m2 / @as(f64, @floatFromInt(self.count - 1));
            return @max(0.0, v);
        }

        pub fn getStdDev(self: *const RelationStatistics) f64 {
            return @sqrt(self.getVariance());
        }
    };

    pub const EntityStatistics = struct {
        count: usize,
        as_subject: usize,
        as_object: usize,
        total_confidence: f64,

        pub fn init() EntityStatistics {
            return EntityStatistics{
                .count = 0,
                .as_subject = 0,
                .as_object = 0,
                .total_confidence = 0.0,
            };
        }
    };

    pub fn init(allocator: Allocator, kernel: *ChaosCoreKernel) !CREVPipeline {
        var pipeline = CREVPipeline{
            .kernel = kernel,
            .triplet_buffer = try StreamBuffer.init(allocator, 10000),
            .knowledge_index = KnowledgeGraphIndex.init(allocator),
            .validation_threshold = 0.5,
            .extraction_count = 0,
            .validation_count = 0,
            .integration_count = 0,
            .conflict_count = 0,
            .allocator = allocator,
            .start_time = @as(i64, @truncate(std.time.nanoTimestamp())),
            .total_confidence_sum = 0.0,
            .relation_patterns = ArrayList(RelationPattern).init(allocator),
            .tokenizer_config = TokenizerConfig.default(),
            .relation_statistics = StringHashMap(RelationStatistics).init(allocator),
            .entity_statistics = StringHashMap(EntityStatistics).init(allocator),
            .is_running = true,
            .inference_hooks = ArrayList(InferenceHook).init(allocator),
        };
        errdefer pipeline.deinit();
        pipeline.initializeDefaultPatterns() catch |err| {
            pipeline.default_pattern_count = pipeline.relation_patterns.items.len;
            return err;
        };
        pipeline.default_pattern_count = pipeline.relation_patterns.items.len;
        return pipeline;
    }

    fn initializeDefaultPatterns(self: *CREVPipeline) !void {
        try self.relation_patterns.append(.{ .pattern = " is a ", .relation_type = "is_a", .weight = 0.9 });
        try self.relation_patterns.append(.{ .pattern = " is ", .relation_type = "is", .weight = 0.7 });
        try self.relation_patterns.append(.{ .pattern = " has ", .relation_type = "has", .weight = 0.8 });
        try self.relation_patterns.append(.{ .pattern = " contains ", .relation_type = "contains", .weight = 0.85 });
        try self.relation_patterns.append(.{ .pattern = " belongs to ", .relation_type = "belongs_to", .weight = 0.85 });
        try self.relation_patterns.append(.{ .pattern = " part of ", .relation_type = "part_of", .weight = 0.85 });
        try self.relation_patterns.append(.{ .pattern = " located in ", .relation_type = "located_in", .weight = 0.8 });
        try self.relation_patterns.append(.{ .pattern = " works at ", .relation_type = "works_at", .weight = 0.8 });
        try self.relation_patterns.append(.{ .pattern = " created ", .relation_type = "created", .weight = 0.75 });
        try self.relation_patterns.append(.{ .pattern = " owns ", .relation_type = "owns", .weight = 0.8 });
        try self.relation_patterns.append(.{ .pattern = " uses ", .relation_type = "uses", .weight = 0.7 });
        try self.relation_patterns.append(.{ .pattern = " produces ", .relation_type = "produces", .weight = 0.75 });
        try self.relation_patterns.append(.{ .pattern = " causes ", .relation_type = "causes", .weight = 0.7 });
        try self.relation_patterns.append(.{ .pattern = " leads to ", .relation_type = "leads_to", .weight = 0.7 });
        try self.relation_patterns.append(.{ .pattern = " related to ", .relation_type = "related_to", .weight = 0.5 });
        try self.relation_patterns.append(.{ .pattern = " is an ", .relation_type = "is_a", .weight = 0.9 });
        try self.relation_patterns.append(.{ .pattern = " is part of ", .relation_type = "part_of", .weight = 0.85 });
        try self.relation_patterns.append(.{ .pattern = " is located in ", .relation_type = "located_in", .weight = 0.8 });
        try self.relation_patterns.append(.{ .pattern = " is related to ", .relation_type = "related_to", .weight = 0.5 });
        try self.relation_patterns.append(.{ .pattern = " is not an ", .relation_type = "is_not", .weight = 0.9 });
        try self.relation_patterns.append(.{ .pattern = " is not a ", .relation_type = "is_not", .weight = 0.9 });
        try self.relation_patterns.append(.{ .pattern = " lacks ", .relation_type = "lacks", .weight = 0.8 });
        try self.relation_patterns.append(.{ .pattern = " does not own ", .relation_type = "does_not_own", .weight = 0.8 });
        try self.relation_patterns.append(.{ .pattern = " excludes ", .relation_type = "excludes", .weight = 0.85 });
        try self.relation_patterns.append(.{ .pattern = " prevents ", .relation_type = "prevents", .weight = 0.7 });
    }

    pub fn deinit(self: *CREVPipeline) void {
        self.is_running = false;
        self.triplet_buffer.deinit();
        self.knowledge_index.deinit();
        for (self.relation_patterns.items[self.default_pattern_count..]) |pattern| {
            self.allocator.free(pattern.pattern);
            self.allocator.free(pattern.relation_type);
        }
        self.relation_patterns.deinit();
        if (self.store) |*store| store.deinit(self.allocator);

        var rel_it = self.relation_statistics.iterator();
        while (rel_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.relation_statistics.deinit();

        var ent_it = self.entity_statistics.iterator();
        while (ent_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.entity_statistics.deinit();

        self.inference_hooks.deinit();
    }

    pub fn processTextStream(self: *CREVPipeline, text: []const u8) !PipelineResult {
        if (!self.is_running) return error.PipelineStopped;
        const timer = try std.time.Timer.start();
        return self.processTriplets(try self.extractTriplets(text), timer);
    }

    pub fn processStructuredDataStream(self: *CREVPipeline, data: []const u8) !PipelineResult {
        if (!self.is_running) return error.PipelineStopped;
        const timer = try std.time.Timer.start();
        return self.processTriplets(try self.extractTripletsFromStructured(data), timer);
    }

    pub fn processImageMetadataStream(self: *CREVPipeline, metadata: []const u8) !PipelineResult {
        if (!self.is_running) return error.PipelineStopped;
        const timer = try std.time.Timer.start();
        return self.processTriplets(try self.extractTripletsFromImageMetadata(metadata), timer);
    }

    fn processTriplets(self: *CREVPipeline, extracted: ArrayList(*RelationalTriplet), start: std.time.Timer) !PipelineResult {
        var triplets = extracted;
        var consumed: usize = 0;
        defer {
            for (triplets.items[consumed..]) |triplet| self.destroyTriplet(triplet);
            triplets.deinit();
        }

        var result = PipelineResult.init();
        result.triplets_extracted = triplets.items.len;
        self.extraction_count += triplets.items.len;

        for (triplets.items) |triplet| {
            var validation = try self.validateTriplet(triplet);
            defer validation.deinit();
            self.validation_count += 1;

            if (!validation.is_valid) {
                self.destroyTriplet(triplet);
                consumed += 1;
                continue;
            }

            result.triplets_validated += 1;
            triplet.confidence = validation.confidence_adjusted;
            const resolution = try self.resolveConflicts(triplet, validation.conflicts.items);
            if (resolution == triplet and try self.commitTriplet(triplet, false)) {
                result.triplets_integrated += 1;
            } else {
                self.destroyTriplet(triplet);
            }
            result.conflicts_resolved += validation.conflictCount();
            self.conflict_count += validation.conflictCount();
            consumed += 1;
        }

        var timer = start;
        result.processing_time_ns = @intCast(@min(timer.read(), std.math.maxInt(i64)));
        result.stage = .indexing;
        try self.syncKnowledgeStore();
        return result;
    }

    fn destroyTriplet(self: *CREVPipeline, triplet: *RelationalTriplet) void {
        triplet.deinit();
        self.allocator.destroy(triplet);
    }

    pub fn extractTriplets(self: *CREVPipeline, text: []const u8) !ArrayList(*RelationalTriplet) {
        var triplets = ArrayList(*RelationalTriplet).init(self.allocator);
        errdefer {
            for (triplets.items) |t| {
                t.deinit();
                self.allocator.destroy(t);
            }
            triplets.deinit();
        }

        var sentences = ArrayList([]const u8).init(self.allocator);
        defer sentences.deinit();

        var start: usize = 0;
        var i: usize = 0;
        while (i < text.len) : (i += 1) {
            const c = text[i];
            if (c == '.' or c == '!' or c == '?' or c == '\n') {
                if (i > start and c != '?') {
                    const sentence = std.mem.trim(u8, text[start..i], " \t\r\n");
                    if (sentence.len >= self.tokenizer_config.min_entity_length) {
                        try sentences.append(sentence);
                    }
                }
                start = i + 1;
            }
        }
        if (start < text.len) {
            const sentence = std.mem.trim(u8, text[start..], " \t\r\n");
            if (sentence.len >= self.tokenizer_config.min_entity_length) {
                try sentences.append(sentence);
            }
        }

        for (sentences.items) |sentence| {
            if (startsWithQuestionWord(sentence)) continue;
            var best_match: ?struct { match_start: usize, match_end: usize, pat: RelationPattern } = null;
            for (self.relation_patterns.items) |pattern| {
                if (try matchPatternMorphemeAware(sentence, pattern.pattern, self.allocator)) |m| {
                    const match_len = m.match_end - m.match_start;
                    const best_len = if (best_match) |bm| bm.match_end - bm.match_start else @as(usize, 0);
                    if (best_match == null or match_len > best_len) {
                        best_match = .{ .match_start = m.match_start, .match_end = m.match_end, .pat = pattern };
                    }
                }
            }

            if (best_match) |m| {
                const subject = std.mem.trim(u8, sentence[0..m.match_start], " \t\r\n,;:");
                if (m.match_end < sentence.len) {
                    const object = std.mem.trim(u8, sentence[m.match_end..], " \t\r\n.,;:!?");
                    const pattern = m.pat;

                    if (subject.len >= self.tokenizer_config.min_entity_length and
                        subject.len <= self.tokenizer_config.max_entity_length and
                        object.len >= self.tokenizer_config.min_entity_length and
                        object.len <= self.tokenizer_config.max_entity_length and
                        pattern.relation_type.len > 0)
                    {
                        const confidence = clamp01(pattern.weight) * self.computeConfidence(subject, object);
                        if (confidence >= self.tokenizer_config.min_confidence_threshold) {
                            const triplet = try self.allocator.create(RelationalTriplet);
                            errdefer self.allocator.destroy(triplet);
                            triplet.* = try RelationalTriplet.init(
                                self.allocator,
                                subject,
                                pattern.relation_type,
                                object,
                                confidence,
                            );
                            errdefer triplet.deinit();
                            try triplets.append(triplet);
                        }
                    }
                }
            }
        }

        return triplets;
    }

    fn extractTripletsFromStructured(self: *CREVPipeline, data: []const u8) !ArrayList(*RelationalTriplet) {
        var triplets = ArrayList(*RelationalTriplet).init(self.allocator);
        errdefer {
            for (triplets.items) |t| {
                t.deinit();
                self.allocator.destroy(t);
            }
            triplets.deinit();
        }

        var lines = std.mem.splitSequence(u8, data, "\n");
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (trimmed.len == 0) continue;

            var parts = std.mem.splitSequence(u8, trimmed, ",");
            var fields = ArrayList([]const u8).init(self.allocator);
            defer fields.deinit();

            while (parts.next()) |part| {
                try fields.append(std.mem.trim(u8, part, " \t\""));
            }

            if (fields.items.len >= 3) {
                const conf = if (fields.items.len >= 4)
                    clamp01(std.fmt.parseFloat(f64, fields.items[3]) catch continue)
                else
                    0.8;

                const subj = fields.items[0];
                const rel = fields.items[1];
                const obj = fields.items[2];

                if (subj.len == 0 or rel.len == 0 or obj.len == 0) continue;

                const triplet = try self.allocator.create(RelationalTriplet);
                errdefer self.allocator.destroy(triplet);
                triplet.* = try RelationalTriplet.init(
                    self.allocator,
                    subj,
                    rel,
                    obj,
                    conf,
                );
                errdefer triplet.deinit();
                try triplets.append(triplet);
            }
        }

        return triplets;
    }

    fn extractTripletsFromImageMetadata(self: *CREVPipeline, metadata: []const u8) !ArrayList(*RelationalTriplet) {
        var triplets = ArrayList(*RelationalTriplet).init(self.allocator);
        errdefer {
            for (triplets.items) |t| {
                t.deinit();
                self.allocator.destroy(t);
            }
            triplets.deinit();
        }

        var lines = std.mem.splitSequence(u8, metadata, "\n");
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (trimmed.len == 0) continue;

            if (std.mem.indexOfScalar(u8, trimmed, ':')) |colon_pos| {
                const key = std.mem.trim(u8, trimmed[0..colon_pos], " \t");
                const value = std.mem.trim(u8, trimmed[colon_pos + 1 ..], " \t");
                if (key.len == 0 or value.len == 0) continue;

                const triplet = try self.allocator.create(RelationalTriplet);
                errdefer self.allocator.destroy(triplet);
                triplet.* = try RelationalTriplet.init(
                    self.allocator,
                    "image",
                    key,
                    value,
                    0.9,
                );
                errdefer triplet.deinit();
                try triplet.setMetadata("source_type", "image_metadata");
                try triplets.append(triplet);
            }
        }

        return triplets;
    }

    fn computeConfidence(self: *CREVPipeline, subject: []const u8, object: []const u8) f64 {
        _ = self;
        var confidence: f64 = 1.0;

        const subject_len = @as(f64, @floatFromInt(subject.len));
        const object_len = @as(f64, @floatFromInt(object.len));

        if (subject_len < 3.0 or object_len < 3.0) {
            confidence *= 0.7;
        }

        if (subject_len > 50.0 or object_len > 50.0) {
            confidence *= 0.85;
        }

        var subject_upper: usize = 0;
        for (subject) |c| {
            if (c >= 'A' and c <= 'Z') subject_upper += 1;
        }
        if (subject.len > 0 and subject_upper == subject.len) {
            confidence *= 0.9;
        } else if (subject.len > 0 and subject[0] >= 'A' and subject[0] <= 'Z') {
            confidence *= 1.05;
        }

        return clamp01(confidence);
    }

    pub fn validateTriplet(self: *CREVPipeline, triplet: *RelationalTriplet) !ValidationResult {
        var result = ValidationResult.init(self.allocator, triplet);
        errdefer result.deinit();

        if (triplet.subject.len < self.tokenizer_config.min_entity_length or
            triplet.object.len < self.tokenizer_config.min_entity_length or
            triplet.subject.len > self.tokenizer_config.max_entity_length or
            triplet.object.len > self.tokenizer_config.max_entity_length or
            triplet.relation.len == 0 or triplet.relation.len > KnowledgeStore.max_field_bytes)
        {
            result.is_valid = false;
            result.setValidationMethod("basic_checks");
            return result;
        }

        triplet.confidence = clamp01(triplet.confidence);

        if (triplet.confidence < self.validation_threshold) {
            result.is_valid = false;
            result.confidence_adjusted = triplet.confidence;
            result.setValidationMethod("confidence_threshold");
            return result;
        }

        var existing_triplets = try self.knowledge_index.queryMorphemeAware(triplet.subject, null, triplet.object, self.allocator);
        defer existing_triplets.deinit();

        for (existing_triplets.items) |existing| {
            if (std.ascii.eqlIgnoreCase(triplet.subject, existing.subject) and
                std.ascii.eqlIgnoreCase(triplet.object, existing.object) and
                !self.checkConsistency(triplet, existing))
            {
                try result.addConflict(existing);
            }
        }

        result.anomaly_score = self.computeAnomalyScore(triplet);

        if (result.anomaly_score > 0.85) {
            result.is_valid = false;
            result.setValidationMethod("anomaly_detection");
            return result;
        }

        result.confidence_adjusted = clamp01(triplet.confidence * (1.0 - result.anomaly_score * 0.3));

        result.setValidationMethod("full_validation");
        return result;
    }

    fn computeAnomalyScore(self: *CREVPipeline, triplet: *RelationalTriplet) f64 {
        const subject_known = self.entity_statistics.contains(triplet.subject);
        const object_known = self.entity_statistics.contains(triplet.object);
        const entity_novelty: f64 = if (!subject_known and !object_known)
            0.4
        else if (!subject_known or !object_known)
            0.2
        else
            0.0;

        const stats = self.relation_statistics.get(triplet.relation) orelse return entity_novelty + 0.15;
        if (stats.count <= 10) return entity_novelty;

        const spread = @max(stats.getStdDev(), 0.05);
        const deviation = @max(0.0, stats.avg_confidence - triplet.confidence) / spread;
        const confidence_anomaly = @min(1.0, deviation / 3.0);
        return entity_novelty + (1.0 - entity_novelty) * confidence_anomaly;
    }

    pub fn checkConsistency(self: *CREVPipeline, triplet: *RelationalTriplet, existing: *RelationalTriplet) bool {
        _ = self;

        if (std.ascii.eqlIgnoreCase(triplet.relation, existing.relation)) {
            return true;
        }

        const contradicting_pairs = [_][2][]const u8{
            .{ "is_a", "is_not" },
            .{ "has", "lacks" },
            .{ "owns", "does_not_own" },
            .{ "contains", "excludes" },
            .{ "causes", "prevents" },
        };

        for (contradicting_pairs) |pair| {
            if ((std.ascii.eqlIgnoreCase(triplet.relation, pair[0]) and std.ascii.eqlIgnoreCase(existing.relation, pair[1])) or
                (std.ascii.eqlIgnoreCase(triplet.relation, pair[1]) and std.ascii.eqlIgnoreCase(existing.relation, pair[0])))
            {
                return false;
            }
        }

        return true;
    }

    pub fn resolveConflicts(
        self: *CREVPipeline,
        triplet: *RelationalTriplet,
        conflicts: []*RelationalTriplet,
    ) !*RelationalTriplet {
        _ = self;
        var winner = triplet;
        for (conflicts) |existing| {
            if (existing.confidence >= winner.confidence) winner = existing;
        }
        return winner;
    }

    pub fn integrateTriplet(self: *CREVPipeline, triplet: *RelationalTriplet) !void {
        if (!self.is_running) return error.PipelineStopped;
        triplet.evidence_confidence = @max(triplet.evidence_confidence, triplet.confidence);
        if (!try self.commitTriplet(triplet, false)) self.destroyTriplet(triplet);
    }

    pub fn attachGraph(self: *CREVPipeline, graph: *SelfSimilarRelationalGraph) !void {
        if (self.knowledge_index.count() != 0 or self.graph != null) return error.GraphAlreadyInitialized;
        self.graph = graph;
    }

    pub fn openKnowledgeStore(self: *CREVPipeline, path: []const u8, previous: ?*const CREVPipeline) !void {
        if (self.store != null or self.knowledge_index.count() != 0) return error.KnowledgeStoreAlreadyInitialized;
        var store = try KnowledgeStore.init(self.allocator, path, if (previous) |pipeline| pipeline.store else null);
        errdefer store.deinit(self.allocator);

        if (store.directory.openFile(store.basename, .{})) |file| {
            defer file.close();
            if ((try file.stat()).kind != .file) return error.InvalidKnowledgeStore;
            const source = try file.readToEndAlloc(self.allocator, KnowledgeStore.max_snapshot_bytes);
            defer self.allocator.free(source);
            const parsed = try std.json.parseFromSlice(KnowledgeStore.Snapshot, self.allocator, source, .{});
            defer parsed.deinit();

            if (parsed.value.version != KnowledgeStore.version) return error.UnsupportedKnowledgeStoreVersion;
            if (parsed.value.triplets.len > KnowledgeStore.max_triplets) return error.KnowledgeCapacityExceeded;
            errdefer {
                while (self.knowledge_index.all_triplets.getLastOrNull()) |triplet| {
                    self.removeIntegratedTriplet(triplet, true);
                    self.integration_count -= 1;
                }
            }
            for (parsed.value.triplets) |stored| {
                const triplet = try self.allocator.create(RelationalTriplet);
                errdefer self.allocator.destroy(triplet);
                triplet.* = try RelationalTriplet.initWithHash(
                    self.allocator,
                    stored.subject,
                    stored.relation,
                    stored.object,
                    stored.confidence,
                    stored.source_hash,
                    stored.extraction_time,
                );
                errdefer triplet.deinit();
                triplet.evidence_confidence = stored.evidence_confidence orelse stored.confidence;
                if (stored.confidence <= 0 or stored.confidence > 1 or !std.math.isFinite(stored.confidence) or
                    stored.metadata.len > KnowledgeStore.max_metadata)
                    return error.InvalidKnowledgeRecord;

                for (stored.metadata) |entry| {
                    if (triplet.metadata.contains(entry.key)) return error.InvalidKnowledgeRecord;
                    try triplet.setMetadata(entry.key, entry.value);
                }
                if (!try self.commitTriplet(triplet, true)) return error.InvalidKnowledgeRecord;
            }
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        self.store = store;
    }

    pub fn syncKnowledgeStore(self: *CREVPipeline) !void {
        if (self.store) |*store| {
            if (store.needs_sync) {
                try std.posix.fsync(store.directory.fd);
                store.needs_sync = false;
            }
        }
    }

    fn conflictsWith(self: *CREVPipeline, candidate: *RelationalTriplet, existing: *RelationalTriplet) bool {
        return std.ascii.eqlIgnoreCase(candidate.subject, existing.subject) and
            std.ascii.eqlIgnoreCase(candidate.object, existing.object) and
            (std.ascii.eqlIgnoreCase(candidate.relation, existing.relation) or !self.checkConsistency(candidate, existing));
    }

    fn commitTriplet(self: *CREVPipeline, triplet: *RelationalTriplet, restoring: bool) !bool {
        try KnowledgeStore.validateRecord(triplet);
        if (self.store != null) try self.syncKnowledgeStore();

        var replaced = ArrayList(*RelationalTriplet).init(self.allocator);
        defer replaced.deinit();
        for (self.knowledge_index.all_triplets.items) |existing| {
            if (!self.conflictsWith(triplet, existing)) continue;
            if (restoring) return error.InvalidKnowledgeRecord;
            if (triplet.confidence <= existing.confidence) return false;
            if (std.ascii.eqlIgnoreCase(triplet.relation, existing.relation) and
                triplet.evidence_confidence <= existing.evidence_confidence)
                return false;
            try replaced.append(existing);
        }
        const remaining = self.knowledge_index.count() - replaced.items.len;
        if (remaining >= KnowledgeStore.max_triplets) {
            if (restoring) return error.KnowledgeCapacityExceeded;
            try replaced.append(self.knowledge_index.all_triplets.items[0]);
        }

        try self.prepareStatistic(RelationStatistics, &self.relation_statistics, triplet.relation);
        errdefer self.removeUnusedStatistic(RelationStatistics, &self.relation_statistics, triplet.relation);
        try self.prepareStatistic(EntityStatistics, &self.entity_statistics, triplet.subject);
        errdefer self.removeUnusedStatistic(EntityStatistics, &self.entity_statistics, triplet.subject);
        try self.prepareStatistic(EntityStatistics, &self.entity_statistics, triplet.object);
        errdefer self.removeUnusedStatistic(EntityStatistics, &self.entity_statistics, triplet.object);

        try self.knowledge_index.index(triplet);
        errdefer _ = self.knowledge_index.remove(triplet);

        const new_nodes = if (self.graph) |graph| try self.projectTriplet(graph, triplet) else [2]bool{ false, false };
        errdefer if (self.graph) |graph| {
            const subject = entityGraphId(triplet.subject);
            const object = entityGraphId(triplet.object);
            graph.removeEdgeSingle(&subject, &object) catch unreachable;
            if (new_nodes[1]) graph.removeNode(&object) catch unreachable;
            if (new_nodes[0]) graph.removeNode(&subject) catch unreachable;
        };

        const data = try std.json.stringifyAlloc(self.allocator, .{
            .schema = "jaide.crev.relation.v1",
            .subject = triplet.subject,
            .relation = triplet.relation,
            .object = triplet.object,
            .confidence = triplet.confidence,
        }, .{});
        defer self.allocator.free(data);
        const block = try self.kernel.allocateMemory(data, null);
        errdefer _ = self.kernel.storage.removeBlock(block);

        if (self.store) |*store| try store.save(self, triplet, replaced.items);

        triplet.memory_block = block;
        triplet.graph_nodes_added = new_nodes;
        self.updateStatistics(triplet, true);
        for (replaced.items) |old| self.removeIntegratedTriplet(old, false);
        if (self.triplet_buffer.isFull()) _ = self.triplet_buffer.pop();
        _ = self.triplet_buffer.push(triplet);
        self.integration_count += 1;
        return true;
    }

    fn removeIntegratedTriplet(self: *CREVPipeline, triplet: *RelationalTriplet, rollback: bool) void {
        if (self.graph) |graph| {
            const subject = entityGraphId(triplet.subject);
            const object = entityGraphId(triplet.object);
            graph.removeFirstEdgeWithMetadata(&subject, &object, "crev_relation", triplet.relation);
            if (rollback) {
                if (triplet.graph_nodes_added[1]) graph.removeNode(&object) catch unreachable;
                if (triplet.graph_nodes_added[0]) graph.removeNode(&subject) catch unreachable;
            } else {
                graph.removeIsolatedTypedNode(&subject, "crev_entity");
                graph.removeIsolatedTypedNode(&object, "crev_entity");
            }
        }
        if (triplet.memory_block) |block| _ = self.kernel.storage.removeBlock(block);
        _ = self.knowledge_index.remove(triplet);
        self.updateStatistics(triplet, false);
        self.triplet_buffer.remove(triplet);
        self.destroyTriplet(triplet);
    }

    fn projectTriplet(self: *CREVPipeline, graph: *SelfSimilarRelationalGraph, triplet: *RelationalTriplet) ![2]bool {
        var elements = try triplet.toGraphElements(self.allocator);
        var subject_owned = true;
        var object_owned = true;
        var edge_owned = true;
        defer if (subject_owned) elements.subject_node.deinit();
        defer if (object_owned) elements.object_node.deinit();
        defer if (edge_owned) elements.edge.deinit();

        const subject = elements.edge.source;
        const object = elements.edge.target;
        const add_subject = graph.getNodeConst(subject) == null;
        if (add_subject) {
            try elements.subject_node.setMetadata("crev_entity", "true");
            try graph.addNode(elements.subject_node);
            subject_owned = false;
        }
        const subject_id = entityGraphId(triplet.subject);
        errdefer if (add_subject) graph.removeNode(&subject_id) catch unreachable;

        const add_object = graph.getNodeConst(object) == null;
        if (add_object) {
            try elements.object_node.setMetadata("crev_entity", "true");
            try graph.addNode(elements.object_node);
            object_owned = false;
        }
        const object_id = entityGraphId(triplet.object);
        errdefer if (add_object) graph.removeNode(&object_id) catch unreachable;

        try elements.edge.setMetadata("crev_relation", triplet.relation);
        edge_owned = false;
        try graph.addEdge(subject, object, elements.edge);
        return .{ add_subject, add_object };
    }

    pub fn inferenceConfidence(self: *const CREVPipeline, triplet: *const RelationalTriplet) f64 {
        const graph = self.graph orelse return triplet.confidence;
        const subject = entityGraphId(triplet.subject);
        const object = entityGraphId(triplet.object);
        const edges = graph.getEdgesConst(&subject, &object) orelse return 0.0;
        for (edges) |edge| {
            const relation = edge.metadata.get("crev_relation") orelse continue;
            if (std.mem.eql(u8, relation, triplet.relation)) return @min(triplet.confidence, clamp01(edge.weight));
        }
        return 0.0;
    }

    fn prepareStatistic(self: *CREVPipeline, comptime T: type, map: *StringHashMap(T), name: []const u8) !void {
        if (map.contains(name)) return;
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);
        try map.putNoClobber(key, T.init());
    }

    fn removeUnusedStatistic(self: *CREVPipeline, comptime T: type, map: *StringHashMap(T), name: []const u8) void {
        if (map.get(name)) |stats| {
            if (stats.count == 0) self.allocator.free(map.fetchRemove(name).?.key);
        }
    }

    fn updateStatistics(self: *CREVPipeline, triplet: *RelationalTriplet, adding: bool) void {
        const relation = self.relation_statistics.getPtr(triplet.relation).?;
        if (adding) {
            relation.update(triplet.confidence);
            self.total_confidence_sum += triplet.confidence;
        } else {
            relation.remove(triplet.confidence);
            self.total_confidence_sum -= triplet.confidence;
            self.removeUnusedStatistic(RelationStatistics, &self.relation_statistics, triplet.relation);
        }
        for ([_][]const u8{ triplet.subject, triplet.object }, 0..) |name, index| {
            const entity = self.entity_statistics.getPtr(name).?;
            const role = if (index == 0) &entity.as_subject else &entity.as_object;
            if (adding) {
                role.* += 1;
                entity.count += 1;
                entity.total_confidence += triplet.confidence;
            } else {
                role.* -= 1;
                entity.count -= 1;
                entity.total_confidence -= triplet.confidence;
                self.removeUnusedStatistic(EntityStatistics, &self.entity_statistics, name);
            }
        }
    }

    pub fn queryKnowledgeGraph(
        self: *CREVPipeline,
        subject: ?[]const u8,
        relation: ?[]const u8,
        object: ?[]const u8,
    ) !ArrayList(*RelationalTriplet) {
        return self.knowledge_index.query(subject, relation, object, self.allocator);
    }

    pub fn getPipelineStatistics(self: *CREVPipeline) PipelineStatistics {
        const uptime_ns = @as(i64, @truncate(std.time.nanoTimestamp())) - self.start_time;
        const uptime_ms_i64: i64 = @as(i64, @intCast(@max(@as(i128, 0), @divTrunc(uptime_ns, 1_000_000))));
        const uptime_sec = @as(f64, @floatFromInt(@max(@as(i128, 1), uptime_ns))) / 1_000_000_000.0;

        return PipelineStatistics{
            .total_extractions = self.extraction_count,
            .total_validations = self.validation_count,
            .total_integrations = self.integration_count,
            .average_confidence = if (self.knowledge_index.count() > 0)
                self.total_confidence_sum / @as(f64, @floatFromInt(self.knowledge_index.count()))
            else
                0.0,
            .conflict_rate = if (self.validation_count > 0)
                @as(f64, @floatFromInt(self.conflict_count)) / @as(f64, @floatFromInt(self.validation_count))
            else
                0.0,
            .throughput = @as(f64, @floatFromInt(self.integration_count)) / uptime_sec,
            .buffer_utilization = self.triplet_buffer.getUtilization(),
            .unique_subjects = self.knowledge_index.getUniqueSubjects(),
            .unique_relations = self.knowledge_index.getUniqueRelations(),
            .unique_objects = self.knowledge_index.getUniqueObjects(),
            .uptime_ms = uptime_ms_i64,
        };
    }

    pub fn shutdown(self: *CREVPipeline) void {
        self.is_running = false;
        self.triplet_buffer.clear();
    }

    pub fn addRelationPattern(self: *CREVPipeline, pattern: []const u8, relation_type: []const u8, weight_in: f64) !void {
        const p_copy = try self.allocator.dupe(u8, pattern);
        errdefer self.allocator.free(p_copy);
        const r_copy = try self.allocator.dupe(u8, relation_type);
        errdefer self.allocator.free(r_copy);

        try self.relation_patterns.append(.{
            .pattern = p_copy,
            .relation_type = r_copy,
            .weight = clamp01(weight_in),
        });
    }

    pub fn setValidationThreshold(self: *CREVPipeline, threshold: f64) void {
        self.validation_threshold = clamp01(threshold);
    }

    pub fn getKnowledgeGraphSize(self: *CREVPipeline) usize {
        return self.knowledge_index.count();
    }

    pub fn registerInferenceHook(self: *CREVPipeline, hook: InferenceHook) !void {
        try self.inference_hooks.append(hook);
    }

    pub fn clearInferenceHooks(self: *CREVPipeline) void {
        self.inference_hooks.clearRetainingCapacity();
    }

    pub fn processInferenceText(self: *CREVPipeline, text: []const u8) !PipelineResult {
        for (self.inference_hooks.items) |hook| {
            if (hook.pre_process) |cb| {
                cb(hook.context, text);
            }
        }

        var result = try self.processTextStream(text);

        for (self.inference_hooks.items) |hook| {
            if (hook.post_process) |cb| {
                cb(hook.context, &result);
            }
        }

        return result;
    }

    pub fn queryInferenceKnowledge(self: *CREVPipeline, subject: ?[]const u8, relation: ?[]const u8, object: ?[]const u8) !ArrayList(*RelationalTriplet) {
        for (self.inference_hooks.items) |hook| {
            if (hook.pre_query) |cb| {
                cb(hook.context, subject, relation, object);
            }
        }

        const results = try self.knowledge_index.queryMorphemeAware(subject, relation, object, self.allocator);

        for (self.inference_hooks.items) |hook| {
            if (hook.post_query) |cb| {
                cb(hook.context, results.items.len);
            }
        }

        return results;
    }

    pub fn findInferenceCues(self: *CREVPipeline, prompt: []const u8, cues: []InferenceCue) ![]InferenceCue {
        if (cues.len == 0) return cues;

        var words = QueryWords{ .text = prompt };
        var term_buffer: [256][]const u8 = undefined;
        var term_count: usize = 0;
        while (term_count < term_buffer.len) : (term_count += 1) {
            term_buffer[term_count] = words.next() orelse break;
        }
        const terms = term_buffer[0..term_count];
        if (terms.len == 0) return cues[0..0];

        var relation: ?RelationPattern = null;
        for (self.relation_patterns.items) |pattern| {
            const previous_length = if (relation) |previous| previous.pattern.len else 0;
            if (pattern.pattern.len > previous_length and promptContains(terms, pattern.pattern)) {
                relation = pattern;
            }
        }

        const question = startsWithQuestionWord(prompt);
        const fact_question = std.ascii.eqlIgnoreCase(terms[0], "what") or std.ascii.eqlIgnoreCase(terms[0], "who") or
            std.ascii.eqlIgnoreCase(terms[0], "which") or std.ascii.eqlIgnoreCase(terms[0], "where") or
            std.ascii.eqlIgnoreCase(terms[0], "whom");
        var relation_name: ?[]const u8 = if (relation) |pattern| pattern.relation_type else null;
        if (question and (relation_name == null or std.mem.eql(u8, relation_name.?, "is"))) {
            if (std.ascii.eqlIgnoreCase(terms[0], "where") and (promptContains(terms, "located") or relation_name != null)) {
                relation_name = "located_in";
            } else if (promptContains(terms, "have") and (promptContains(terms, "does") or promptContains(terms, "do"))) {
                relation_name = "has";
            }
        }
        const copula = question and relation_name != null and std.mem.eql(u8, relation_name.?, "is");
        var knowledge = try self.queryInferenceKnowledge(null, if (copula) null else relation_name, null);
        defer knowledge.deinit();
        var count: usize = 0;
        for (knowledge.items) |triplet| {
            if (copula and !std.mem.eql(u8, triplet.relation, "is") and !std.mem.eql(u8, triplet.relation, "is_a")) continue;
            const subject_mentioned = promptContains(terms, triplet.subject);
            const object_mentioned = promptContains(terms, triplet.object);
            if (subject_mentioned == object_mentioned) continue;
            if (fact_question and subject_mentioned and terms.len > 1 and
                (std.ascii.eqlIgnoreCase(terms[0], "what") or std.ascii.eqlIgnoreCase(terms[0], "who"))) {
                if (relation) |matched| {
                    if (std.ascii.eqlIgnoreCase(terms[1], std.mem.trim(u8, matched.pattern, " ")) and
                        !std.mem.eql(u8, matched.relation_type, "is")) continue;
                }
            }
            const target = if (subject_mentioned) triplet.object else triplet.subject;
            const confidence = self.inferenceConfidence(triplet);
            if (confidence <= 0.0) continue;

            for (cues[0..count], 0..) |cue, index| {
                if (!std.ascii.eqlIgnoreCase(cue.text, target)) continue;
                if (cue.confidence >= confidence) break;
                std.mem.copyForwards(InferenceCue, cues[index .. count - 1], cues[index + 1 .. count]);
                count -= 1;
                insertCue(cues, &count, .{ .text = target, .confidence = confidence, .direct = fact_question and relation_name != null });
                break;
            } else insertCue(cues, &count, .{ .text = target, .confidence = confidence, .direct = fact_question and relation_name != null });
        }
        return cues[0..count];
    }

    fn insertCue(cues: []InferenceCue, count: *usize, cue: InferenceCue) void {
        var position: usize = 0;
        while (position < count.* and cues[position].confidence >= cue.confidence) : (position += 1) {}
        if (position == cues.len) return;
        const last = @min(count.*, cues.len - 1);
        std.mem.copyBackwards(InferenceCue, cues[position + 1 .. last + 1], cues[position..last]);
        cues[position] = cue;
        count.* = @min(count.* + 1, cues.len);
    }

    pub fn getInferencePipelineStatistics(self: *CREVPipeline) PipelineStatistics {
        return self.getPipelineStatistics();
    }

    pub fn isRunning(self: *const CREVPipeline) bool {
        return self.is_running;
    }
};

test "inference learns cold-start relations, resolves conflicts and restores the graph" {
    const allocator = std.testing.allocator;
    var temporary = std.testing.tmpDir(.{});
    defer temporary.cleanup();
    const directory = try temporary.dir.realpathAlloc(allocator, ".");
    defer allocator.free(directory);
    const path = try std.fs.path.join(allocator, &.{ directory, "knowledge.json" });
    defer allocator.free(path);

    {
        var kernel = ChaosCoreKernel.init(allocator);
        defer kernel.deinit();
        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();
        var pipeline = try CREVPipeline.init(allocator, &kernel);
        defer pipeline.deinit();
        try pipeline.attachGraph(&graph);
        try pipeline.openKnowledgeStore(path, null);

        const result = try pipeline.processInferenceText("Budapest is a city. Hungary contains Budapest. Water causes erosion.");
        try std.testing.expectEqual(@as(usize, 3), result.triplets_integrated);
        const duplicate = try pipeline.processInferenceText("Water causes erosion.");
        try std.testing.expectEqual(@as(usize, 0), duplicate.triplets_integrated);
        const question = try pipeline.processInferenceText("What causes erosion?\nWhat causes erosion");
        try std.testing.expectEqual(@as(usize, 0), question.triplets_extracted);

        var cues: [8]InferenceCue = undefined;
        const answers = try pipeline.findInferenceCues("What causes erosion?", &cues);
        try std.testing.expectEqual(@as(usize, 1), answers.len);
        try std.testing.expectEqualStrings("Water", answers[0].text);

        const previous = pipeline.knowledge_index.queryBySubject("Water")[0];
        const previous_block = previous.memory_block.?;
        try std.testing.expect(kernel.readMemory(previous_block) != null);
        const weaker = try pipeline.processStructuredDataStream("Water,prevents,erosion,0.55");
        try std.testing.expectEqual(@as(usize, 0), weaker.triplets_integrated);

        const stronger = try pipeline.processStructuredDataStream("Water,prevents,erosion,0.98");
        try std.testing.expectEqual(@as(usize, 1), stronger.triplets_integrated);
        try std.testing.expectEqual(@as(usize, 3), pipeline.getKnowledgeGraphSize());
        try std.testing.expect(kernel.readMemory(previous_block) == null);
        try std.testing.expectEqual(@as(usize, 1), graph.getEdgesConst(&entityGraphId("Water"), &entityGraphId("erosion")).?.len);
    }

    var kernel = ChaosCoreKernel.init(allocator);
    defer kernel.deinit();
    var graph = try SelfSimilarRelationalGraph.init(allocator);
    defer graph.deinit();
    var pipeline = try CREVPipeline.init(allocator, &kernel);
    defer pipeline.deinit();
    try pipeline.attachGraph(&graph);
    try pipeline.openKnowledgeStore(path, null);
    try std.testing.expectEqual(@as(usize, 3), pipeline.getKnowledgeGraphSize());
    const duplicate = try pipeline.processInferenceText("Budapest is a city.");
    try std.testing.expectEqual(@as(usize, 0), duplicate.triplets_integrated);

    var cues: [8]InferenceCue = undefined;
    const answers = try pipeline.findInferenceCues("What prevents erosion?", &cues);
    try std.testing.expectEqual(@as(usize, 1), answers.len);
    try std.testing.expectEqualStrings("Water", answers[0].text);
    try std.testing.expectEqual(@as(usize, 0), (try pipeline.findInferenceCues("What causes erosion?", &cues)).len);
}

test "inference ingestion and lookup invoke their hooks" {
    const allocator = std.testing.allocator;
    const Observer = struct {
        starts: usize = 0,
        integrations: usize = 0,
        queries: usize = 0,
        results: usize = 0,

        fn beforeProcess(context: *anyopaque, text: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            if (text.len != 0) self.starts += 1;
        }

        fn afterProcess(context: *anyopaque, result: *PipelineResult) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.integrations += result.triplets_integrated;
        }

        fn beforeQuery(context: *anyopaque, _: ?[]const u8, relation: ?[]const u8, _: ?[]const u8) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            if (relation) |name| {
                if (std.mem.eql(u8, name, "causes")) self.queries += 1;
            }
        }

        fn afterQuery(context: *anyopaque, count: usize) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.results += count;
        }
    };

    var kernel = ChaosCoreKernel.init(allocator);
    defer kernel.deinit();
    var pipeline = try CREVPipeline.init(allocator, &kernel);
    defer pipeline.deinit();

    var observer = Observer{};
    try pipeline.registerInferenceHook(.{
        .context = &observer,
        .pre_process = Observer.beforeProcess,
        .post_process = Observer.afterProcess,
        .pre_query = Observer.beforeQuery,
        .post_query = Observer.afterQuery,
    });

    _ = try pipeline.processInferenceText("Water causes erosion.");
    var cues: [2]InferenceCue = undefined;
    const answers = try pipeline.findInferenceCues("What causes erosion?", &cues);
    try std.testing.expectEqualStrings("Water", answers[0].text);
    try std.testing.expectEqual(@as(usize, 1), observer.starts);
    try std.testing.expectEqual(@as(usize, 1), observer.integrations);
    try std.testing.expectEqual(@as(usize, 1), observer.queries);
    try std.testing.expectEqual(@as(usize, 1), observer.results);
}

test "failed knowledge save rolls back every index and can be retried" {
    const allocator = std.testing.allocator;
    var temporary = std.testing.tmpDir(.{});
    defer temporary.cleanup();
    const directory = try temporary.dir.realpathAlloc(allocator, ".");
    defer allocator.free(directory);
    const path = try std.fs.path.join(allocator, &.{ directory, "knowledge.json" });
    defer allocator.free(path);

    var kernel = ChaosCoreKernel.init(allocator);
    defer kernel.deinit();
    var graph = try SelfSimilarRelationalGraph.init(allocator);
    defer graph.deinit();
    var pipeline = try CREVPipeline.init(allocator, &kernel);
    defer pipeline.deinit();
    try pipeline.attachGraph(&graph);
    try pipeline.openKnowledgeStore(path, null);

    try temporary.dir.makeDir("knowledge.json");
    try std.testing.expectError(error.IsDir, pipeline.processInferenceText("The Eiffel Tower is located in Paris."));
    try std.testing.expectEqual(@as(usize, 0), pipeline.getKnowledgeGraphSize());
    try std.testing.expectEqual(@as(usize, 0), pipeline.triplet_buffer.getSize());
    try std.testing.expectEqual(@as(usize, 0), pipeline.entity_statistics.count());
    try std.testing.expectEqual(@as(usize, 0), pipeline.relation_statistics.count());
    try std.testing.expectEqual(@as(usize, 0), graph.nodes.count());
    try std.testing.expectEqual(@as(usize, 0), graph.edges.count());
    try std.testing.expectEqual(@as(usize, 0), kernel.storage.storage.count());

    try temporary.dir.deleteDir("knowledge.json");
    const result = try pipeline.processInferenceText("The Eiffel Tower is located in Paris.");
    try std.testing.expectEqual(@as(usize, 1), result.triplets_integrated);
    const relations = pipeline.knowledge_index.queryBySubject("The Eiffel Tower");
    try std.testing.expectEqual(@as(usize, 1), relations.len);
    try std.testing.expectEqualStrings("located_in", relations[0].relation);
}

test "interrogative forms preserve the requested relation" {
    const allocator = std.testing.allocator;
    var kernel = ChaosCoreKernel.init(allocator);
    defer kernel.deinit();
    var pipeline = try CREVPipeline.init(allocator, &kernel);
    defer pipeline.deinit();
    const result = try pipeline.processInferenceText("Linden is a village. Linden is located in North Valley. Linden has gardens.");
    try std.testing.expectEqual(@as(usize, 3), result.triplets_integrated);
    var cues: [8]InferenceCue = undefined;
    for ([_][]const u8{ "Where is Linden located?", "What is Linden?", "What does Linden have?" }, [_][]const u8{ "North Valley", "village", "gardens" }) |question, target| {
        const answers = try pipeline.findInferenceCues(question, &cues);
        try std.testing.expectEqual(@as(usize, 1), answers.len);
        try std.testing.expectEqualStrings(target, answers[0].text);
        try std.testing.expect(answers[0].direct);
    }
    const explanation = try pipeline.findInferenceCues("Why is Linden a settlement?", &cues);
    for (explanation) |cue| try std.testing.expect(!cue.direct);
    const broad = try pipeline.findInferenceCues("Linden", &cues);
    for (broad) |cue| try std.testing.expect(!cue.direct);
}
