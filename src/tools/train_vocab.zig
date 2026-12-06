const std = @import("std");
const MGT = @import("../tokenizer/mgt.zig").MGT;
const text_tools = @import("dataset_text.zig");

const CliError = error{
    InvalidArguments,
    InvalidInput,
    InvalidOutput,
    VocabularyTooSmall,
    VocabularyTargetNotReached,
};

const minimum_vocabulary_size: u32 = 260;
const default_corpus_bytes: u64 = 10 * 1024 * 1024;
const default_progress_interval_seconds: u64 = 5;

const Options = struct {
    input_path: []const u8,
    output_path: []const u8,
    vocabulary_size: u32,
    corpus_bytes: u64,
    progress_interval_seconds: u64,
    root_min_frequency: u64,
    root_capacity_divisor: usize,
    root_evidence: MGT.RootEvidence,
};

const ReadStats = struct {
    input_bytes: u64 = 0,
    text_bytes: u64 = 0,
    skipped_records: u64 = 0,
};

const ArtifactSizes = struct {
    vocabulary: u64,
    anchors: ?u64,
};

fn parseDecimal(comptime T: type, raw: []const u8) !T {
    if (raw.len == 0) return CliError.InvalidArguments;
    for (raw) |byte| {
        if (byte < '0' or byte > '9') return CliError.InvalidArguments;
    }
    return std.fmt.parseInt(T, raw, 10) catch return CliError.InvalidArguments;
}

fn readNumberEnv(
    allocator: std.mem.Allocator,
    comptime name: []const u8,
    default_value: u64,
    allow_zero: bool,
) !u64 {
    const raw = std.process.getEnvVarOwned(allocator, name) catch |err| switch (err) {
        error.EnvironmentVariableNotFound => return default_value,
        else => return err,
    };
    defer allocator.free(raw);

    const value = try parseDecimal(u64, raw);
    if (!allow_zero and value == 0) return CliError.InvalidArguments;
    return value;
}

fn printUsage(writer: anytype) !void {
    try writer.print(
        \\usage: jaide-vocab-train <input.jsonl> <output.vocab> <vocabulary_size> [corpus_bytes]
        \\
        \\  input.jsonl      JSONL corpus; usable records must contain a string "text" field
        \\  output.vocab     destination vocabulary (replaced atomically)
        \\  vocabulary_size  requested number of tokens (>= {d}: four specials plus every byte)
        \\  corpus_bytes     maximum JSONL bytes to read (default {d}); incomplete records are skipped
        \\
        \\environment:
        \\  JAIDE_VOCAB_PROGRESS_SECONDS      read progress interval in seconds (default {d}, 0 disables)
        \\  JAIDE_VOCAB_MIN_ROOT_FREQUENCY    minimum corpus frequency for a root (default {d})
        \\  JAIDE_VOCAB_ROOT_BUDGET_DIVISOR   roots may take 1/N of the free vocabulary capacity (default {d})
        \\  JAIDE_VOCAB_ROOT_EVIDENCE         auto, paradigm, or frequency (default {s}); auto falls back
        \\                                    to frequency only when no stem paradigm is found
        \\
    , .{
        minimum_vocabulary_size,
        default_corpus_bytes,
        default_progress_interval_seconds,
        MGT.default_root_min_frequency,
        MGT.default_root_capacity_divisor,
        @tagName((MGT.RootMiningPolicy{}).evidence),
    });
}

fn parseOptions(allocator: std.mem.Allocator, args: []const [:0]u8) !Options {
    if (args.len != 4 and args.len != 5) return CliError.InvalidArguments;
    if (args[1].len == 0 or args[2].len == 0) return CliError.InvalidArguments;

    const output_name = std.fs.path.basename(args[2]);
    if (output_name.len == 0 or
        !std.mem.endsWith(u8, args[2], output_name) or
        std.mem.eql(u8, output_name, ".") or
        std.mem.eql(u8, output_name, ".."))
    {
        return CliError.InvalidArguments;
    }

    const vocabulary_size = try parseDecimal(u32, args[3]);
    if (vocabulary_size < minimum_vocabulary_size) return CliError.VocabularyTooSmall;

    const corpus_bytes = if (args.len == 5) try parseDecimal(u64, args[4]) else default_corpus_bytes;
    if (corpus_bytes == 0) return CliError.InvalidArguments;

    const divisor = try readNumberEnv(
        allocator,
        "JAIDE_VOCAB_ROOT_BUDGET_DIVISOR",
        @intCast(MGT.default_root_capacity_divisor),
        false,
    );

    const root_evidence = blk: {
        const raw = std.process.getEnvVarOwned(allocator, "JAIDE_VOCAB_ROOT_EVIDENCE") catch |err| switch (err) {
            error.EnvironmentVariableNotFound => break :blk (MGT.RootMiningPolicy{}).evidence,
            else => return err,
        };
        defer allocator.free(raw);
        break :blk std.meta.stringToEnum(MGT.RootEvidence, raw) orelse return CliError.InvalidArguments;
    };

    return .{
        .input_path = args[1],
        .output_path = args[2],
        .vocabulary_size = vocabulary_size,
        .corpus_bytes = corpus_bytes,
        .progress_interval_seconds = try readNumberEnv(
            allocator,
            "JAIDE_VOCAB_PROGRESS_SECONDS",
            default_progress_interval_seconds,
            true,
        ),
        .root_min_frequency = try readNumberEnv(
            allocator,
            "JAIDE_VOCAB_MIN_ROOT_FREQUENCY",
            MGT.default_root_min_frequency,
            false,
        ),
        .root_capacity_divisor = std.math.cast(usize, divisor) orelse return CliError.InvalidArguments,
        .root_evidence = root_evidence,
    };
}

fn elapsedSeconds(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / @as(f64, std.time.ns_per_s);
}

fn appendRecord(
    scratch: *std.heap.ArenaAllocator,
    strings: std.mem.Allocator,
    corpus: *std.ArrayList([]const u8),
    stats: *ReadStats,
    raw: []const u8,
) !void {
    const line = std.mem.trim(u8, raw, " \t\r\n");
    if (line.len == 0) return;

    defer _ = scratch.reset(.retain_capacity);
    const text = text_tools.extractText(scratch.allocator(), line) catch |err| switch (err) {
        text_tools.DatasetTextError.InvalidInput => {
            stats.skipped_records += 1;
            return;
        },
        else => return err,
    };

    const length = std.math.cast(u64, text.len) orelse return CliError.InvalidInput;
    const total = std.math.add(u64, stats.text_bytes, length) catch return CliError.InvalidInput;
    try corpus.append(try strings.dupe(u8, text));
    stats.text_bytes = total;
}

fn readCorpus(
    allocator: std.mem.Allocator,
    strings: std.mem.Allocator,
    corpus: *std.ArrayList([]const u8),
    options: Options,
    timer: *std.time.Timer,
    stderr: anytype,
) !ReadStats {
    const input = try text_tools.openRead(options.input_path);
    defer input.close();

    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();

    var record = std.ArrayList(u8).init(allocator);
    defer record.deinit();

    var stats: ReadStats = .{};
    var last_report_ns = timer.read();
    var buffer: [64 * 1024]u8 = undefined;

    while (stats.input_bytes < options.corpus_bytes) {
        const wanted: usize = @intCast(@min(options.corpus_bytes - stats.input_bytes, buffer.len));
        const count = try input.read(buffer[0..wanted]);
        if (count == 0) break;
        stats.input_bytes += @intCast(count);

        var remaining: []const u8 = buffer[0..count];
        while (std.mem.indexOfScalar(u8, remaining, '\n')) |end| {
            try record.appendSlice(remaining[0..end]);
            try appendRecord(&scratch, strings, corpus, &stats, record.items);
            record.clearRetainingCapacity();
            remaining = remaining[end + 1 ..];
        }
        try record.appendSlice(remaining);

        if (options.progress_interval_seconds != 0) {
            const now = timer.read();
            if ((now - last_report_ns) / std.time.ns_per_s >= options.progress_interval_seconds) {
                try stderr.print(
                    "jaide-vocab-train: read records={d} bytes={d}/{d} elapsed={d:.1}s\n",
                    .{ corpus.items.len, stats.input_bytes, options.corpus_bytes, elapsedSeconds(now) },
                );
                last_report_ns = now;
            }
        }
    }

    if (record.items.len != 0) {
        try appendRecord(&scratch, strings, corpus, &stats, record.items);
    }

    if (stats.skipped_records != 0) {
        try stderr.print(
            "jaide-vocab-train: skipped {d} invalid or incomplete JSONL records\n",
            .{stats.skipped_records},
        );
    }
    if (corpus.items.len == 0) {
        try stderr.writeAll("jaide-vocab-train: no usable records in the input slice\n");
        return CliError.InvalidInput;
    }

    return stats;
}

fn createStage(dir: std.fs.Dir, buffer: []u8) ![]const u8 {
    for (0..32) |_| {
        const name = try std.fmt.bufPrint(buffer, ".jaide-vocab-{x:0>32}.tmp", .{std.crypto.random.int(u128)});
        dir.makeDir(name) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return err,
        };
        return name;
    }
    return error.PathAlreadyExists;
}

fn syncAndMeasure(dir: std.fs.Dir, name: []const u8) !u64 {
    const file = try dir.openFile(name, .{ .mode = .read_write });
    defer file.close();
    try file.sync();
    return file.getEndPos();
}

fn backUpVocabulary(dir: std.fs.Dir, name: []const u8, backup: []const u8) !?[]const u8 {
    var link_buffer: [std.fs.max_path_bytes]u8 = undefined;
    const target: ?[]const u8 = dir.readLink(name, &link_buffer) catch |err| switch (err) {
        error.FileNotFound => return null,
        error.NotLink => null,
        else => return err,
    };

    if (target) |link_target| {
        try dir.symLink(link_target, backup, .{});
    } else {
        const stat = try dir.statFile(name);
        if (stat.kind != .file) return CliError.InvalidOutput;
        try dir.copyFile(name, dir, backup, .{});
    }
    return backup;
}

fn setAsideAnchors(dir: std.fs.Dir, name: []const u8, backup: []const u8) !?[]const u8 {
    const reservation = try dir.createFile(backup, .{ .exclusive = true });
    reservation.close();

    dir.rename(name, backup) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    return backup;
}

fn restoreOutputs(
    dir: std.fs.Dir,
    vocab_name: []const u8,
    anchors_name: []const u8,
    vocabulary_replaced: bool,
    saved_vocab: ?[]const u8,
    saved_anchors: ?[]const u8,
) !void {
    if (vocabulary_replaced) {
        if (saved_vocab) |backup| {
            try dir.rename(backup, vocab_name);
        } else {
            try dir.deleteFile(vocab_name);
        }
    }
    if (saved_anchors) |backup| {
        try dir.rename(backup, anchors_name);
    }
}

fn writeOutputs(allocator: std.mem.Allocator, output_path: []const u8, tokenizer: *MGT) !ArtifactSizes {
    var path_arena = std.heap.ArenaAllocator.init(allocator);
    defer path_arena.deinit();
    const paths = path_arena.allocator();

    const parent_path = std.fs.path.dirname(output_path) orelse ".";
    const vocab_name = std.fs.path.basename(output_path);
    const anchors_name = try std.fmt.allocPrint(paths, "{s}.anchors", .{vocab_name});
    const lock_name = try std.fmt.allocPrint(paths, ".{s}.lock", .{vocab_name});

    var dir = if (std.fs.path.isAbsolute(parent_path))
        try std.fs.openDirAbsolute(parent_path, .{})
    else
        try std.fs.cwd().openDir(parent_path, .{});
    defer dir.close();

    var stage_buffer: [64]u8 = undefined;
    const stage = try createStage(dir, &stage_buffer);
    var preserve_stage = false;
    defer {
        if (!preserve_stage) {
            dir.deleteTree(stage) catch |err| {
                std.log.warn("jaide-vocab-train: cannot remove {s} in {s}: {s}", .{
                    stage,
                    parent_path,
                    @errorName(err),
                });
            };
        }
    }

    const new_vocab = try std.fs.path.join(paths, &.{ stage, "new.vocab" });
    const new_anchors = try std.fs.path.join(paths, &.{ stage, "new.anchors" });
    const previous_vocab = try std.fs.path.join(paths, &.{ stage, "previous.vocab" });
    const previous_anchors = try std.fs.path.join(paths, &.{ stage, "previous.anchors" });

    try tokenizer.saveVocab(try std.fs.path.join(paths, &.{ parent_path, new_vocab }));
    const anchors_written = try tokenizer.writeAnchorList(try std.fs.path.join(paths, &.{ parent_path, new_anchors }));

    const sizes: ArtifactSizes = .{
        .vocabulary = try syncAndMeasure(dir, new_vocab),
        .anchors = if (anchors_written) try syncAndMeasure(dir, new_anchors) else null,
    };

    const lock = try dir.createFile(lock_name, .{ .truncate = false, .lock = .exclusive });
    defer lock.close();

    const saved_vocab = if (anchors_written) try backUpVocabulary(dir, vocab_name, previous_vocab) else null;
    const saved_anchors = try setAsideAnchors(dir, anchors_name, previous_anchors);
    var vocabulary_replaced = false;
    errdefer {
        restoreOutputs(dir, vocab_name, anchors_name, vocabulary_replaced, saved_vocab, saved_anchors) catch |err| {
            preserve_stage = true;
            std.log.err("jaide-vocab-train: rollback failed ({s}); recovery files retained in {s}{c}{s}", .{
                @errorName(err),
                parent_path,
                std.fs.path.sep,
                stage,
            });
        };
    }

    try dir.rename(new_vocab, vocab_name);
    vocabulary_replaced = true;
    if (anchors_written) {
        try dir.rename(new_anchors, anchors_name);
    }

    return sizes;
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer {
        if (gpa.deinit() == .leak) {
            std.debug.print("jaide-vocab-train: internal allocation leak detected\n", .{});
        }
    }
    const allocator = gpa.allocator();
    const stderr = std.io.getStdErr().writer();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    const options = parseOptions(allocator, args) catch |err| switch (err) {
        CliError.InvalidArguments, CliError.VocabularyTooSmall => {
            try printUsage(stderr);
            return err;
        },
        else => return err,
    };

    var strings = std.heap.ArenaAllocator.init(allocator);
    defer strings.deinit();

    var corpus = std.ArrayList([]const u8).init(allocator);
    defer corpus.deinit();

    var timer = try std.time.Timer.start();
    const stats = try readCorpus(allocator, strings.allocator(), &corpus, options, &timer, stderr);

    try stderr.print(
        "jaide-vocab-train: training bpe on records={d} bytes={d} target={d}\n",
        .{ corpus.items.len, stats.text_bytes, options.vocabulary_size },
    );

    var tokenizer = try MGT.init(allocator, &.{}, &.{}, options.vocabulary_size, .english);
    defer tokenizer.deinit();

    try tokenizer.configureRootMining(.{
        .minimum_frequency = options.root_min_frequency,
        .capacity_divisor = options.root_capacity_divisor,
        .evidence = options.root_evidence,
    });

    try stderr.print(
        "jaide-vocab-train: morphology policy evidence={s} min_root_frequency={d} root_budget=1/{d}\n",
        .{ @tagName(options.root_evidence), options.root_min_frequency, options.root_capacity_divisor },
    );

    try tokenizer.trainBPE(corpus.items, options.vocabulary_size);

    const reached = tokenizer.next_token_id;
    const root_stats = tokenizer.root_stats;
    try stderr.print(
        "jaide-vocab-train: trained vocab={d} merges={d} roots={d} anchors={d} words={d} productive_stems={d} added_roots={d}\n",
        .{
            reached,
            tokenizer.bpe_pairs.count(),
            tokenizer.rootCount(),
            tokenizer.anchorCount(),
            root_stats.words,
            root_stats.candidate_stems,
            root_stats.added_roots,
        },
    );

    if (reached != options.vocabulary_size) {
        try stderr.print(
            "jaide-vocab-train: requested vocabulary size {d}, but the trainer produced {d}; not writing outputs\n",
            .{ options.vocabulary_size, reached },
        );
        return CliError.VocabularyTargetNotReached;
    }

    if (root_stats.fell_back) {
        try stderr.writeAll(
            "jaide-vocab-train: the corpus proves no stem paradigm, so the frequency rule decided the root set; roots mined this way can be truncations\n",
        );
    }

    if (root_stats.candidate_stems == 0) {
        try stderr.print(
            "jaide-vocab-train: warning: no stem passed the {s} evidence rule in this corpus slice; the morphological layer stays inactive and out-of-vocabulary words are encoded by the byte-pair layer\n",
            .{@tagName(root_stats.evidence)},
        );
    }

    const sizes = try writeOutputs(allocator, options.output_path, &tokenizer);
    const elapsed = elapsedSeconds(timer.read());
    if (sizes.anchors) |anchor_bytes| {
        try stderr.print(
            "jaide-vocab-train: finished vocabulary={d} bytes={d} anchors={s}.anchors anchor_bytes={d} elapsed={d:.1}s\n",
            .{ reached, sizes.vocabulary, options.output_path, anchor_bytes, elapsed },
        );
    } else {
        try stderr.print(
            "jaide-vocab-train: finished vocabulary={d} bytes={d} anchors=none elapsed={d:.1}s\n",
            .{ reached, sizes.vocabulary, elapsed },
        );
    }
}
