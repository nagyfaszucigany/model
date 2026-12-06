const std = @import("std");
const builtin = @import("builtin");
const MGT = @import("../tokenizer/mgt.zig").MGT;
const dataset = @import("../distributed/mmap_token_dataset.zig");
const text_tools = @import("dataset_text.zig");

const CliError = error{
    InvalidArguments,
    InvalidInput,
    TokenOutOfRange,
    InputTooLarge,
    VocabularyTooLarge,
};

const pad_token_id: u32 = 0;
const default_progress_interval_seconds: u64 = 5;
const padding_block = [_]u32{std.mem.nativeToLittle(u32, pad_token_id)} ** 1024;
const max_dataset_tokens: u64 = (std.math.maxInt(u64) - @as(u64, dataset.header_size)) / @sizeOf(u32);

const Options = struct {
    input_path: []const u8,
    output_path: []const u8,
    vocabulary_path: []const u8,
    max_sequence_length: usize,
    sample_count: ?u64,
    progress_interval_seconds: u64,

    fn deinit(self: Options, allocator: std.mem.Allocator) void {
        allocator.free(self.vocabulary_path);
        allocator.free(self.output_path);
        allocator.free(self.input_path);
    }
};

const Counts = struct {
    samples: u64 = 0,
    tokens: u64 = 0,
    encoded: u64 = 0,
    truncated: u64 = 0,
};

fn printUsage(writer: anytype) !void {
    try writer.writeAll(
        \\usage: jaide-pretokenize <input.jsonl> <output.bin> <vocab.bin> <max_sequence_length> [sample_count]
        \\
        \\  input.jsonl          JSONL corpus; every record must carry a string "text" field
        \\  output.bin           destination token dataset (replaced atomically)
        \\  vocab.bin            vocabulary produced by jaide-vocab-train
        \\  max_sequence_length  context length; every stored window holds max_sequence_length + 1 tokens
        \\  sample_count         exact number of records to encode (default: until end of file)
        \\
        \\environment:
        \\  JAIDE_PRETOKENIZE_PROGRESS_SECONDS  progress heartbeat interval in seconds (default 5, 0 disables)
        \\
    );
}

fn takePath(allocator: std.mem.Allocator, args: anytype) ![]const u8 {
    const raw = args.next() orelse return CliError.InvalidArguments;
    if (raw.len == 0) return CliError.InvalidArguments;
    return try allocator.dupe(u8, raw);
}

fn parsePositive(comptime T: type, raw: []const u8) CliError!T {
    const value = std.fmt.parseInt(T, raw, 10) catch return CliError.InvalidArguments;
    if (value == 0) return CliError.InvalidArguments;
    return value;
}

fn getProgressInterval(allocator: std.mem.Allocator) !u64 {
    const raw = std.process.getEnvVarOwned(allocator, "JAIDE_PRETOKENIZE_PROGRESS_SECONDS") catch |err| switch (err) {
        error.EnvironmentVariableNotFound => return default_progress_interval_seconds,
        else => return err,
    };
    defer allocator.free(raw);

    return std.fmt.parseInt(u64, raw, 10) catch CliError.InvalidArguments;
}

fn parseOptions(allocator: std.mem.Allocator) !Options {
    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();

    _ = args.next();

    const input_path = try takePath(allocator, &args);
    errdefer allocator.free(input_path);
    const output_path = try takePath(allocator, &args);
    errdefer allocator.free(output_path);
    const vocabulary_path = try takePath(allocator, &args);
    errdefer allocator.free(vocabulary_path);

    const max_sequence_raw = args.next() orelse return CliError.InvalidArguments;
    const max_sequence_length = try parsePositive(usize, max_sequence_raw);
    const sample_count: ?u64 = if (args.next()) |raw| try parsePositive(u64, raw) else null;

    if (args.next() != null) return CliError.InvalidArguments;

    return .{
        .input_path = input_path,
        .output_path = output_path,
        .vocabulary_path = vocabulary_path,
        .max_sequence_length = max_sequence_length,
        .sample_count = sample_count,
        .progress_interval_seconds = try getProgressInterval(allocator),
    };
}

fn ensureOutputIsDistinct(input_file: *std.fs.File, options: Options) !void {
    var existing_file = text_tools.openRead(options.output_path) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer existing_file.close();

    if (try text_tools.sameFile(input_file, &existing_file)) return CliError.InvalidArguments;

    var vocabulary_file = try text_tools.openRead(options.vocabulary_path);
    defer vocabulary_file.close();

    if (try text_tools.sameFile(&vocabulary_file, &existing_file)) return CliError.InvalidArguments;
}

fn writeHeader(file: std.fs.File, vocabulary_size: u32, max_sequence_length: u64) !u64 {
    const writer = file.writer();
    try writer.writeAll(dataset.magic[0..]);
    try writer.writeInt(u32, dataset.version, .little);
    try writer.writeInt(u32, dataset.token_type_u32, .little);
    try writer.writeInt(u64, dataset.header_size, .little);

    const count_position = try file.getPos();
    try writer.writeInt(u64, 0, .little);
    try writer.writeInt(u64, vocabulary_size, .little);
    try writer.writeInt(u64, max_sequence_length, .little);
    try writer.writeInt(u64, 0, .little);
    try writer.writeInt(u64, 0, .little);

    if ((try file.getPos()) != dataset.header_size) return CliError.InvalidInput;
    return count_position;
}

fn writeWindow(writer: anytype, tokens: []const u32, window_length: usize, vocabulary_size: u32) !void {
    std.debug.assert(tokens.len <= window_length);

    for (tokens) |token| {
        if (token >= vocabulary_size) return CliError.TokenOutOfRange;
    }

    if (builtin.cpu.arch.endian() == .little) {
        try writer.writeAll(std.mem.sliceAsBytes(tokens));
    } else {
        for (tokens) |token| {
            try writer.writeInt(u32, token, .little);
        }
    }

    var remaining = window_length - tokens.len;
    while (remaining != 0) {
        const count = @min(remaining, padding_block.len);
        try writer.writeAll(std.mem.sliceAsBytes(padding_block[0..count]));
        remaining -= count;
    }
}

fn elapsedSeconds(nanoseconds: u64) f64 {
    return @as(f64, @floatFromInt(nanoseconds)) / @as(f64, std.time.ns_per_s);
}

fn ratePerSecond(count: u64, seconds: f64) f64 {
    return if (seconds > 0.0) @as(f64, @floatFromInt(count)) / seconds else 0.0;
}

fn printProgress(writer: anytype, counts: Counts, elapsed_ns: u64, input_file: std.fs.File, input_size: ?u64) !void {
    const seconds = elapsedSeconds(elapsed_ns);
    try writer.print(
        "jaide-pretokenize: samples={d} tokens={d} encoded={d} truncated={d}",
        .{ counts.samples, counts.tokens, counts.encoded, counts.truncated },
    );

    if (input_size) |size| {
        const position: ?u64 = input_file.getPos() catch null;
        if (position) |bytes_read| {
            try writer.print(" read={d}/{d} bytes", .{ bytes_read, size });
        }
    }

    try writer.print(
        " rate={d:.1} samples/s elapsed={d:.1}s\n",
        .{ ratePerSecond(counts.samples, seconds), seconds },
    );
}

fn run(allocator: std.mem.Allocator, options: Options) !void {
    const window_length = std.math.add(usize, options.max_sequence_length, 1) catch return CliError.InputTooLarge;
    const encode_limit = std.math.add(usize, window_length, 1) catch return CliError.InputTooLarge;
    const window_tokens = std.math.cast(u64, window_length) orelse return CliError.InputTooLarge;
    const max_samples = max_dataset_tokens / window_tokens;

    if ((options.sample_count orelse 1) > max_samples) return CliError.InputTooLarge;

    var input_file = try text_tools.openRead(options.input_path);
    defer input_file.close();

    try ensureOutputIsDistinct(&input_file, options);

    var tokenizer = try MGT.init(allocator, &.{}, &.{}, null, .english);
    defer tokenizer.deinit();
    try tokenizer.loadVocab(options.vocabulary_path);

    const vocabulary_size = std.math.cast(u32, tokenizer.next_token_id) orelse return CliError.VocabularyTooLarge;
    if (vocabulary_size <= pad_token_id) return CliError.TokenOutOfRange;

    const stderr = std.io.getStdErr().writer();
    if (options.sample_count) |count| {
        try stderr.print(
            "jaide-pretokenize: vocab={d} tokens, context={d}, window={d}, samples={d}, estimated_output={d} tokens\n",
            .{ vocabulary_size, options.max_sequence_length, window_length, count, count * window_tokens },
        );
    } else {
        try stderr.print(
            "jaide-pretokenize: vocab={d} tokens, context={d}, window={d}, samples=until-eof\n",
            .{ vocabulary_size, options.max_sequence_length, window_length },
        );
    }

    var output = try std.fs.cwd().atomicFile(options.output_path, .{});
    defer output.deinit();

    const count_position = try writeHeader(output.file, vocabulary_size, window_tokens - 1);
    const file_writer = output.file.writer();
    var buffered_writer = std.io.bufferedWriter(file_writer);
    const payload_writer = buffered_writer.writer();

    var line_reader = try text_tools.LineReader.init(allocator, input_file, text_tools.default_buffer_size);
    defer line_reader.deinit();

    var record = std.ArrayList(u8).init(allocator);
    defer record.deinit();

    var tokens = std.ArrayList(u32).init(allocator);
    defer tokens.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const report_interval_ns: u128 = @as(u128, options.progress_interval_seconds) * std.time.ns_per_s;
    const input_size: ?u64 = if (report_interval_ns != 0) input_file.getEndPos() catch null else null;
    var timer = try std.time.Timer.start();
    var last_report_ns: u64 = 0;
    var counts = Counts{};

    while (true) {
        if (options.sample_count) |limit| {
            if (counts.samples == limit) break;
        }

        const has_record = try text_tools.readNextRecord(&line_reader, &record);
        if (!has_record) {
            if (options.sample_count) |required| {
                try stderr.print(
                    "jaide-pretokenize: corpus exhausted after {d} records, {d} required\n",
                    .{ counts.samples, required },
                );
                return CliError.InvalidInput;
            }
            break;
        }

        if (counts.samples >= max_samples) return CliError.InputTooLarge;

        _ = arena.reset(.retain_capacity);
        const text = try text_tools.extractText(arena.allocator(), record.items);

        tokens.clearRetainingCapacity();
        _ = try tokenizer.encodeBounded(text, encode_limit, &tokens);

        const kept = @min(tokens.items.len, window_length);
        try writeWindow(payload_writer, tokens.items[0..kept], window_length, vocabulary_size);

        counts.samples += 1;
        counts.tokens += window_tokens;
        counts.encoded += @as(u64, @intCast(kept));
        if (tokens.items.len > window_length) counts.truncated += 1;

        if (report_interval_ns != 0) {
            const now_ns = timer.read();
            if (@as(u128, now_ns - last_report_ns) >= report_interval_ns) {
                try printProgress(stderr, counts, now_ns, input_file, input_size);
                last_report_ns = now_ns;
            }
        }
    }

    if (counts.samples == 0) {
        try stderr.writeAll("jaide-pretokenize: corpus contains no records\n");
        return CliError.InvalidInput;
    }

    const output_size = @as(u64, dataset.header_size) + counts.tokens * @sizeOf(u32);
    try buffered_writer.flush();
    if ((try output.file.getPos()) != output_size) return CliError.InvalidInput;

    try output.file.seekTo(count_position);
    try file_writer.writeInt(u64, counts.tokens, .little);
    try output.file.sync();
    try output.finish();

    const seconds = elapsedSeconds(timer.read());
    try stderr.print(
        "jaide-pretokenize: finished samples={d} tokens={d} encoded={d} truncated={d} bytes={d} rate={d:.1} tokens/s elapsed={d:.1}s\n",
        .{ counts.samples, counts.tokens, counts.encoded, counts.truncated, output_size, ratePerSecond(counts.tokens, seconds), seconds },
    );
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer {
        if (gpa.deinit() == .leak) {
            std.debug.print("jaide-pretokenize: internal allocation leak detected\n", .{});
        }
    }
    const allocator = gpa.allocator();

    const options = parseOptions(allocator) catch |err| switch (err) {
        CliError.InvalidArguments => {
            try printUsage(std.io.getStdErr().writer());
            return CliError.InvalidArguments;
        },
        else => return err,
    };
    defer options.deinit(allocator);

    try run(allocator, options);
}
