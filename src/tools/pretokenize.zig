const std = @import("std");
const MGT = @import("../tokenizer/mgt.zig").MGT;
const dataset = @import("../distributed/mmap_token_dataset.zig");
const text_tools = @import("dataset_text.zig");

const CliError = error{
    InvalidArguments,
    InvalidInput,
    TokenOutOfRange,
    InputTooLarge,
};

const pad_token_id = dataset.pad_token_id;
const default_progress_interval_seconds: u64 = 5;

const Options = struct {
    input_path: []const u8,
    output_path: []const u8,
    vocabulary_path: []const u8,
    max_sequence_length: usize,
    sample_count: ?usize,
    progress_interval_seconds: u64,

    fn deinit(self: Options, allocator: std.mem.Allocator) void {
        allocator.free(self.input_path);
        allocator.free(self.output_path);
        allocator.free(self.vocabulary_path);
    }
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

fn parseOptions(allocator: std.mem.Allocator) !Options {
    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();

    _ = args.next();
    const input_raw = args.next() orelse return CliError.InvalidArguments;
    const output_raw = args.next() orelse return CliError.InvalidArguments;
    const vocabulary_raw = args.next() orelse return CliError.InvalidArguments;
    const max_sequence_raw = args.next() orelse return CliError.InvalidArguments;

    if (input_raw.len == 0 or output_raw.len == 0 or vocabulary_raw.len == 0) {
        return CliError.InvalidArguments;
    }

    const max_sequence_length = std.fmt.parseInt(usize, max_sequence_raw, 10) catch return CliError.InvalidArguments;
    if (max_sequence_length == 0) return CliError.InvalidArguments;

    const sample_count = if (args.next()) |raw| blk: {
        const value = std.fmt.parseInt(usize, raw, 10) catch return CliError.InvalidArguments;
        if (value == 0) return CliError.InvalidArguments;
        break :blk @as(?usize, value);
    } else null;

    if (args.next() != null) return CliError.InvalidArguments;

    const progress_interval_seconds = blk: {
        const raw = std.process.getEnvVarOwned(allocator, "JAIDE_PRETOKENIZE_PROGRESS_SECONDS") catch |err| switch (err) {
            error.EnvironmentVariableNotFound => break :blk default_progress_interval_seconds,
            else => return err,
        };
        defer allocator.free(raw);
        break :blk std.fmt.parseInt(u64, raw, 10) catch return CliError.InvalidArguments;
    };

    const input_path = try allocator.dupe(u8, input_raw);
    errdefer allocator.free(input_path);
    const output_path = try allocator.dupe(u8, output_raw);
    errdefer allocator.free(output_path);
    const vocabulary_path = try allocator.dupe(u8, vocabulary_raw);
    errdefer allocator.free(vocabulary_path);

    return .{
        .input_path = input_path,
        .output_path = output_path,
        .vocabulary_path = vocabulary_path,
        .max_sequence_length = max_sequence_length,
        .sample_count = sample_count,
        .progress_interval_seconds = progress_interval_seconds,
    };
}

fn writeToken(writer: anytype, value: u32, vocabulary_size: u32) !void {
    if (value >= vocabulary_size) return CliError.TokenOutOfRange;
    try writer.writeInt(u32, value, .little);
}

fn datasetSize(token_count: u64) !u64 {
    const payload = std.math.mul(u64, token_count, @sizeOf(u32)) catch return CliError.InputTooLarge;
    return std.math.add(u64, dataset.header_size, payload) catch return CliError.InputTooLarge;
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer {
        const leaked = gpa.deinit();
        if (leaked == .leak) {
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

    const window_length = std.math.add(usize, options.max_sequence_length, 1) catch return CliError.InputTooLarge;
    const truncation_limit = std.math.add(usize, window_length, 1) catch return CliError.InputTooLarge;
    const window_tokens_u64 = std.math.cast(u64, window_length) orelse return CliError.InputTooLarge;
    const max_sequence_length_u64 = std.math.cast(u64, options.max_sequence_length) orelse return CliError.InputTooLarge;

    const input_file = try text_tools.openRead(options.input_path);
    defer input_file.close();
    const vocabulary_file = try text_tools.openRead(options.vocabulary_path);
    defer vocabulary_file.close();
    try text_tools.ensureDistinct(options.output_path, &.{ input_file, vocabulary_file });

    var tokenizer = try MGT.init(allocator, &.{}, &.{}, null, .english);
    defer tokenizer.deinit();
    var vocab_reader = std.io.bufferedReader(vocabulary_file.reader());
    try tokenizer.readVocab(vocab_reader.reader(), try vocabulary_file.getEndPos());

    if (tokenizer.next_token_id <= pad_token_id) return CliError.TokenOutOfRange;
    const vocabulary_size = tokenizer.next_token_id;

    const limit: ?u64 = if (options.sample_count) |count|
        std.math.cast(u64, count) orelse return CliError.InputTooLarge
    else
        null;
    const estimated_tokens = std.math.mul(u64, window_tokens_u64, limit orelse 0) catch return CliError.InputTooLarge;
    _ = try datasetSize(estimated_tokens);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const stderr = std.io.getStdErr().writer();
    if (options.sample_count) |count| {
        try stderr.print(
            "jaide-pretokenize: vocab={d} tokens, context={d}, window={d}, samples={d}, estimated_output={d} tokens\n",
            .{ vocabulary_size, options.max_sequence_length, window_length, count, estimated_tokens },
        );
    } else {
        try stderr.print(
            "jaide-pretokenize: vocab={d} tokens, context={d}, window={d}, samples=until-eof\n",
            .{ vocabulary_size, options.max_sequence_length, window_length },
        );
    }

    const input_size = try input_file.getEndPos();

    var output = try std.fs.cwd().atomicFile(options.output_path, .{});
    defer output.deinit();
    const output_file = output.file;

    var writer = output_file.writer();
    try writer.writeAll(dataset.magic);
    try writer.writeInt(u32, dataset.version, .little);
    try writer.writeInt(u32, dataset.token_type_u32, .little);
    try writer.writeInt(u64, dataset.header_size, .little);
    const count_position = try output_file.getPos();
    try writer.writeInt(u64, 0, .little);
    try writer.writeInt(u64, vocabulary_size, .little);
    try writer.writeInt(u64, max_sequence_length_u64, .little);
    try writer.writeInt(u64, 0, .little);
    try writer.writeInt(u64, 0, .little);
    if (try output_file.getPos() != dataset.header_size) return CliError.InvalidInput;

    var buffered_writer = std.io.bufferedWriter(writer);
    const buffered = buffered_writer.writer();

    var line_reader = try text_tools.LineReader.init(allocator, input_file, text_tools.default_buffer_size);
    defer line_reader.deinit();

    var record = std.ArrayList(u8).init(allocator);
    defer record.deinit();

    var tokens = std.ArrayList(u32).init(allocator);
    defer tokens.deinit();

    var samples_written: u64 = 0;
    var total_tokens: u64 = 0;
    var encoded_tokens: u64 = 0;
    var truncated_records: u64 = 0;

    var last_report_ns = std.time.nanoTimestamp();
    const started_ns = last_report_ns;
    const report_interval_ns: i128 = @as(i128, options.progress_interval_seconds) * std.time.ns_per_s;
    const progress_enabled = options.progress_interval_seconds > 0;

    while (true) {
        if (limit) |required| {
            if (samples_written == required) break;
        }

        const has_record = try text_tools.readNextRecord(&line_reader, &record);
        if (!has_record) {
            if (options.sample_count) |required| {
                try stderr.print(
                    "jaide-pretokenize: corpus exhausted after {d} records, {d} required\n",
                    .{ samples_written, required },
                );
                return CliError.InvalidInput;
            }
            break;
        }

        _ = arena.reset(.retain_capacity);
        const text = try text_tools.extractText(arena.allocator(), record.items);

        tokens.clearRetainingCapacity();
        try tokens.append(MGT.SPECIAL_TOKENS.BOS);
        try tokenizer.encodeBounded(text, truncation_limit, &tokens);
        if (tokens.items.len < window_length) try tokens.append(MGT.SPECIAL_TOKENS.EOS);
        if (std.mem.indexOfScalar(u32, tokens.items, pad_token_id) != null) return CliError.InvalidInput;

        if (tokens.items.len > window_length) {
            tokens.shrinkRetainingCapacity(window_length);
            truncated_records += 1;
        }
        const encoded_len_u64 = std.math.cast(u64, tokens.items.len) orelse return CliError.InputTooLarge;
        encoded_tokens = std.math.add(u64, encoded_tokens, encoded_len_u64) catch return CliError.InputTooLarge;

        var index: usize = 0;
        while (index < window_length) : (index += 1) {
            const token = if (index < tokens.items.len) tokens.items[index] else pad_token_id;
            try writeToken(buffered, token, vocabulary_size);
        }

        total_tokens = std.math.add(u64, total_tokens, window_tokens_u64) catch return CliError.InputTooLarge;
        samples_written = std.math.add(u64, samples_written, 1) catch return CliError.InputTooLarge;

        if (progress_enabled) {
            const now = std.time.nanoTimestamp();
            if (now - last_report_ns >= report_interval_ns) {
                const elapsed_ns = now - started_ns;
                const elapsed_seconds = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, std.time.ns_per_s);
                const sample_rate = if (elapsed_seconds > 0.0)
                    @as(f64, @floatFromInt(samples_written)) / elapsed_seconds
                else
                    0.0;
                const bytes_read = try input_file.getPos() - (line_reader.end - line_reader.start);
                try stderr.print(
                    "jaide-pretokenize: samples={d} tokens={d} encoded={d} truncated={d} read={d}/{d} bytes rate={d:.1} samples/s elapsed={d:.1}s\n",
                    .{
                        samples_written,
                        total_tokens,
                        encoded_tokens,
                        truncated_records,
                        bytes_read,
                        input_size,
                        sample_rate,
                        elapsed_seconds,
                    },
                );
                last_report_ns = now;
            }
        }
    }

    if (samples_written == 0) return CliError.InvalidInput;
    const output_size = try datasetSize(total_tokens);
    try buffered_writer.flush();
    if (try output_file.getPos() != output_size) return CliError.InvalidInput;
    try output_file.seekTo(count_position);
    var header_writer = output_file.writer();
    try header_writer.writeInt(u64, total_tokens, .little);
    try output_file.sync();
    try output.finish();

    const elapsed_ns = std.time.nanoTimestamp() - started_ns;
    const elapsed_seconds = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, std.time.ns_per_s);
    const tokens_per_second = if (elapsed_seconds > 0.0)
        @as(f64, @floatFromInt(total_tokens)) / elapsed_seconds
    else
        0.0;

    try stderr.print(
        "jaide-pretokenize: finished samples={d} tokens={d} encoded={d} truncated={d} bytes={d} rate={d:.1} tokens/s elapsed={d:.1}s\n",
        .{ samples_written, total_tokens, encoded_tokens, truncated_records, output_size, tokens_per_second, elapsed_seconds },
    );
}
