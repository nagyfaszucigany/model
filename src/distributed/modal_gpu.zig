const std = @import("std");
const http = std.http;
const Allocator = std.mem.Allocator;

const max_response_bytes: usize = 1024 * 1024;
const https_prefix = "https://";
const job_id_marker = "{job_id}";

pub const TrainingJobConfig = struct {
    allocator: Allocator,
    gpu_count: usize,
    gpu_preferences: [][]u8,
    image: []u8,
    batch_size: usize,
    epochs: usize,

    pub fn fromEnvironment(allocator: Allocator) !TrainingJobConfig {
        const gpu_count = try positiveEnvironmentInteger(allocator, "JAIDE_MODAL_GPU_COUNT");

        const preferences = try readGpuPreferences(allocator);
        errdefer freeGpuPreferences(allocator, preferences);

        const image = try requiredEnvironment(allocator, "JAIDE_MODAL_IMAGE");
        errdefer allocator.free(image);

        const config: TrainingJobConfig = .{
            .allocator = allocator,
            .gpu_count = gpu_count,
            .gpu_preferences = preferences,
            .image = image,
            .batch_size = try positiveEnvironmentInteger(allocator, "JAIDE_MODAL_BATCH_SIZE"),
            .epochs = try positiveEnvironmentInteger(allocator, "JAIDE_MODAL_EPOCHS"),
        };

        try config.validate();
        return config;
    }

    pub fn validate(self: *const TrainingJobConfig) !void {
        if (self.gpu_count == 0 or self.batch_size == 0 or self.epochs == 0 or
            self.gpu_preferences.len == 0)
        {
            return error.InvalidModalConfiguration;
        }

        if (!validText(self.image) or std.mem.indexOfScalar(u8, self.image, ' ') != null) {
            return error.InvalidModalConfiguration;
        }

        for (self.gpu_preferences) |preference| {
            if (!validText(preference) or trimmed(preference).len != preference.len) {
                return error.InvalidModalConfiguration;
            }
        }
    }

    pub fn deinit(self: *TrainingJobConfig) void {
        freeGpuPreferences(self.allocator, self.gpu_preferences);
        self.allocator.free(self.image);
        self.* = undefined;
    }
};

fn trimmed(value: []const u8) []const u8 {
    return std.mem.trim(u8, value, " \t\r\n");
}

fn validText(value: []const u8) bool {
    if (trimmed(value).len == 0) return false;
    for (value) |byte| {
        if (byte < 0x20 or byte == 0x7f) return false;
    }
    return std.unicode.utf8ValidateSlice(value);
}

fn requiredEnvironment(allocator: Allocator, name: []const u8) ![]u8 {
    const raw = std.process.getEnvVarOwned(allocator, name) catch |err| switch (err) {
        error.EnvironmentVariableNotFound => return error.MissingModalConfiguration,
        else => return err,
    };
    errdefer allocator.free(raw);

    const value = trimmed(raw);
    if (value.len == 0) return error.InvalidModalConfiguration;
    if (value.len == raw.len) return raw;

    const owned = try allocator.dupe(u8, value);
    allocator.free(raw);
    return owned;
}

fn positiveEnvironmentInteger(allocator: Allocator, name: []const u8) !usize {
    const text = try requiredEnvironment(allocator, name);
    defer allocator.free(text);

    for (text) |byte| {
        if (byte < '0' or byte > '9') return error.InvalidModalConfiguration;
    }

    const value = std.fmt.parseInt(usize, text, 10) catch return error.InvalidModalConfiguration;
    if (value == 0) return error.InvalidModalConfiguration;
    return value;
}

fn readGpuPreferences(allocator: Allocator) ![][]u8 {
    const text = try requiredEnvironment(allocator, "JAIDE_MODAL_GPU_PREFERENCES");
    defer allocator.free(text);

    var iter = std.mem.splitScalar(u8, text, ',');
    var count: usize = 0;
    while (iter.next()) |raw| {
        if (trimmed(raw).len != 0) count += 1;
    }
    if (count == 0) return error.InvalidModalConfiguration;

    const preferences = try allocator.alloc([]u8, count);
    var initialized: usize = 0;
    errdefer {
        for (preferences[0..initialized]) |preference| allocator.free(preference);
        allocator.free(preferences);
    }

    iter = std.mem.splitScalar(u8, text, ',');
    while (iter.next()) |raw| {
        const preference = trimmed(raw);
        if (preference.len == 0) continue;
        preferences[initialized] = try allocator.dupe(u8, preference);
        initialized += 1;
    }

    return preferences;
}

fn freeGpuPreferences(allocator: Allocator, preferences: [][]u8) void {
    for (preferences) |preference| allocator.free(preference);
    allocator.free(preferences);
}

fn isUnreserved(byte: u8) bool {
    return switch (byte) {
        'a'...'z', 'A'...'Z', '0'...'9', '-', '.', '_', '~' => true,
        else => false,
    };
}

fn validBearerToken(token: []const u8) bool {
    if (token.len == 0 or token[0] == '=') return false;

    var padding = false;
    for (token) |byte| {
        if (byte == '=') {
            padding = true;
        } else if (padding or !(isUnreserved(byte) or byte == '+' or byte == '/')) {
            return false;
        }
    }
    return true;
}

fn validJobId(job_id: []const u8) bool {
    if (job_id.len == 0 or std.mem.eql(u8, job_id, ".") or std.mem.eql(u8, job_id, "..")) {
        return false;
    }
    for (job_id) |byte| {
        if (!isUnreserved(byte)) return false;
    }
    return true;
}

fn isHexDigit(byte: u8) bool {
    return switch (byte) {
        '0'...'9', 'a'...'f', 'A'...'F' => true,
        else => false,
    };
}

fn validUrlBytes(value: []const u8) bool {
    var index: usize = 0;
    while (index < value.len) : (index += 1) {
        const byte = value[index];
        if (isUnreserved(byte)) continue;

        switch (byte) {
            ':', '/', '?', '[', ']', '@', '!', '$', '&', '\'', '(', ')', '*', '+', ',', ';', '=' => {},
            '%' => {
                if (value.len - index < 3 or
                    !isHexDigit(value[index + 1]) or
                    !isHexDigit(value[index + 2]))
                {
                    return false;
                }
                index += 2;
            },
            else => return false,
        }
    }
    return true;
}

fn validateHttpsEndpoint(url: []const u8) !void {
    if (!std.mem.startsWith(u8, url, https_prefix) or !validUrlBytes(url)) {
        return error.InvalidModalEndpoint;
    }

    const uri = std.Uri.parse(url) catch return error.InvalidModalEndpoint;
    if (uri.user != null or uri.password != null or uri.fragment != null) {
        return error.InvalidModalEndpoint;
    }
    if (uri.port) |port| {
        if (port == 0) return error.InvalidModalEndpoint;
    }

    const host = switch (uri.host orelse return error.InvalidModalEndpoint) {
        .raw, .percent_encoded => |bytes| bytes,
    };
    if (host.len == 0) return error.InvalidModalEndpoint;
    for (host) |byte| {
        if (!isUnreserved(byte) and byte != ':' and byte != '[' and byte != ']') {
            return error.InvalidModalEndpoint;
        }
    }
}

fn statusMarkerOffset(template: []const u8) !usize {
    const offset = std.mem.indexOf(u8, template, job_id_marker) orelse return error.InvalidModalEndpoint;
    const prefix = template[0..offset];
    try validateHttpsEndpoint(prefix);

    if (std.mem.indexOfAny(u8, prefix[https_prefix.len..], "/?") == null or
        !validUrlBytes(template[offset + job_id_marker.len ..]))
    {
        return error.InvalidModalEndpoint;
    }
    return offset;
}

fn jsonAlloc(allocator: Allocator, value: anytype) ![]const u8 {
    if (comptime @hasDecl(std.json, "Stringify") and @hasDecl(std.json.Stringify, "valueAlloc")) {
        return try std.json.Stringify.valueAlloc(allocator, value, .{});
    } else {
        return try std.json.stringifyAlloc(allocator, value, .{});
    }
}

fn requireSuccess(status: http.Status) !void {
    switch (@intFromEnum(status)) {
        200...299 => {},
        300...399 => return error.UnexpectedModalRedirect,
        400, 422 => return error.InvalidModalRequest,
        401 => return error.ModalUnauthorized,
        403 => return error.ModalForbidden,
        404 => return error.ModalNotFound,
        408 => return error.ModalRequestTimeout,
        409 => return error.ModalConflict,
        413 => return error.ModalPayloadTooLarge,
        429 => return error.ModalRateLimited,
        500...599 => return error.ModalServerError,
        else => return error.UnexpectedModalHttpStatus,
    }
}

pub const ModalGPUClient = struct {
    allocator: Allocator,
    http_client: http.Client,
    job_config: *const TrainingJobConfig,
    authorization_value: []u8,
    deploy_url: []const u8,
    status_url_template: []const u8,
    status_id_offset: usize,

    pub fn init(
        allocator: Allocator,
        api_token: []const u8,
        job_config: *const TrainingJobConfig,
    ) !ModalGPUClient {
        const deploy_url = try requiredEnvironment(allocator, "JAIDE_MODAL_DEPLOY_URL");
        defer allocator.free(deploy_url);

        const status_url_template = try requiredEnvironment(allocator, "JAIDE_MODAL_STATUS_URL_TEMPLATE");
        defer allocator.free(status_url_template);

        return initWithEndpoints(allocator, api_token, job_config, deploy_url, status_url_template);
    }

    pub fn initWithEndpoints(
        allocator: Allocator,
        api_token: []const u8,
        job_config: *const TrainingJobConfig,
        deploy_url: []const u8,
        status_url_template: []const u8,
    ) !ModalGPUClient {
        try job_config.validate();
        if (!validBearerToken(api_token)) return error.InvalidModalApiToken;

        try validateHttpsEndpoint(deploy_url);
        const offset = try statusMarkerOffset(status_url_template);

        const owned_deploy_url = try allocator.dupe(u8, deploy_url);
        errdefer allocator.free(owned_deploy_url);

        const owned_status_template = try allocator.dupe(u8, status_url_template);
        errdefer allocator.free(owned_status_template);

        return .{
            .allocator = allocator,
            .http_client = .{ .allocator = allocator },
            .job_config = job_config,
            .authorization_value = try std.fmt.allocPrint(allocator, "Bearer {s}", .{api_token}),
            .deploy_url = owned_deploy_url,
            .status_url_template = owned_status_template,
            .status_id_offset = offset,
        };
    }

    pub fn deinit(self: *ModalGPUClient) void {
        self.http_client.deinit();
        @memset(@as([]volatile u8, self.authorization_value), 0);
        self.allocator.free(self.authorization_value);
        self.allocator.free(self.deploy_url);
        self.allocator.free(self.status_url_template);
        self.* = undefined;
    }

    pub fn freeResponse(self: *const ModalGPUClient, response: []const u8) void {
        self.allocator.free(response);
    }

    pub fn deployTrainingJob(
        self: *ModalGPUClient,
        model_path: []const u8,
        dataset_path: []const u8,
    ) ![]const u8 {
        if (!validText(model_path)) return error.InvalidModelPath;
        if (!validText(dataset_path)) return error.InvalidDatasetPath;

        const config = self.job_config;
        try config.validate();

        const payload = try jsonAlloc(self.allocator, .{
            .gpu = config.gpu_preferences,
            .gpu_count = config.gpu_count,
            .image = config.image,
            .model_path = model_path,
            .dataset_path = dataset_path,
            .batch_size = config.batch_size,
            .epochs = config.epochs,
        });
        defer self.allocator.free(payload);

        return self.sendRequest(.POST, self.deploy_url, payload);
    }

    pub fn getJobStatus(self: *ModalGPUClient, job_id: []const u8) ![]const u8 {
        if (!validJobId(job_id)) return error.InvalidModalJobId;

        const offset = self.status_id_offset;
        const url = try std.mem.concat(self.allocator, u8, &.{
            self.status_url_template[0..offset],
            job_id,
            self.status_url_template[offset + job_id_marker.len ..],
        });
        defer self.allocator.free(url);

        return self.sendRequest(.GET, url, null);
    }

    fn sendRequest(
        self: *ModalGPUClient,
        method: http.Method,
        url: []const u8,
        body: ?[]const u8,
    ) ![]const u8 {
        var options: http.Client.FetchOptions = .{
            .method = method,
            .location = .{ .url = url },
            .redirect_behavior = .unhandled,
            .headers = .{
                .authorization = .{ .override = self.authorization_value },
            },
            .extra_headers = &.{.{ .name = "Accept", .value = "application/json" }},
            .payload = body,
        };

        if (body != null) {
            options.headers.content_type = .{ .override = "application/json" };
        }

        if (comptime @hasField(http.Client.FetchOptions, "response_writer")) {
            const storage = try self.allocator.alloc(u8, max_response_bytes);
            errdefer self.allocator.free(storage);

            var writer = std.Io.Writer.fixed(storage);
            options.response_writer = &writer;

            const result = try self.http_client.fetch(options);
            try requireSuccess(result.status);
            return try self.allocator.realloc(storage, writer.end);
        } else {
            var storage = std.ArrayList(u8).init(self.allocator);
            defer storage.deinit();

            options.response_storage = .{ .dynamic = &storage };
            options.max_append_size = max_response_bytes;

            const result = try self.http_client.fetch(options);
            try requireSuccess(result.status);
            return try storage.toOwnedSlice();
        }
    }
};
