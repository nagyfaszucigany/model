const std = @import("std");
const gpu = @import("build_options").gpu_acceleration;
const nccl = @import("nccl_bindings.zig");

fn constOpaquePtrFrom(value: anytype) !*const anyopaque {
    const T = @TypeOf(value);
    return switch (@typeInfo(T)) {
        .pointer => |ptr_info| switch (ptr_info.size) {
            .one => @ptrCast(value),
            .slice => blk: {
                if (value.len == 0) {
                    return error.EmptyBuffer;
                }
                break :blk @ptrCast(&value[0]);
            },
            .many, .c => @compileError("constOpaquePtrFrom: expected single pointer or slice, got unbounded pointer type " ++ @typeName(T)),
        },
        else => @compileError("constOpaquePtrFrom: expected pointer or slice, got " ++ @typeName(T)),
    };
}

fn opaquePtrFrom(value: anytype) !*anyopaque {
    const T = @TypeOf(value);
    return switch (@typeInfo(T)) {
        .pointer => |ptr_info| switch (ptr_info.size) {
            .one => blk: {
                if (ptr_info.is_const) {
                    @compileError("opaquePtrFrom: expected mutable pointer, got " ++ @typeName(T));
                }
                break :blk @ptrCast(value);
            },
            .slice => blk: {
                if (ptr_info.is_const) {
                    @compileError("opaquePtrFrom: expected mutable slice, got " ++ @typeName(T));
                }
                if (value.len == 0) {
                    return error.EmptyBuffer;
                }
                break :blk @ptrCast(&value[0]);
            },
            .many, .c => @compileError("opaquePtrFrom: expected single pointer or slice, got unbounded pointer type " ++ @typeName(T)),
        },
        else => @compileError("opaquePtrFrom: expected pointer or slice, got " ++ @typeName(T)),
    };
}

fn checkCuda(err: nccl.CudaError, comptime tag: []const u8, fail_error: anyerror) !void {
    if (err != .cudaSuccess) {
        const err_str = nccl.cudaGetErrorString(err);
        std.debug.print("CUDA error [{s}]: {s}\n", .{ tag, err_str });
        return fail_error;
    }
}

fn checkNccl(err: nccl.ncclResult_t, comptime tag: []const u8, fail_error: anyerror) !void {
    if (err != .ncclSuccess) {
        const err_str = nccl.ncclGetErrorString(err);
        std.debug.print("NCCL error [{s}]: {s}\n", .{ tag, err_str });
        return fail_error;
    }
}

fn logCudaFailure(err: nccl.CudaError, comptime tag: []const u8) void {
    if (err != .cudaSuccess) {
        const err_str = nccl.cudaGetErrorString(err);
        std.debug.print("CUDA cleanup error [{s}]: {s}\n", .{ tag, err_str });
    }
}

fn logNcclFailure(err: nccl.ncclResult_t, comptime tag: []const u8) void {
    if (err != .ncclSuccess) {
        const err_str = nccl.ncclGetErrorString(err);
        std.debug.print("NCCL cleanup error [{s}]: {s}\n", .{ tag, err_str });
    }
}

fn checkDriver(result: nccl.CudaDriverResult, comptime tag: []const u8) !void {
    if (result == nccl.cuda_driver_success) return;
    var description: ?[*:0]const u8 = null;
    _ = nccl.cuGetErrorString(result, &description);
    std.log.err("{s} failed ({d}): {s}", .{ tag, result, description orelse "unknown CUDA driver error" });
    return error.CudaDriverFailure;
}

fn popContext() void {
    var context: ?*nccl.CudaContext = null;
    checkDriver(nccl.cuCtxPopCurrent_v2(&context), "cuCtxPopCurrent") catch {};
}

pub const GradientReduction = struct {
    original: *anyopaque,
    original_context: *nccl.CudaContext,
    count: usize,
    staging: ?*anyopaque = null,

    pub fn deinit(self: *GradientReduction, coordinator: *GPUCoordinator) void {
        if (self.staging) |staging| coordinator.freeDeviceMemory(staging);
        self.staging = null;
    }
};

const gradient_chunk_elements = 4 * 1024 * 1024;

pub const GPUCoordinator = struct {
    world_size: usize,
    rank: usize,
    device_id: i32,
    cuda_context: ?*nccl.CudaContext,
    nccl_comm: ?*nccl.ncclComm,
    cuda_stream: ?*anyopaque,

    pub fn init(world_size: usize, rank: usize, local_rank: usize, nccl_id: nccl.ncclUniqueId) !GPUCoordinator {
        if (world_size == 0) {
            return error.InvalidWorldSize;
        }
        if (rank >= world_size) {
            return error.InvalidRank;
        }
        if (world_size > @as(usize, @intCast(std.math.maxInt(c_int)))) {
            return error.WorldSizeTooLarge;
        }
        if (rank > @as(usize, @intCast(std.math.maxInt(c_int)))) {
            return error.RankTooLarge;
        }

        if (!gpu) {
            if (world_size != 1 or local_rank != 0) return error.DistributedTrainingRequiresCUDA;
            return .{ .world_size = 1, .rank = 0, .device_id = -1, .cuda_context = null, .nccl_comm = null, .cuda_stream = null };
        }
        var device_count: c_int = 0;
        try checkCuda(nccl.cudaGetDeviceCount(&device_count), "cudaGetDeviceCount", error.CudaGetDeviceCountFailed);
        if (device_count <= 0) {
            return error.InsufficientGPUs;
        }

        const local_device_count: usize = @intCast(device_count);
        if (local_rank >= local_device_count) {
            return error.LocalRankExceedsDeviceCount;
        }
        const device_id_usize: usize = local_rank;
        if (device_id_usize > @as(usize, @intCast(std.math.maxInt(i32)))) {
            return error.DeviceIdOutOfRange;
        }
        const device_id: i32 = @intCast(device_id_usize);

        try checkCuda(nccl.cudaSetDevice(device_id), "cudaSetDevice", error.CudaSetDeviceFailed);
        var cuda_context: ?*nccl.CudaContext = null;
        try checkDriver(nccl.cuCtxGetCurrent(&cuda_context), "cuCtxGetCurrent");
        const selected_context = cuda_context orelse return error.CudaContextUnavailable;

        var cuda_stream_opt: ?*anyopaque = null;
        try checkCuda(nccl.cudaStreamCreate(&cuda_stream_opt), "cudaStreamCreate", error.CudaStreamCreateFailed);
        const cuda_stream = cuda_stream_opt orelse return error.CudaStreamCreateFailed;
        errdefer logCudaFailure(nccl.cudaStreamDestroy(cuda_stream), "cudaStreamDestroy(init rollback)");

        var nccl_comm_opt: ?*nccl.ncclComm = null;
        if (world_size > 1) {
            errdefer if (nccl_comm_opt) |comm| logNcclFailure(nccl.ncclCommAbort(comm), "ncclCommAbort(init rollback)");
            try checkNccl(
                nccl.ncclCommInitRank(&nccl_comm_opt, @intCast(world_size), nccl_id, @intCast(rank)),
                "ncclCommInitRank",
                error.NCCLCommInitFailed,
            );
            if (nccl_comm_opt == null) return error.NCCLCommInitFailed;
        }

        return GPUCoordinator{
            .world_size = world_size,
            .rank = rank,
            .device_id = device_id,
            .cuda_context = selected_context,
            .nccl_comm = nccl_comm_opt,
            .cuda_stream = cuda_stream,
        };
    }

    pub fn abort(self: *GPUCoordinator) void {
        if (!gpu) return;
        if (self.nccl_comm) |comm| {
            const context_pushed = if (self.pushContext()) |_| true else |_| false;
            defer if (context_pushed) popContext();
            self.nccl_comm = null;
            logNcclFailure(nccl.ncclCommAbort(comm), "ncclCommAbort");
        }
    }

    pub fn deinit(self: *GPUCoordinator) void {
        if (!gpu) return;
        self.pushContext() catch return;
        defer popContext();

        if (self.cuda_stream) |stream| {
            logCudaFailure(nccl.cudaStreamSynchronize(stream), "cudaStreamSynchronize(deinit)");
        }

        if (self.nccl_comm) |comm| {
            logNcclFailure(nccl.ncclCommFinalize(comm), "ncclCommFinalize");
            logNcclFailure(nccl.ncclCommDestroy(comm), "ncclCommDestroy");
            self.nccl_comm = null;
        }

        if (self.cuda_stream) |stream| {
            logCudaFailure(nccl.cudaStreamDestroy(stream), "cudaStreamDestroy");
            self.cuda_stream = null;
        }
    }

    fn pushContext(self: *GPUCoordinator) !void {
        try checkDriver(nccl.cuCtxPushCurrent_v2(self.cuda_context.?), "cuCtxPushCurrent");
    }

    fn requireComm(self: *GPUCoordinator) !*nccl.ncclComm {
        return self.nccl_comm orelse return error.CoordinatorNotInitialized;
    }

    fn requireStream(self: *GPUCoordinator) !*anyopaque {
        return self.cuda_stream orelse return error.CoordinatorNotInitialized;
    }

    pub fn allocDeviceMemory(self: *GPUCoordinator, size: usize) !*anyopaque {
        if (!gpu) return error.DistributedTrainingRequiresCUDA;
        if (size == 0) {
            return error.InvalidAllocationSize;
        }

        try self.pushContext();
        defer popContext();

        var dev_ptr: ?*anyopaque = null;
        try checkCuda(nccl.cudaMalloc(&dev_ptr, size), "cudaMalloc", error.CudaMallocFailed);
        return dev_ptr orelse return error.CudaMallocFailed;
    }

    pub fn freeDeviceMemory(self: *GPUCoordinator, ptr: ?*anyopaque) void {
        if (!gpu) return;
        const device_pointer = ptr orelse return;
        self.pushContext() catch return;
        defer popContext();
        logCudaFailure(nccl.cudaFree(device_pointer), "cudaFree");
    }

    fn doMemcpy(
        self: *GPUCoordinator,
        dst_ptr: *anyopaque,
        src_ptr: *const anyopaque,
        size: usize,
        kind: c_int,
        comptime tag: []const u8,
    ) !void {
        if (size == 0) {
            return;
        }

        _ = try self.requireStream();
        try self.pushContext();
        defer popContext();
        try checkCuda(nccl.cudaMemcpy(dst_ptr, src_ptr, size, kind), tag, error.CudaMemcpyFailed);
    }

    pub fn copyHostToDevice(self: *GPUCoordinator, dst: anytype, src: anytype, size: usize) !void {
        if (!gpu) return error.DistributedTrainingRequiresCUDA;
        if (size == 0) {
            return;
        }

        const dst_ptr = try opaquePtrFrom(dst);
        const src_ptr = try constOpaquePtrFrom(src);
        try self.doMemcpy(dst_ptr, src_ptr, size, nccl.cudaMemcpyKind.cudaMemcpyHostToDevice, "cudaMemcpyHostToDevice");
    }

    pub fn copyDeviceToHost(self: *GPUCoordinator, dst: anytype, src: anytype, size: usize) !void {
        if (!gpu) return error.DistributedTrainingRequiresCUDA;
        if (size == 0) {
            return;
        }

        const dst_ptr = try opaquePtrFrom(dst);
        const src_ptr = try constOpaquePtrFrom(src);
        try self.doMemcpy(dst_ptr, src_ptr, size, nccl.cudaMemcpyKind.cudaMemcpyDeviceToHost, "cudaMemcpyDeviceToHost");
    }

    fn doAllReduce(
        self: *GPUCoordinator,
        send_buf: *const anyopaque,
        recv_buf: *anyopaque,
        count: usize,
        dtype: nccl.ncclDataType_t,
        op: nccl.ncclRedOp_t,
        comptime tag: []const u8,
    ) !void {
        if (count == 0) {
            return;
        }
        const stream = try self.requireStream();
        try self.pushContext();
        defer popContext();
        if (self.world_size == 1) {
            if (send_buf != recv_buf) {
                const elem_bytes: usize = switch (dtype) {
                    .ncclFloat16 => 2,
                    .ncclFloat32 => 4,
                    else => 4,
                };
                try checkCuda(
                    nccl.cudaMemcpy(recv_buf, send_buf, try std.math.mul(usize, count, elem_bytes), nccl.cudaMemcpyKind.cudaMemcpyDeviceToDevice),
                    tag ++ "(single-rank-copy)",
                    error.CudaMemcpyFailed,
                );
            }
            return;
        }

        const comm = try self.requireComm();
        try checkNccl(
            nccl.ncclAllReduce(send_buf, recv_buf, count, dtype, op, comm, stream),
            tag,
            error.NCCLAllReduceFailed,
        );
    }

    pub fn prepareGradientReduction(self: *GPUCoordinator, pointer: *anyopaque, count: usize) !GradientReduction {
        if (!gpu) return error.DistributedTrainingRequiresCUDA;
        if (count == 0) return error.EmptyBuffer;
        _ = try std.math.mul(usize, count, @sizeOf(f32));
        try self.pushContext();
        defer popContext();

        var original_context: ?*nccl.CudaContext = null;
        try checkDriver(nccl.cuPointerGetAttribute(@ptrCast(&original_context), nccl.cuda_pointer_attribute_context, @intFromPtr(pointer)), "cuPointerGetAttribute(context)");
        const source = original_context orelse return error.CudaContextUnavailable;
        const staging = if (source != self.cuda_context)
            try self.allocDeviceMemory(@min(count, gradient_chunk_elements) * @sizeOf(f32))
        else
            null;
        return .{ .original = pointer, .original_context = source, .count = count, .staging = staging };
    }

    pub fn reduceGradient(self: *GPUCoordinator, gradient: *const GradientReduction) !void {
        if (!gpu) return error.DistributedTrainingRequiresCUDA;
        const stream = try self.requireStream();
        try self.pushContext();
        defer popContext();

        errdefer self.abort();

        const original_base = @intFromPtr(gradient.original);
        var offset: usize = 0;
        while (offset < gradient.count) {
            const elements = @min(gradient.count - offset, gradient_chunk_elements);
            const bytes = elements * @sizeOf(f32);
            const original_address = try std.math.add(usize, original_base, offset * @sizeOf(f32));
            const reduction_buffer = gradient.staging orelse @as(*anyopaque, @ptrFromInt(original_address));
            if (gradient.staging != null) {
                try checkDriver(nccl.cuMemcpyPeerAsync(@intFromPtr(reduction_buffer), self.cuda_context.?, original_address, gradient.original_context, bytes, stream), "cuMemcpyPeerAsync(staging)");
            }
            try self.allReduceFloat32(reduction_buffer, reduction_buffer, elements);
            if (gradient.staging != null) {
                try checkDriver(nccl.cuMemcpyPeerAsync(original_address, gradient.original_context, @intFromPtr(reduction_buffer), self.cuda_context.?, bytes, stream), "cuMemcpyPeerAsync(gradient)");
            }
            offset += elements;
        }
        try self.synchronize();
    }

    pub fn allReduceFloat32(self: *GPUCoordinator, send_buf: *const anyopaque, recv_buf: *anyopaque, count: usize) !void {
        if (!gpu) return error.DistributedTrainingRequiresCUDA;
        try self.doAllReduce(send_buf, recv_buf, count, .ncclFloat32, .ncclSum, "ncclAllReduceFloat32Sum");
    }

    pub fn allReduceFloat32Max(self: *GPUCoordinator, send_buf: *const anyopaque, recv_buf: *anyopaque, count: usize) !void {
        if (!gpu) return error.DistributedTrainingRequiresCUDA;
        try self.doAllReduce(send_buf, recv_buf, count, .ncclFloat32, .ncclMax, "ncclAllReduceFloat32Max");
    }

    pub fn synchronize(self: *GPUCoordinator) !void {
        if (!gpu) return;
        const stream = try self.requireStream();
        try self.pushContext();
        defer popContext();

        if (self.nccl_comm) |comm| {
            errdefer self.abort();
            while (true) {
                var async_error: nccl.ncclResult_t = .ncclSuccess;
                try checkNccl(nccl.ncclCommGetAsyncError(comm, &async_error), "ncclCommGetAsyncError", error.NCCLSynchronizeFailed);
                try checkNccl(async_error, "NCCL asynchronous error", error.NCCLSynchronizeFailed);
                const status = nccl.cudaStreamQuery(stream);
                if (status == .cudaSuccess) break;
                if (status != .cudaErrorNotReady) try checkCuda(status, "cudaStreamQuery", error.CudaSynchronizeFailed);
                std.Thread.sleep(std.time.ns_per_ms);
            }
        } else {
            try checkCuda(nccl.cudaStreamSynchronize(stream), "cudaStreamSynchronize", error.CudaSynchronizeFailed);
        }

        const pending_err = nccl.cudaGetLastError();
        try checkCuda(pending_err, "cudaGetLastError", error.CudaSynchronizeFailed);
    }

    pub fn isRoot(self: *const GPUCoordinator) bool {
        return self.rank == 0;
    }
};
