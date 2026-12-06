const std = @import("std");
const nccl = @import("nccl_bindings.zig");

const log = std.log.scoped(.gpu_coordinator);
const MemcpyKind = @typeInfo(@TypeOf(nccl.cudaMemcpy)).@"fn".params[3].type.?;

const Runtime = struct {
    extern fn cudaMemcpyAsync(
        dst: *anyopaque,
        src: *const anyopaque,
        size: usize,
        kind: MemcpyKind,
        stream: *anyopaque,
    ) nccl.CudaError;

    extern fn cudaStreamQuery(stream: *anyopaque) nccl.CudaError;

    extern fn ncclCommGetAsyncError(
        comm: *nccl.ncclComm,
        result: *nccl.ncclResult_t,
    ) nccl.ncclResult_t;

    extern fn ncclCommAbort(comm: *nccl.ncclComm) nccl.ncclResult_t;
};

const memcpyAsync = if (@hasDecl(nccl, "cudaMemcpyAsync")) nccl.cudaMemcpyAsync else Runtime.cudaMemcpyAsync;
const queryStream = if (@hasDecl(nccl, "cudaStreamQuery")) nccl.cudaStreamQuery else Runtime.cudaStreamQuery;
const getCommAsyncError = if (@hasDecl(nccl, "ncclCommGetAsyncError")) nccl.ncclCommGetAsyncError else Runtime.ncclCommGetAsyncError;
const abortComm = if (@hasDecl(nccl, "ncclCommAbort")) nccl.ncclCommAbort else Runtime.ncclCommAbort;

fn errorText(text: anytype) []const u8 {
    const info = @typeInfo(@TypeOf(text));
    if (info == .pointer and info.pointer.size == .slice) return text;

    const terminated: ?[*:0]const u8 = @ptrCast(text);
    return std.mem.span(terminated orelse return "unknown error");
}

fn cudaOk(result: nccl.CudaError, comptime tag: []const u8) bool {
    if (result == .cudaSuccess) return true;
    log.err("CUDA error [{s}]: {s}", .{ tag, errorText(nccl.cudaGetErrorString(result)) });
    return false;
}

fn ncclOk(result: nccl.ncclResult_t, comptime tag: []const u8) bool {
    if (result == .ncclSuccess) return true;
    log.err("NCCL error [{s}]: {s}", .{ tag, errorText(nccl.ncclGetErrorString(result)) });
    return false;
}

fn completeNccl(
    result: nccl.ncclResult_t,
    comm: ?*nccl.ncclComm,
    comptime tag: []const u8,
) bool {
    if (@hasField(nccl.ncclResult_t, "ncclInProgress")) {
        if (result == .ncclInProgress) {
            const handle = comm orelse return ncclOk(result, tag);
            var state = result;
            while (state == .ncclInProgress) {
                if (!ncclOk(getCommAsyncError(handle, &state), "ncclCommGetAsyncError")) return false;
                if (state == .ncclInProgress) std.Thread.yield() catch {};
            }
            return ncclOk(state, tag);
        }
    }
    return ncclOk(result, tag);
}

fn checkCommState(comm: *nccl.ncclComm) !void {
    var state: nccl.ncclResult_t = .ncclSuccess;
    if (!ncclOk(getCommAsyncError(comm, &state), "ncclCommGetAsyncError")) {
        return error.NCCLAsyncError;
    }
    if (!completeNccl(state, comm, "communicator state")) return error.NCCLAsyncError;
}

fn bufferPtr(comptime P: type, value: anytype, size: usize) !P {
    const T = @TypeOf(value);
    const info = switch (@typeInfo(T)) {
        .pointer => |p| p,
        else => @compileError("expected a single pointer or slice, got " ++ @typeName(T)),
    };

    if (info.is_const and !@typeInfo(P).pointer.is_const) {
        @compileError("expected a mutable destination, got " ++ @typeName(T));
    }
    if (@typeInfo(info.child) == .@"fn") {
        @compileError("expected a data buffer, got " ++ @typeName(T));
    }

    const ptr = switch (info.size) {
        .one => blk: {
            if (@typeInfo(info.child) != .@"opaque") {
                if (size > @sizeOf(info.child)) return error.BufferTooSmall;
            }
            break :blk value;
        },
        .slice => blk: {
            if (value.len == 0) return error.EmptyBuffer;
            const capacity = try std.math.mul(usize, value.len, @sizeOf(info.child));
            if (size > capacity) return error.BufferTooSmall;
            break :blk value.ptr;
        },
        .many, .c => @compileError("expected a single pointer or slice, got " ++ @typeName(T)),
    };

    if (info.is_allowzero and @intFromPtr(ptr) == 0) return error.NullBuffer;
    return @as(P, @ptrCast(ptr));
}

pub const GPUCoordinator = struct {
    world_size: usize,
    rank: usize,
    device_id: i32,
    nccl_comm: ?*nccl.ncclComm,
    cuda_stream: ?*anyopaque,

    pub fn init(
        world_size: usize,
        rank: usize,
        local_rank: usize,
        nccl_id: nccl.ncclUniqueId,
    ) !GPUCoordinator {
        if (world_size == 0) return error.InvalidWorldSize;
        if (rank >= world_size) return error.InvalidRank;

        const nranks = std.math.cast(c_int, world_size) orelse return error.WorldSizeTooLarge;
        const comm_rank: c_int = @intCast(rank);

        var device_count: c_int = 0;
        if (!cudaOk(nccl.cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) {
            return error.CudaGetDeviceCountFailed;
        }
        if (device_count <= 0) return error.InsufficientGPUs;
        if (local_rank >= @as(usize, @intCast(device_count))) {
            return error.LocalRankExceedsDeviceCount;
        }

        const device_id = std.math.cast(i32, local_rank) orelse return error.DeviceIdOutOfRange;
        if (!cudaOk(nccl.cudaSetDevice(device_id), "cudaSetDevice")) {
            return error.CudaSetDeviceFailed;
        }

        var stream_out: ?*anyopaque = null;
        if (!cudaOk(nccl.cudaStreamCreate(@ptrCast(&stream_out)), "cudaStreamCreate")) {
            return error.CudaStreamCreateFailed;
        }
        const stream = stream_out orelse return error.CudaStreamCreateFailed;
        errdefer {
            _ = cudaOk(nccl.cudaStreamDestroy(stream), "cudaStreamDestroy(init rollback)");
        }

        var comm: ?*nccl.ncclComm = null;
        errdefer {
            if (comm) |handle| {
                _ = ncclOk(abortComm(handle), "ncclCommAbort(init rollback)");
            }
        }

        if (world_size > 1) {
            const result = nccl.ncclCommInitRank(@ptrCast(&comm), nranks, nccl_id, comm_rank);
            if (!completeNccl(result, comm, "ncclCommInitRank") or comm == null) {
                return error.NCCLCommInitFailed;
            }
        }

        return .{
            .world_size = world_size,
            .rank = rank,
            .device_id = device_id,
            .nccl_comm = comm,
            .cuda_stream = stream,
        };
    }

    fn setDevice(self: *const GPUCoordinator) !void {
        if (!cudaOk(nccl.cudaSetDevice(self.device_id), "cudaSetDevice")) {
            return error.CudaSetDeviceFailed;
        }
    }

    fn activeStream(self: *const GPUCoordinator) !*anyopaque {
        const stream = self.cuda_stream orelse return error.CoordinatorNotInitialized;
        try self.setDevice();
        return stream;
    }

    fn abortCommunicator(self: *GPUCoordinator, comptime tag: []const u8) void {
        const comm = self.nccl_comm orelse return;
        self.nccl_comm = null;
        _ = ncclOk(abortComm(comm), tag);
    }

    fn waitForStream(self: *GPUCoordinator, stream: *anyopaque, comptime tag: []const u8) !void {
        errdefer self.abortCommunicator("ncclCommAbort(stream failure)");

        if (self.nccl_comm) |comm| {
            if (@hasField(nccl.CudaError, "cudaErrorNotReady")) {
                while (true) {
                    const result = queryStream(stream);
                    if (result != .cudaErrorNotReady) {
                        if (!cudaOk(result, tag)) return error.CudaSynchronizeFailed;
                        break;
                    }
                    try checkCommState(comm);
                    std.Thread.yield() catch {};
                }
            } else {
                try checkCommState(comm);
                if (!cudaOk(nccl.cudaStreamSynchronize(stream), tag)) {
                    return error.CudaSynchronizeFailed;
                }
            }
            try checkCommState(comm);
        } else {
            if (!cudaOk(nccl.cudaStreamSynchronize(stream), tag)) {
                return error.CudaSynchronizeFailed;
            }
        }
    }

    pub fn deinit(self: *GPUCoordinator) void {
        if (self.cuda_stream == null and self.nccl_comm == null) return;
        self.setDevice() catch return;

        if (self.cuda_stream) |stream| {
            self.waitForStream(stream, "stream synchronization(deinit)") catch {};
        }

        if (self.nccl_comm) |comm| {
            if (completeNccl(nccl.ncclCommFinalize(comm), comm, "ncclCommFinalize")) {
                self.nccl_comm = null;
                _ = ncclOk(nccl.ncclCommDestroy(comm), "ncclCommDestroy");
            } else {
                self.abortCommunicator("ncclCommAbort(finalize failure)");
            }
        }

        if (self.cuda_stream) |stream| {
            self.cuda_stream = null;
            _ = cudaOk(nccl.cudaStreamDestroy(stream), "cudaStreamDestroy");
        }
    }

    pub fn allocDeviceMemory(self: *GPUCoordinator, size: usize) !*anyopaque {
        if (size == 0) return error.InvalidAllocationSize;
        _ = try self.activeStream();

        var ptr: ?*anyopaque = null;
        if (!cudaOk(nccl.cudaMalloc(@ptrCast(&ptr), size), "cudaMalloc")) {
            return error.CudaMallocFailed;
        }
        return ptr orelse return error.CudaMallocFailed;
    }

    pub fn freeDeviceMemory(self: *GPUCoordinator, ptr: ?*anyopaque) void {
        const allocation = ptr orelse return;
        self.setDevice() catch return;
        _ = cudaOk(nccl.cudaFree(allocation), "cudaFree");
    }

    fn copyHostBuffer(
        self: *GPUCoordinator,
        dst: anytype,
        src: anytype,
        size: usize,
        comptime kind: MemcpyKind,
        comptime tag: []const u8,
    ) !void {
        if (size == 0) return;

        const dst_ptr = try bufferPtr(*anyopaque, dst, size);
        const src_ptr = try bufferPtr(*const anyopaque, src, size);
        const stream = try self.activeStream();

        if (!cudaOk(memcpyAsync(dst_ptr, src_ptr, size, kind, stream), tag)) {
            return error.CudaMemcpyFailed;
        }
        try self.waitForStream(stream, tag ++ "(synchronize)");
    }

    pub fn copyHostToDevice(self: *GPUCoordinator, dst: anytype, src: anytype, size: usize) !void {
        return self.copyHostBuffer(
            dst,
            src,
            size,
            nccl.cudaMemcpyKind.cudaMemcpyHostToDevice,
            "cudaMemcpyHostToDevice",
        );
    }

    pub fn copyDeviceToHost(self: *GPUCoordinator, dst: anytype, src: anytype, size: usize) !void {
        return self.copyHostBuffer(
            dst,
            src,
            size,
            nccl.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            "cudaMemcpyDeviceToHost",
        );
    }

    fn doAllReduce(
        self: *GPUCoordinator,
        comptime Element: type,
        send_buf: *const anyopaque,
        recv_buf: *anyopaque,
        count: usize,
        op: nccl.ncclRedOp_t,
        comptime tag: []const u8,
    ) !void {
        if (count == 0) return;

        const dtype: nccl.ncclDataType_t = switch (Element) {
            f16 => .ncclFloat16,
            f32 => .ncclFloat32,
            else => @compileError("unsupported all-reduce element type: " ++ @typeName(Element)),
        };
        const size = try std.math.mul(usize, count, @sizeOf(Element));
        const send_addr = @intFromPtr(send_buf);
        const recv_addr = @intFromPtr(recv_buf);

        if (send_addr != recv_addr) {
            const distance = if (send_addr < recv_addr) recv_addr - send_addr else send_addr - recv_addr;
            if (distance < size) return error.OverlappingBuffers;
        }

        const stream = try self.activeStream();
        if (self.world_size == 1) {
            if (send_addr != recv_addr) {
                const result = memcpyAsync(
                    recv_buf,
                    send_buf,
                    size,
                    nccl.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                    stream,
                );
                if (!cudaOk(result, tag ++ "(single-rank copy)")) return error.CudaMemcpyFailed;
            }
            return;
        }

        const comm = self.nccl_comm orelse return error.CoordinatorNotInitialized;
        const result = nccl.ncclAllReduce(send_buf, recv_buf, count, dtype, op, comm, stream);
        if (!completeNccl(result, comm, tag)) {
            self.abortCommunicator("ncclCommAbort(all-reduce failure)");
            return error.NCCLAllReduceFailed;
        }
    }

    pub fn allReduceFloat32(
        self: *GPUCoordinator,
        send_buf: *const anyopaque,
        recv_buf: *anyopaque,
        count: usize,
    ) !void {
        return self.doAllReduce(f32, send_buf, recv_buf, count, .ncclSum, "ncclAllReduceFloat32Sum");
    }

    pub fn allReduceFloat32Max(
        self: *GPUCoordinator,
        send_buf: *const anyopaque,
        recv_buf: *anyopaque,
        count: usize,
    ) !void {
        return self.doAllReduce(f32, send_buf, recv_buf, count, .ncclMax, "ncclAllReduceFloat32Max");
    }

    pub fn synchronize(self: *GPUCoordinator) !void {
        const stream = try self.activeStream();
        try self.waitForStream(stream, "stream synchronization");
    }

    pub fn isRoot(self: *const GPUCoordinator) bool {
        return self.rank == 0;
    }
};
