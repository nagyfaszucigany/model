pub const c = @cImport({
    @cInclude("cuda_runtime_api.h");
    @cInclude("nccl.h");
});

pub const ncclResult_t = enum(c.ncclResult_t) {
    ncclSuccess = c.ncclSuccess,
    ncclUnhandledCudaError = c.ncclUnhandledCudaError,
    ncclSystemError = c.ncclSystemError,
    ncclInternalError = c.ncclInternalError,
    ncclInvalidArgument = c.ncclInvalidArgument,
    ncclInvalidUsage = c.ncclInvalidUsage,
    ncclRemoteError = c.ncclRemoteError,
    ncclInProgress = c.ncclInProgress,
    ncclNumResults = c.ncclNumResults,
    _,
};

pub const ncclDataType_t = if (@hasDecl(c, "ncclFloat8e4m3") and @hasDecl(c, "ncclFloat8e5m2"))
    enum(c.ncclDataType_t) {
        ncclInt8 = c.ncclInt8,
        ncclUint8 = c.ncclUint8,
        ncclInt32 = c.ncclInt32,
        ncclUint32 = c.ncclUint32,
        ncclInt64 = c.ncclInt64,
        ncclUint64 = c.ncclUint64,
        ncclFloat16 = c.ncclFloat16,
        ncclFloat32 = c.ncclFloat32,
        ncclFloat64 = c.ncclFloat64,
        ncclBfloat16 = c.ncclBfloat16,
        ncclFloat8e4m3 = c.ncclFloat8e4m3,
        ncclFloat8e5m2 = c.ncclFloat8e5m2,
        ncclNumTypes = c.ncclNumTypes,
        _,
    }
else
    enum(c.ncclDataType_t) {
        ncclInt8 = c.ncclInt8,
        ncclUint8 = c.ncclUint8,
        ncclInt32 = c.ncclInt32,
        ncclUint32 = c.ncclUint32,
        ncclInt64 = c.ncclInt64,
        ncclUint64 = c.ncclUint64,
        ncclFloat16 = c.ncclFloat16,
        ncclFloat32 = c.ncclFloat32,
        ncclFloat64 = c.ncclFloat64,
        ncclBfloat16 = c.ncclBfloat16,
        ncclNumTypes = c.ncclNumTypes,
        _,
    };

pub const ncclChar: ncclDataType_t = @enumFromInt(c.ncclChar);
pub const ncclInt: ncclDataType_t = @enumFromInt(c.ncclInt);
pub const ncclHalf: ncclDataType_t = @enumFromInt(c.ncclHalf);
pub const ncclFloat: ncclDataType_t = @enumFromInt(c.ncclFloat);
pub const ncclDouble: ncclDataType_t = @enumFromInt(c.ncclDouble);

pub const ncclRedOp_t = enum(c.ncclRedOp_t) {
    ncclSum = c.ncclSum,
    ncclProd = c.ncclProd,
    ncclMax = c.ncclMax,
    ncclMin = c.ncclMin,
    ncclAvg = c.ncclAvg,
    ncclNumOps = c.ncclNumOps,
    ncclMaxRedOp = c.ncclMaxRedOp,
    _,
};

pub const ncclComm = c.struct_ncclComm;
pub const ncclComm_t = c.ncclComm_t;
pub const ncclUniqueId = c.ncclUniqueId;
pub const NCCL_UNIQUE_ID_BYTES: usize = c.NCCL_UNIQUE_ID_BYTES;
pub const cudaStream_t = c.cudaStream_t;

pub const CudaError = enum(c.cudaError_t) {
    cudaSuccess = c.cudaSuccess,
    cudaErrorInvalidValue = c.cudaErrorInvalidValue,
    cudaErrorMemoryAllocation = c.cudaErrorMemoryAllocation,
    _,
};

pub const cudaError_t = CudaError;

pub const cudaMemcpyKind = enum(c.enum_cudaMemcpyKind) {
    cudaMemcpyHostToHost = c.cudaMemcpyHostToHost,
    cudaMemcpyHostToDevice = c.cudaMemcpyHostToDevice,
    cudaMemcpyDeviceToHost = c.cudaMemcpyDeviceToHost,
    cudaMemcpyDeviceToDevice = c.cudaMemcpyDeviceToDevice,
    cudaMemcpyDefault = c.cudaMemcpyDefault,
    _,
};

pub fn ncclGetUniqueId(unique_id: *ncclUniqueId) ncclResult_t {
    return @enumFromInt(c.ncclGetUniqueId(unique_id));
}

pub fn ncclCommInitRank(
    comm: *ncclComm_t,
    nranks: c_int,
    comm_id: ncclUniqueId,
    rank: c_int,
) ncclResult_t {
    return @enumFromInt(c.ncclCommInitRank(comm, nranks, comm_id, rank));
}

pub fn ncclCommDestroy(comm: ncclComm_t) ncclResult_t {
    return @enumFromInt(c.ncclCommDestroy(comm));
}

pub fn ncclCommFinalize(comm: ncclComm_t) ncclResult_t {
    return @enumFromInt(c.ncclCommFinalize(comm));
}

pub fn ncclAllReduce(
    sendbuff: ?*const anyopaque,
    recvbuff: ?*anyopaque,
    count: usize,
    datatype: ncclDataType_t,
    op: ncclRedOp_t,
    comm: ncclComm_t,
    stream: cudaStream_t,
) ncclResult_t {
    return @enumFromInt(c.ncclAllReduce(
        sendbuff,
        recvbuff,
        count,
        @intFromEnum(datatype),
        @intFromEnum(op),
        comm,
        stream,
    ));
}

pub fn ncclGetErrorString(result: ncclResult_t) [*:0]const u8 {
    return @ptrCast(c.ncclGetErrorString(@intFromEnum(result)));
}

pub fn cudaGetDeviceCount(count: *c_int) CudaError {
    return @enumFromInt(c.cudaGetDeviceCount(count));
}

pub fn cudaSetDevice(device: c_int) CudaError {
    return @enumFromInt(c.cudaSetDevice(device));
}

pub fn cudaMalloc(dev_ptr: *?*anyopaque, size: usize) CudaError {
    return @enumFromInt(c.cudaMalloc(dev_ptr, size));
}

pub fn cudaFree(dev_ptr: ?*anyopaque) CudaError {
    return @enumFromInt(c.cudaFree(dev_ptr));
}

pub fn cudaMemcpy(
    dst: ?*anyopaque,
    src: ?*const anyopaque,
    count: usize,
    kind: cudaMemcpyKind,
) CudaError {
    return @enumFromInt(c.cudaMemcpy(dst, src, count, @intFromEnum(kind)));
}

pub fn cudaStreamCreate(stream: *cudaStream_t) CudaError {
    return @enumFromInt(c.cudaStreamCreate(stream));
}

pub fn cudaStreamDestroy(stream: cudaStream_t) CudaError {
    return @enumFromInt(c.cudaStreamDestroy(stream));
}

pub fn cudaStreamSynchronize(stream: cudaStream_t) CudaError {
    return @enumFromInt(c.cudaStreamSynchronize(stream));
}

pub fn cudaGetErrorString(err: CudaError) [*:0]const u8 {
    return @ptrCast(c.cudaGetErrorString(@intFromEnum(err)));
}

pub fn cudaGetLastError() CudaError {
    return @enumFromInt(c.cudaGetLastError());
}
