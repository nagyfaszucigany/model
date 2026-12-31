#include "main_gpu.c"

CUstream jaide_futhark_stream(struct futhark_context *ctx) {
    return ctx->stream;
}

#define JAIDE_ALLOC_TENSOR(TYPE, WIDTH) \
struct futhark_##TYPE##_3d *jaide_alloc_##TYPE##_3d( \
    struct futhark_context *ctx, int64_t d0, int64_t d1, int64_t d2) { \
    if (d0 <= 0 || d1 <= 0 || d2 <= 0 || d0 > INT64_MAX / d1 || \
        d0 * d1 > INT64_MAX / d2 / (WIDTH)) return NULL; \
    struct futhark_##TYPE##_3d *array = calloc(1, sizeof(*array)); \
    if (!array) return NULL; \
    lock_lock(&ctx->lock); \
    CUresult push = cuCtxPushCurrent(ctx->cu_ctx); \
    int failed = push != CUDA_SUCCESS; \
    if (!failed) { \
        failed = memblock_alloc_device(ctx, &array->mem, d0 * d1 * d2 * (WIDTH), "tensor"); \
        CUcontext current; \
        CUDA_SUCCEED_FATAL(cuCtxPopCurrent(&current)); \
    } \
    lock_unlock(&ctx->lock); \
    if (failed) { free(array); return NULL; } \
    array->shape[0] = d0; \
    array->shape[1] = d1; \
    array->shape[2] = d2; \
    return array; \
}

JAIDE_ALLOC_TENSOR(f16, 2)
JAIDE_ALLOC_TENSOR(f32, 4)
