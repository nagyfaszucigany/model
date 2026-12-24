#ifdef JAIDE_FUTHARK_CUDA
#include "main_gpu.h"
typedef CUdeviceptr RawBuffer;
#else
#include "main_cpu.h"
typedef unsigned char *RawBuffer;
#endif

#define CHECK_ABI(name, result, ...) \
    _Static_assert(__builtin_types_compatible_p(__typeof__(&name), result (*)(__VA_ARGS__)), #name " ABI mismatch")

#ifdef JAIDE_FUTHARK_CUDA
CHECK_ABI(futhark_context_config_set_device, void,
    struct futhark_context_config *,
    const char *);
#endif
#ifdef JAIDE_FUTHARK_CUDA
CHECK_ABI(futhark_context_config_set_default_group_size, void,
    struct futhark_context_config *,
    int);
#endif
#ifdef JAIDE_FUTHARK_CUDA
CHECK_ABI(futhark_context_config_set_default_num_groups, void,
    struct futhark_context_config *,
    int);
#endif
#ifdef JAIDE_FUTHARK_CUDA
CHECK_ABI(futhark_context_config_set_default_tile_size, void,
    struct futhark_context_config *,
    int);
#endif
CHECK_ABI(futhark_context_config_set_cache_file, void,
    struct futhark_context_config *,
    const char *);
CHECK_ABI(futhark_context_config_set_logging, void,
    struct futhark_context_config *,
    int);
CHECK_ABI(futhark_context_config_set_debugging, void,
    struct futhark_context_config *,
    int);
CHECK_ABI(futhark_context_config_set_profiling, void,
    struct futhark_context_config *,
    int);
#ifdef JAIDE_FUTHARK_CUDA
CHECK_ABI(futhark_context_config_set_unified_memory, void,
    struct futhark_context_config *,
    int);
#endif
CHECK_ABI(futhark_context_config_new, struct futhark_context_config *,
    void);
CHECK_ABI(futhark_context_config_free, void,
    struct futhark_context_config *);
CHECK_ABI(futhark_context_new, struct futhark_context *,
    struct futhark_context_config *);
CHECK_ABI(futhark_context_free, void,
    struct futhark_context *);
CHECK_ABI(futhark_context_sync, int,
    struct futhark_context *);
CHECK_ABI(futhark_context_get_error, char *,
    struct futhark_context *);
CHECK_ABI(futhark_context_clear_caches, int,
    struct futhark_context *);
CHECK_ABI(futhark_new_f16_2d, struct futhark_f16_2d *,
    struct futhark_context *,
    const uint16_t *,
    int64_t,
    int64_t);
CHECK_ABI(futhark_new_f16_3d, struct futhark_f16_3d *,
    struct futhark_context *,
    const uint16_t *,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_free_f16_2d, int,
    struct futhark_context *,
    struct futhark_f16_2d *);
CHECK_ABI(futhark_free_f16_3d, int,
    struct futhark_context *,
    struct futhark_f16_3d *);
CHECK_ABI(futhark_values_f16_2d, int,
    struct futhark_context *,
    struct futhark_f16_2d *,
    uint16_t *);
CHECK_ABI(futhark_values_f16_3d, int,
    struct futhark_context *,
    struct futhark_f16_3d *,
    uint16_t *);
CHECK_ABI(futhark_new_f32_1d, struct futhark_f32_1d *,
    struct futhark_context *,
    const float *,
    int64_t);
CHECK_ABI(futhark_new_f32_2d, struct futhark_f32_2d *,
    struct futhark_context *,
    const float *,
    int64_t,
    int64_t);
CHECK_ABI(futhark_new_f32_3d, struct futhark_f32_3d *,
    struct futhark_context *,
    const float *,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_new_u64_1d, struct futhark_u64_1d *,
    struct futhark_context *,
    const uint64_t *,
    int64_t);
CHECK_ABI(futhark_new_i64_1d, struct futhark_i64_1d *,
    struct futhark_context *,
    const int64_t *,
    int64_t);
CHECK_ABI(futhark_new_u8_2d, struct futhark_u8_2d *,
    struct futhark_context *,
    const uint8_t *,
    int64_t,
    int64_t);
CHECK_ABI(futhark_free_f32_1d, int,
    struct futhark_context *,
    struct futhark_f32_1d *);
CHECK_ABI(futhark_free_f32_2d, int,
    struct futhark_context *,
    struct futhark_f32_2d *);
CHECK_ABI(futhark_free_f32_3d, int,
    struct futhark_context *,
    struct futhark_f32_3d *);
CHECK_ABI(futhark_free_u64_1d, int,
    struct futhark_context *,
    struct futhark_u64_1d *);
CHECK_ABI(futhark_free_i64_1d, int,
    struct futhark_context *,
    struct futhark_i64_1d *);
CHECK_ABI(futhark_free_u8_2d, int,
    struct futhark_context *,
    struct futhark_u8_2d *);
CHECK_ABI(futhark_values_f32_1d, int,
    struct futhark_context *,
    struct futhark_f32_1d *,
    float *);
CHECK_ABI(futhark_values_f32_2d, int,
    struct futhark_context *,
    struct futhark_f32_2d *,
    float *);
CHECK_ABI(futhark_values_f32_3d, int,
    struct futhark_context *,
    struct futhark_f32_3d *,
    float *);
CHECK_ABI(futhark_values_u64_1d, int,
    struct futhark_context *,
    struct futhark_u64_1d *,
    uint64_t *);
CHECK_ABI(futhark_values_i64_1d, int,
    struct futhark_context *,
    struct futhark_i64_1d *,
    int64_t *);
CHECK_ABI(futhark_values_u8_2d, int,
    struct futhark_context *,
    struct futhark_u8_2d *,
    uint8_t *);
CHECK_ABI(futhark_values_raw_f32_1d, RawBuffer,
    struct futhark_context *,
    struct futhark_f32_1d *);
CHECK_ABI(futhark_values_raw_f32_2d, RawBuffer,
    struct futhark_context *,
    struct futhark_f32_2d *);
CHECK_ABI(futhark_values_raw_f32_3d, RawBuffer,
    struct futhark_context *,
    struct futhark_f32_3d *);
CHECK_ABI(futhark_entry_matmul, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_f32_2d *,
    const struct futhark_f32_2d *);
CHECK_ABI(futhark_entry_rsf_forward, int,
    struct futhark_context *,
    struct futhark_f16_2d **,
    const struct futhark_f16_2d *,
    const struct futhark_f16_2d *,
    const struct futhark_f16_2d *,
    float,
    float,
    bool,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_entry_zeros_matrix_f32, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    int64_t,
    int64_t);
CHECK_ABI(futhark_entry_scale_matrix_f32, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_f32_2d *,
    float);
CHECK_ABI(futhark_entry_clip_matrix_global_norm_f32, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_f32_2d *,
    float);
CHECK_ABI(futhark_entry_embedding_sum_squares, int,
    struct futhark_context *,
    float *,
    const struct futhark_f16_2d *);
CHECK_ABI(futhark_entry_master_weights_to_f16_3d, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_f32_3d *);
CHECK_ABI(futhark_entry_master_weights_to_f16_2d, int,
    struct futhark_context *,
    struct futhark_f16_2d **,
    const struct futhark_f32_2d *);
CHECK_ABI(futhark_entry_embedding_update_sfd_master, int,
    struct futhark_context *,
    struct futhark_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32 **,
    const struct futhark_f32_2d *,
    const struct futhark_f32_2d *,
    const struct futhark_f32_2d *,
    const struct futhark_f32_2d *,
    float,
    float,
    float,
    int64_t,
    float,
    float,
    float);
CHECK_ABI(futhark_free_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32, int,
    struct futhark_context *,
    struct futhark_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32_0, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32_1, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32_2, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_opaque_tup3_arr2d_f32_arr2d_f32_arr2d_f32 *);
CHECK_ABI(futhark_entry_rsf_stack_forward, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    float,
    float,
    bool,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_entry_rsf_stack_inverse, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    float,
    float,
    bool,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_entry_rsf_stack_backward_gradients_fused, int,
    struct futhark_context *,
    struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 **,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    const struct futhark_i64_1d *,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    bool,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    bool,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_free_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32, int,
    struct futhark_context *,
    struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32_0, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32_1, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32_2, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32_3, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32_4, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32_5, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32_6, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32_7, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup8_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_f32_f32 *);
CHECK_ABI(futhark_entry_stack_update_sfd_block2x2_master, int,
    struct futhark_context *,
    struct futhark_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32 **,
    const struct futhark_f32_3d *,
    const struct futhark_f32_3d *,
    const struct futhark_f32_3d *,
    const struct futhark_f32_3d *,
    float,
    float,
    float,
    int64_t,
    float,
    float,
    float);
CHECK_ABI(futhark_free_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32, int,
    struct futhark_context *,
    struct futhark_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32_0, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32_1, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32_2, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup3_arr3d_f32_arr3d_f32_arr3d_f32 *);
CHECK_ABI(futhark_entry_embedding_forward_padded, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_i64_1d *,
    const struct futhark_i64_1d *,
    const struct futhark_i64_1d *,
    const struct futhark_f16_2d *);
CHECK_ABI(futhark_entry_embedding_backward_padded, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_i64_1d *,
    const struct futhark_i64_1d *,
    const struct futhark_i64_1d *,
    const struct futhark_f32_3d *,
    const struct futhark_f32_2d *);
CHECK_ABI(futhark_entry_embedding_context_forward, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_i64_1d *,
    const struct futhark_i64_1d *,
    const struct futhark_i64_1d *,
    const struct futhark_f16_2d *);
CHECK_ABI(futhark_entry_embedding_context_backward, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_i64_1d *,
    const struct futhark_i64_1d *,
    const struct futhark_i64_1d *,
    const struct futhark_f32_3d *,
    const struct futhark_f32_2d *);
CHECK_ABI(futhark_entry_stack_spectral_normalize_exact, int,
    struct futhark_context *,
    struct futhark_opaque_tup3_arr3d_f32_f32_f32 **,
    const struct futhark_f32_3d *,
    float);
CHECK_ABI(futhark_free_opaque_tup3_arr3d_f32_f32_f32, int,
    struct futhark_context *,
    struct futhark_opaque_tup3_arr3d_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr3d_f32_f32_f32_0, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup3_arr3d_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr3d_f32_f32_f32_1, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup3_arr3d_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup3_arr3d_f32_f32_f32_2, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup3_arr3d_f32_f32_f32 *);
CHECK_ABI(futhark_entry_embedding_spectral_normalize, int,
    struct futhark_context *,
    struct futhark_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32 **,
    const struct futhark_f32_2d *,
    const struct futhark_f32_1d *,
    const struct futhark_f32_1d *,
    int64_t,
    float);
CHECK_ABI(futhark_free_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32, int,
    struct futhark_context *,
    struct futhark_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32_0, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32_1, int,
    struct futhark_context *,
    struct futhark_f32_1d **,
    const struct futhark_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32_2, int,
    struct futhark_context *,
    struct futhark_f32_1d **,
    const struct futhark_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32_3, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32_4, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup5_arr2d_f32_arr1d_f32_arr1d_f32_f32_f32 *);
CHECK_ABI(futhark_entry_grad_stack_sum_squares, int,
    struct futhark_context *,
    double *,
    const struct futhark_f32_3d *,
    const struct futhark_f32_3d *);
CHECK_ABI(futhark_entry_embedding_clip_with_reference_f32, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_f32_2d *,
    float,
    double);
CHECK_ABI(futhark_entry_embedding_clip_row_rms, int,
    struct futhark_context *,
    struct futhark_f32_2d **,
    const struct futhark_f32_2d *,
    float,
    float);
CHECK_ABI(futhark_entry_embedding_diagnostics, int,
    struct futhark_context *,
    double *,
    double *,
    double *,
    double *,
    double *,
    double *,
    const struct futhark_f32_2d *);
CHECK_ABI(futhark_entry_graph_batch_encode, int,
    struct futhark_context *,
    struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 **,
    const struct futhark_u64_1d *,
    uint64_t);
CHECK_ABI(futhark_free_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64, int,
    struct futhark_context *,
    struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 *);
CHECK_ABI(futhark_project_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64_0, int,
    struct futhark_context *,
    struct futhark_u64_1d **,
    const struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 *);
CHECK_ABI(futhark_project_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64_1, int,
    struct futhark_context *,
    struct futhark_f32_1d **,
    const struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 *);
CHECK_ABI(futhark_project_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64_2, int,
    struct futhark_context *,
    struct futhark_f32_1d **,
    const struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 *);
CHECK_ABI(futhark_project_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64_3, int,
    struct futhark_context *,
    struct futhark_f32_1d **,
    const struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 *);
CHECK_ABI(futhark_project_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64_4, int,
    struct futhark_context *,
    struct futhark_f32_1d **,
    const struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 *);
CHECK_ABI(futhark_project_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64_5, int,
    struct futhark_context *,
    struct futhark_i64_1d **,
    const struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 *);
CHECK_ABI(futhark_project_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64_6, int,
    struct futhark_context *,
    struct futhark_i64_1d **,
    const struct futhark_opaque_tup7_arr1d_u64_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_i64_arr1d_i64 *);
CHECK_ABI(futhark_entry_rsf_stack_midpoint_fused, int,
    struct futhark_context *,
    struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 **,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    const struct futhark_i64_1d *,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    float,
    float,
    float,
    bool,
    bool,
    float,
    float,
    float,
    float,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_free_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32, int,
    struct futhark_context *,
    struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_0, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_1, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_2, int,
    struct futhark_context *,
    struct futhark_f32_3d **,
    const struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_3, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_4, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_5, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 *);
CHECK_ABI(futhark_project_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_6, int,
    struct futhark_context *,
    float *,
    const struct futhark_opaque_tup7_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32 *);
CHECK_ABI(futhark_entry_rsf_causal_bitmask_forward, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_f16_3d *,
    const struct futhark_u8_2d *,
    const struct futhark_f16_2d *,
    const struct futhark_f16_2d *,
    float,
    float,
    bool,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_entry_rsf_causal_bitmask_inverse, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_f16_3d *,
    const struct futhark_u8_2d *,
    const struct futhark_f16_2d *,
    const struct futhark_f16_2d *,
    float,
    float,
    bool,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_entry_rsf_causal_bitmask_forward_stack, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_f16_3d *,
    const struct futhark_u8_2d *,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    float,
    float,
    bool,
    int64_t,
    int64_t,
    int64_t);
CHECK_ABI(futhark_entry_rsf_causal_bitmask_inverse_stack, int,
    struct futhark_context *,
    struct futhark_f16_3d **,
    const struct futhark_f16_3d *,
    const struct futhark_u8_2d *,
    const struct futhark_f16_3d *,
    const struct futhark_f16_3d *,
    float,
    float,
    bool,
    int64_t,
    int64_t,
    int64_t);
