const std = @import("std");
const jaide = @import("jaide");
const rsf_mod = jaide.rsf;
const types = jaide.types;

const RSF = rsf_mod.RSF;

const Rng = struct {
    state: u64,

    fn init(seed: u64) Rng {
        return .{ .state = seed };
    }

    fn nextU64(self: *Rng) u64 {
        self.state +%= 0x9E37_79B9_7F4A_7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    fn nextF32(self: *Rng) f32 {
        const v = self.nextU64() >> 40;
        return @as(f32, @floatFromInt(v)) / 8388608.0 - 1.0;
    }
};

const r_gpu = jaide.r_gpu;

fn makeTestModel(allocator: std.mem.Allocator, dim: usize, layers: usize, diffusion: bool) !RSF {
    var model = try RSF.initWithConfig(allocator, dim, layers, rsf_mod.RSFConfig{ .global_diffusion = diffusion });

    var rng = Rng.init(0x0DE0_0000 +% @as(u64, dim));
    const s_buf = try allocator.alloc(f32, dim * 2);
    defer allocator.free(s_buf);
    const t_buf = try allocator.alloc(f32, dim * 2);
    defer allocator.free(t_buf);
    var l: usize = 0;
    while (l < layers) : (l += 1) {
        for (0..dim) |d| {
            s_buf[d * 2 + 0] = rng.nextF32() * 0.02;
            s_buf[d * 2 + 1] = rng.nextF32() * 0.05;
            t_buf[d * 2 + 0] = rng.nextF32() * 0.02;
            t_buf[d * 2 + 1] = rng.nextF32() * 0.05;
        }
        try model.writeLayerWeights(l, s_buf, t_buf);
    }
    return model;
}

fn fillLatent(state: *rsf_mod.RSFLatentState, dim: usize, batch: usize, seed: u64) !void {
    var rng = Rng.init(seed);
    for (0..batch) |b| {
        const even = try state.evenView();
        const odd = try state.oddView();
        for (0..dim) |d| {
            try even.set(b, d, rng.nextF32() * 0.4);
            try odd.set(b, d, rng.nextF32() * 0.4);
        }
    }
}

test "rsfNative_rgpuShardedEquivalence" {
    const allocator = std.testing.allocator;
    const dim: usize = 32;
    const layers: usize = 4;
    const batch: usize = 3;

    for ([_]bool{ false, true }) |diffusion| {
        var model = try makeTestModel(allocator, dim, layers, diffusion);
        defer model.deinit();
        try std.testing.expectEqual(diffusion, try model.globalDiffusionEnabled());

        var rgpu = try r_gpu.RelationalGraphProcessingUnit.init(allocator, 2, 2);
        defer rgpu.deinit();
        try rgpu.distributeRSFModel(&model);

        var reference = try rsf_mod.RSFLatentState.init(allocator, &model, batch);
        defer reference.deinit();
        var sharded = try rsf_mod.RSFLatentState.init(allocator, &model, batch);
        defer sharded.deinit();
        try fillLatent(&reference, dim, batch, 0x51DE_0000);
        try sharded.data.copyFrom(&reference.data);
        reference.log_det = 0.0;
        sharded.log_det = 0.0;

        const reference_logdet = try model.forwardLatentWithLogDet(&reference);
        try rgpu.forwardRSF(&model, &sharded);

        for (reference.data.data, sharded.data.data) |a, b| {
            const tol = 1e-4 + 1e-3 * @abs(a);
            try std.testing.expect(@abs(a - b) <= tol);
        }
        try std.testing.expect(@abs(reference_logdet - sharded.log_det) < 1e-3);

        const stats = rgpu.getStatistics();
        if (diffusion) {
            try std.testing.expect(stats.diffusion_exchanges > 0);
        } else {
            try std.testing.expectEqual(@as(usize, 0), stats.diffusion_exchanges);
        }
        try std.testing.expect(stats.rsf_coupling_ops > 0);
        try std.testing.expectEqual(batch, stats.rsf_rows_flowed);
    }
}

test "rsfNative_rgpuRoundtripThroughShardedInverse" {
    const allocator = std.testing.allocator;
    const dim: usize = 16;
    const layers: usize = 3;
    const batch: usize = 2;

    var model = try makeTestModel(allocator, dim, layers, true);
    defer model.deinit();
    var rgpu = try r_gpu.RelationalGraphProcessingUnit.init(allocator, 2, 2);
    defer rgpu.deinit();
    try rgpu.distributeRSFModel(&model);

    var state = try rsf_mod.RSFLatentState.init(allocator, &model, batch);
    defer state.deinit();
    var original = try rsf_mod.RSFLatentState.init(allocator, &model, batch);
    defer original.deinit();
    try fillLatent(&state, dim, batch, 0x07F1_0001);
    try original.data.copyFrom(&state.data);
    state.log_det = 0.0;

    try rgpu.forwardRSF(&model, &state);
    try rgpu.inverseRSF(&model, &state);

    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (original.data.data, state.data.data) |a, b| {
        const diff: f64 = @as(f64, a) - @as(f64, b);
        num += diff * diff;
        den += @as(f64, a) * @as(f64, a);
    }
    const rel = @sqrt(num / @max(den, 1e-30));
    try std.testing.expect(rel < 1e-4);

    try std.testing.expect(@abs(state.log_det) < 1e-3);
}

test "rsfNative_rgpuPartitionIsDiffusionAligned" {
    const part = try r_gpu.planRSFPartition(49152, 8, true);
    try std.testing.expectEqual(@as(usize, 6), part.active_cores);
    try std.testing.expectEqual(@as(usize, 2), part.idle_cores);
    try std.testing.expectEqual(@as(usize, 8192), part.shard_len);
    try std.testing.expectEqual(@as(usize, 15), part.layout.stages);
    try std.testing.expect(part.shard_len <= part.layout.block / 2);
    try std.testing.expectEqual(@as(usize, 13), part.local_stages);
    try std.testing.expectEqual(@as(usize, 2), part.cross_stages);

    const plain = try r_gpu.planRSFPartition(32, 4, false);
    try std.testing.expectEqual(@as(usize, 8), plain.shard_len);
    try std.testing.expectEqual(@as(usize, 4), plain.active_cores);
    try std.testing.expectEqual(@as(usize, 0), plain.exchange_rounds_per_layer);

    const solo = try r_gpu.planRSFPartition(32, 1, true);
    try std.testing.expectEqual(@as(usize, 1), solo.active_cores);
    try std.testing.expectEqual(@as(usize, 0), solo.cross_stages);

    const p = try r_gpu.planRSFPartition(16, 2, true);
    for (0..16) |d| {
        try std.testing.expectEqual(p.coreOf(d), p.coreOfRowIndex(16, d));
        try std.testing.expectEqual(p.coreOf(d), p.coreOfRowIndex(16, 16 + d));
    }
}

test "rsfNative_midpointDepthAccounting" {
    const allocator = std.testing.allocator;
    const layers: usize = 8;
    const dim: usize = 12;
    const batch: usize = 2;

    var model = try makeTestModel(allocator, dim, layers, true);
    defer model.deinit();

    const split = try model.midpointSplit();
    try std.testing.expectEqual(layers, split.forward_layers + split.backward_layers);
    try std.testing.expectEqual(layers / 2, split.forward_layers);

    const half = (layers + 1) / 2;
    try std.testing.expect(split.forward_layers <= half);
    try std.testing.expect(split.backward_layers <= half);

    var input = try rsf_mod.RSFLatentState.init(allocator, &model, batch);
    defer input.deinit();
    try fillLatent(&input, dim, batch, 0x01D0_0001);

    var target = try input.clone(allocator);
    defer target.deinit();
    _ = try model.forwardLatentWithLogDet(&target);

    model.resetLayerApplicationCounter();
    var result = try model.midpointCollision(&input, &target, allocator);
    defer result.deinit();

    try std.testing.expectEqual(split.forward_layers, result.forward_layers);
    try std.testing.expectEqual(split.backward_layers, result.backward_layers);

    try std.testing.expect(result.collision_loss < 1e-6);

    try std.testing.expect(@abs(result.logdet_total - (result.logdet_forward + result.logdet_backward)) < 1e-6);
    try std.testing.expectEqual(layers, model.layerApplicationCount());
    try std.testing.expect(model.lastFrontierDepth() <= half);

    model.resetLayerApplicationCounter();
    var parallel = try model.midpointCollisionParallel(&input, &target, allocator);
    defer parallel.deinit();
    try std.testing.expect(@abs(parallel.collision_loss - result.collision_loss) < 1e-6);
    try std.testing.expect(@abs(parallel.logdet_total - result.logdet_total) < 1e-4);
    try std.testing.expectEqual(layers, model.layerApplicationCount());
}

test "Futhark training handles masked ranks and updates both optimizer states" {
    const allocator = std.testing.allocator;
    var model = try jaide.accel.RSFAccelerator.initMultiLayerWithSeed(8, 5, allocator, true, 431);
    defer model.deinit();
    try model.setClipRange(-0.1, 0.1);
    try std.testing.expectEqual(@as(f32, 0.1), model.clipRange()[1]);
    var embedding = try jaide.accel.EmbeddingAccelerator.init(allocator, &model.ctx, 6, 8, 17);
    defer embedding.deinit();
    const tokens = [_]u32{ 1, 2, 1, 0, 0, 0 };
    const predictions = [_]u32{ 2, 1, 3, 0, 0, 0 };
    const lengths = [_]usize{ 3, 0 };
    var input = try embedding.forwardPadded(&tokens, &lengths, 3);
    defer input.deinit();
    var frozen = try jaide.accel.FrozenEmbedding.initFromTrainableMaster(&embedding);
    defer frozen.deinit();
    var target = try frozen.forwardPadded(&predictions, &lengths, 3);
    defer target.deinit();
    {
        var empty = try model.fusedTrainingStep(&input, &target, &.{ 0, 0 }, true, 0, 1, 1, 0.001);
        defer empty.deinit();
        const metrics = try empty.finalize();
        try std.testing.expectEqual(@as(f32, 0), metrics.loss);
        try std.testing.expectEqual(@as(f32, 0), metrics.reconstruction_loss);
        try std.testing.expectEqual(@as(f32, 0), metrics.logdet_mean);
    }
    var step = try model.fusedTrainingStep(&input, &target, &lengths, true, 1, 0.3, 1, 0.001);
    defer step.deinit();
    const metrics = try step.finalize();
    try std.testing.expect(metrics.loss > 0);
    try std.testing.expect(std.math.isFinite(metrics.reconstruction_loss) and metrics.reconstruction_loss > 0);
    try embedding.backwardPaddedAccumulate(&tokens, &lengths, &step.input_delta);
    const gradient = try embedding.readGradient(allocator);
    defer allocator.free(gradient);
    for (gradient[0..8]) |value| try std.testing.expectEqual(@as(f32, 0), value);
    var norm: f32 = 0;
    for (gradient[8..24]) |value| norm += value * value;
    try std.testing.expect(norm > 0 and std.math.isFinite(norm));
    try model.applyStackGradientsSFD(&step.stack_gradient_s, &step.stack_gradient_t, 0.001, 0.9, 0.99, 1e-8, 0.05, 0.001);
    try embedding.applyGradientsSFD(0.001, 0.9, 0.99, 1e-8, 0.05, 0.001);
    try model.sync();
    try std.testing.expectEqual(@as(u64, 1), model.optimizerStep());
    try std.testing.expectEqual(@as(u64, 1), embedding.optimizer_step);
    const cleared = try embedding.readGradient(allocator);
    defer allocator.free(cleared);
    for (cleared) |value| try std.testing.expectEqual(@as(f32, 0), value);
}

test "independent target embeddings are deterministic and survive export" {
    const allocator = std.testing.allocator;
    var model = try jaide.accel.RSFAccelerator.initMultiLayerWithSeed(8, 2, allocator, true, 431);
    defer model.deinit();
    var embedding = try jaide.accel.EmbeddingAccelerator.init(allocator, &model.ctx, 6, 8, 17);
    defer embedding.deinit();
    var target = try jaide.accel.FrozenEmbedding.initIndependent(&model.ctx, allocator, 6, 8, 17);
    defer target.deinit();
    var second = try jaide.accel.FrozenEmbedding.initIndependent(&model.ctx, allocator, 6, 8, 17);
    defer second.deinit();
    const weights = try target.exportAsF32(allocator);
    defer allocator.free(weights);
    const repeated = try second.exportAsF32(allocator);
    defer allocator.free(repeated);
    try std.testing.expectEqualSlices(f32, weights, repeated);
    var restored = try jaide.accel.FrozenEmbedding.initFromMasterWeights(&model.ctx, allocator, 6, 8, weights);
    defer restored.deinit();
    const roundtrip = try restored.exportAsF32(allocator);
    defer allocator.free(roundtrip);
    try std.testing.expectEqualSlices(f32, weights, roundtrip);
    const source = try embedding.weight.valuesFlat(allocator);
    defer allocator.free(source);
    for (0..6) |row| {
        var differs = false;
        for (0..8) |col| {
            const index = row * 8 + col;
            if (@as(f32, source[index]) != weights[index]) differs = true;
        }
        try std.testing.expect(differs);
    }
}

test "contextual embedding agrees with inference and scatters exact gradients within each sequence" {
    const allocator = std.testing.allocator;
    var model = try jaide.accel.RSFAccelerator.initMultiLayerWithSeed(8, 2, allocator, true, 431);
    defer model.deinit();
    var embedding = try jaide.accel.EmbeddingAccelerator.init(allocator, &model.ctx, 23, 8, 17);
    defer embedding.deinit();
    embedding.contextual = true;
    const tokens = [_]u32{ 4, 5, 6, 7, 8, 6, 4, 9, 6, 7, 8, 0 };
    const lengths = [_]usize{ 6, 5 };
    const data = try embedding.weight.valuesFlat(allocator);
    defer allocator.free(data);
    var source: [23 * 8]f32 = undefined;
    for (data, &source) |value, *out| out.* = value;
    var input = try embedding.forwardPadded(&tokens, &lengths, 6);
    defer input.deinit();
    const actual = try input.valuesFlat(allocator);
    defer allocator.free(actual);
    var expected_gradient = [_]f32{0} ** (23 * 8);
    var values: [12 * 8]f32 = undefined;
    for (&values, 0..) |*value, i| value.* = @floatFromInt(i + 1);
    for (lengths, 0..) |length, b| {
        for (0..6) |t| {
            const offset = (b * 6 + t) * 8;
            var expected = [_]f32{0} ** 8;
            if (t < length) {
                const prefix = tokens[b * 6 ..][0 .. t + 1];
                try jaide.context_embedding.gather(&expected, &source, prefix);
                for (jaide.context_embedding.rows(prefix, 23), 0..) |row, block| {
                    for (0..2) |k| {
                        const col = block * 2 + k;
                        expected_gradient[row * 8 + col] += values[offset + col];
                    }
                }
            }
            for (expected, actual[offset..][0..8]) |value, found| try std.testing.expectEqual(value, @as(f32, found));
        }
    }
    try std.testing.expectEqualSlices(f16, actual[0..8], actual[48..56]);
    try std.testing.expect(!std.mem.eql(f16, actual[32..40], actual[80..88]));
    var delta = try jaide.accel.FutharkArray3DF32.newFromFlat(&model.ctx, &values, 2, 6, 8);
    defer delta.deinit();
    try embedding.backwardPaddedAccumulate(&tokens, &lengths, &delta);
    const gradient = try embedding.readGradient(allocator);
    defer allocator.free(gradient);
    try std.testing.expectEqualSlices(f32, &expected_gradient, gradient);
    var row: [8]f32 = undefined;
    try std.testing.expectError(error.InvalidContextToken, jaide.context_embedding.gather(&row, &source, &.{23}));
    try std.testing.expectError(error.InvalidContextDimensions, jaide.context_embedding.gather(&row, &source, &.{}));
}

test "v9 uses ranked rows in both forward and gradient scatter with isolated sequences" {
    const allocator = std.testing.allocator;
    var model = try jaide.accel.RSFAccelerator.initMultiLayerWithSeed(8, 2, allocator, true, 431);
    defer model.deinit();
    var embedding = try jaide.accel.EmbeddingAccelerator.init(allocator, &model.ctx, 128, 8, 17);
    defer embedding.deinit();
    embedding.contextual = true;
    embedding.streaming = true;
    var tokens: [2 * 64]u32 = undefined;
    for (&tokens, 0..) |*x, i| x.* = @intCast(i % 64 + 4);
    tokens[63] = tokens[0];
    tokens[127] = tokens[64];
    tokens[65] = 90;
    const lengths = [_]usize{ 64, 64 };
    const data = try embedding.weight.valuesFlat(allocator);
    defer allocator.free(data);
    var input = try embedding.forwardPadded(&tokens, &lengths, 64);
    defer input.deinit();
    const actual = try input.valuesFlat(allocator);
    defer allocator.free(actual);
    var values = [_]f32{0} ** (128 * 8);
    var expected = [_]f32{0} ** (128 * 8);
    for ([_]usize{ 5, 90 }, 0..) |retrieved, b| {
        const local = jaide.context_embedding.rows(tokens[b * 64 ..][0..64], 128)[3];
        const row = 4 + (local - 4 + retrieved) % 124;
        const col = (b * 64 + 63) * 8 + 6;
        try std.testing.expectEqualSlices(f16, data[row * 8 + 6 ..][0..2], actual[col..][0..2]);
        values[col] = 1;
        expected[row * 8 + 6] = 1;
    }
    var delta = try jaide.accel.FutharkArray3DF32.newFromFlat(&model.ctx, &values, 2, 64, 8);
    defer delta.deinit();
    try embedding.backwardPaddedAccumulate(&tokens, &lengths, &delta);
    const gradient = try embedding.readGradient(allocator);
    defer allocator.free(gradient);
    try std.testing.expectEqualSlices(f32, &expected, gradient);
}

test "midpoint volume and collision adjoints agree with finite differences" {
    const allocator = std.testing.allocator;
    const dim = 4;
    const layers = 3;
    const batch = 2;
    const coefficient: f32 = 3.25;
    var model = try makeTestModel(allocator, dim, layers, true);
    defer model.deinit();
    var input = try rsf_mod.RSFLatentState.init(allocator, &model, batch);
    defer input.deinit();
    try fillLatent(&input, dim, batch, 4182);
    var target = try rsf_mod.RSFLatentState.init(allocator, &model, batch);
    defer target.deinit();
    try fillLatent(&target, dim, batch, 3217);
    var result = try model.midpointCollision(&input, &target, allocator);
    defer result.deinit();
    var grad = try rsf_mod.RSFLatentState.init(allocator, &model, batch);
    defer grad.deinit();
    var reference: [layers][2][dim * 2]f32 = undefined;
    try model.zeroGradients();
    try model.midpointBackward(&result, 1, coefficient, &grad);
    for (0..layers) |l| try model.readLayerGradients(l, &reference[l][0], &reference[l][1]);
    try model.zeroGradients();
    try model.midpointBackwardParallel(&result, 1, coefficient, &grad);
    for (0..layers) |l| {
        var weights: [2][dim * 2]f32 = undefined;
        var gradients: [2][dim * 2]f32 = undefined;
        try model.readLayerGradients(l, &gradients[0], &gradients[1]);
        try model.readLayerWeights(l, &weights[0], &weights[1]);
        for (0..2) |k| {
            for (0..dim * 2) |i| {
                try std.testing.expectApproxEqAbs(reference[l][k][i], gradients[k][i], 1.0e-6);
                const step: f32 = 1.0 / 512.0;
                const current = weights[k][i];
                var values: [2]f32 = undefined;
                for ([_]f32{ -step, step }, 0..) |delta, j| {
                    weights[k][i] = current + delta;
                    try model.writeLayerWeights(l, &weights[0], &weights[1]);
                    var evaluation = try model.midpointCollision(&input, &target, allocator);
                    defer evaluation.deinit();
                    const volume = evaluation.logdet_total / (dim * layers);
                    values[j] = evaluation.collision_loss + coefficient * volume * volume;
                }
                weights[k][i] = current;
                try model.writeLayerWeights(l, &weights[0], &weights[1]);
                try std.testing.expectApproxEqAbs((values[1] - values[0]) / (2 * step), gradients[k][i], 5.0e-5);
            }
        }
    }
}

test "discarding a spectral update restores the previous embedding and both iteration vectors" {
    const allocator = std.testing.allocator;
    const Embedding = jaide.accel.EmbeddingAccelerator;
    const Vector = jaide.accel.FutharkArray1DF32;
    var model = try jaide.accel.RSFAccelerator.initMultiLayerWithSeed(8, 2, allocator, true, 431);
    defer model.deinit();
    var embedding = try Embedding.init(allocator, &model.ctx, 6, 8, 17);
    defer embedding.deinit();
    const initial_u = [_]f32{ 1, 0, 0, 0, 0, 0 };
    const initial_v = [_]f32{ 0, 1, 0, 0, 0, 0, 0, 0 };
    var u = try Vector.newFromSlice(&model.ctx, &initial_u);
    defer u.deinit();
    var v = try Vector.newFromSlice(&model.ctx, &initial_v);
    defer v.deinit();
    const rms = try embedding.sourceRootMeanSquare();
    var previous: ?Embedding.Previous = null;
    var spectral: ?Embedding.SpectralPrevious = null;
    {
        defer Embedding.Previous.finish(&previous, &embedding, false);
        defer Embedding.SpectralPrevious.finish(&spectral, &embedding, &u, &v, false);
        try embedding.stageUpdate(&previous, 0.001, 0.9, 0.99, 1e-8, 0.05, 0.001);
        try embedding.stageSpectralNormalize(&u, &v, 5, 0.001, &spectral);
        try std.testing.expect(try embedding.sourceRootMeanSquare() < rms);
    }
    try std.testing.expectEqual(rms, try embedding.sourceRootMeanSquare());
    try std.testing.expectEqual(@as(u64, 0), embedding.optimizer_step);
    const restored_u = try u.valuesSlice(allocator);
    defer allocator.free(restored_u);
    const restored_v = try v.valuesSlice(allocator);
    defer allocator.free(restored_v);
    try std.testing.expectEqualSlices(f32, &initial_u, restored_u);
    try std.testing.expectEqualSlices(f32, &initial_v, restored_v);
}
