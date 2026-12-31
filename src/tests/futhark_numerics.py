import ast
import math
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


def encode(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return "[" + ",".join(map(encode, value)) + "]"
    return str(value)


class AcceleratedNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.work.cleanup)
        cls.binary = Path(cls.work.name) / "main"
        source = Path(__file__).resolve().parents[1] / "hw" / "accel" / "main.fut"
        subprocess.run(["futhark", "c", str(source), "-o", str(cls.binary)], check=True)

    def invoke(self, entry, *args, rejected=False, binary=None):
        result = subprocess.run(
            [str(binary or self.binary), "-e", entry],
            input=" ".join(map(encode, args)) + "\n",
            text=True,
            capture_output=True,
        )
        if rejected:
            self.assertGreater(result.returncode, 0)
            self.assertIn("assertion", result.stderr.lower())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return [ast.literal_eval(re.sub(r"(?:f(?:16|32)|[ui]64)\b", "", line))
                for line in result.stdout.splitlines()]

    def close(self, value, expected, tolerance=1e-5):
        if isinstance(expected, list):
            self.assertEqual(len(value), len(expected))
            for a, b in zip(value, expected):
                self.close(a, b, tolerance)
        else:
            self.assertTrue(math.isclose(value, expected, abs_tol=tolerance, rel_tol=tolerance),
                            f"{value} != {expected}")

    def test_dense_sfd(self):
        binary = Path(self.work.name) / "dense_sfd"
        source = Path(__file__).resolve().parents[1] / "hw" / "accel" / "dense_sfd.fut"
        subprocess.run(["futhark", "c", str(source), "-o", str(binary)], check=True)
        arrays = ([1., -1.], [3., 4.], [0., 0.], [0., 0.])
        params = (0.01, 0., 0., 1, 1., 1., 0.001, 0.5)
        block = self.invoke("dense_blocks", *arrays, [0.], *params, binary=binary)
        diagonal = self.invoke("dense_diagonal", *arrays, *params, binary=binary)
        self.close(block, [[1-.015/7.25, -1-.02/7.25], [1.5, 2.], [2.25, 4.], [3.]])
        self.close(diagonal, [[1-.015/2.5, -1-.02/3], [1.5, 2.], [2.25, 4.]])

    def test_seeded_graph_encoding(self):
        other = Path(self.work.name) / "kernels"
        source = Path(__file__).resolve().parents[1] / "hw" / "accel" / "futhark_kernels.fut"
        subprocess.run(["futhark", "c", str(source), "-o", str(other)], check=True)
        hashes = list(range(67))
        direct = self.invoke("graph_batch_encode", hashes, 42)
        legacy = self.invoke("graph_batch_encode", hashes, 42, binary=other)
        packed = self.invoke("graph_batch_encode_bitmask", hashes, 42, binary=other)
        self.close(direct, legacy)
        self.close(direct, packed[:5] + packed[6:])
        self.assertEqual(direct[0], hashes)
        self.assertNotEqual(direct[1], self.invoke("graph_batch_encode", hashes, 43)[1])
        for i, words in enumerate(packed[5]):
            expected = sum(1 << j for j in range(max(0, i - 3), i))
            self.assertEqual(words[0] | words[1] << 64, expected)
            self.close(sum(channel[i] ** 2 for channel in direct[1:5]), 1.0)

    def test_zero_matrix(self):
        for rows, cols in [(2, 37), (11, 5), (1, 1)]:
            result, = self.invoke("zeros_matrix_f32", rows, cols)
            self.close(result, [[0.0] * cols for _ in range(rows)])

    def test_matmul_cancellation(self):
        result, = self.invoke("matmul", [[3e38, 3e38, 2]], [[2], [-2], [3]])
        self.close(result, [[6]])
        result, = self.invoke("matmul", [[1e30, 1, -1e30]], [[1], [1], [1]])
        self.close(result, [[1]])

    def test_global_clipping(self):
        self.invoke("clip_matrix_global_norm_f32", "[[f32.nan,f32.inf,3]]", 2, rejected=True)
        for matrix, bound, expected in [
            ([[3e38, 3e38]], 1, [[math.sqrt(0.5)] * 2]),
            ([[3, 4]], 0, [[0, 0]]),
            ([[3e-20, 4e-20]], 1e-20, [[6e-21, 8e-21]]),
        ]:
            result, = self.invoke("clip_matrix_global_norm_f32", matrix, bound)
            self.close(result, expected, 1e-6 if bound >= 1 else 1e-25)

    def test_positions_and_padding(self):
        args = ([1, 2, 0, 1], [2], [1, 1, 0, 3])
        output, = self.invoke("embedding_forward_padded", *args, [[0], [1], [2]])
        self.close(output, [[[2], [2], [1], [0]]])
        grad, = self.invoke("embedding_backward_padded", *args,
                            [[[1], [2], [3], [4]]], [[1], [2], [3]])
        self.close(grad, [[1], [5], [6]])

    def test_spectral_extremes(self):
        output, before, after = self.invoke("stack_spectral_normalize_exact", [[[3e38, 0], [3e38, 0]]], 1)
        self.close(output, [[[math.sqrt(0.5), 0]] * 2])
        self.assertGreater(before, 3e38)
        self.close(after, 1)
        zero, _, after = self.invoke("stack_spectral_normalize_exact", [[[1, 2]]], 0)
        self.close(zero, [[[0, 0]]])
        self.close(after, 0)

    def test_embedding_power_iteration_uses_spectral_scale(self):
        matrix = [[0.75, 0, 0], [0, 0.75, 0], [0, 0, 0.75]]
        result, _, _, before, after = self.invoke(
            "embedding_spectral_normalize", matrix, [1, 0, 0], [1, 0, 0], 8, 0.9)
        self.close(result, matrix)
        self.close(before, 0.75)
        self.close(after, 0.75)

    def test_spectral_null_space(self):
        for steps in [0, 1, 4]:
            result, u, v, before, after = self.invoke(
                "embedding_spectral_normalize", [[1, -1], [-1, 1]], [3e38]*2, [1, 1], steps, 1)
            self.close(result, [[0.5, -0.5], [-0.5, 0.5]])
            self.close(math.hypot(*u), 1)
            self.close(math.hypot(*v), 1)
            self.assertGreater(before, 0)
            self.close(after, before/2)

    def test_sample_fisher_cancellation(self):
        zeros = [[[0, 0]]]
        x = [[[1, 0]], [[-1, 0]]]
        targets = [[[0, 1]], [[0, -1]]]
        result = self.invoke("rsf_train_causal", targets, x, [1, 1], zeros, zeros,
                             True, 1, -5, 5, 0, 1, 0, False, 1, 2, 1)
        grad = result[1]
        self.close(grad[0][0][:2], [0, 0])
        self.assertGreater(grad[0][0][4], 0)
        weights, _, fisher = self.invoke("stack_update_sfd_block2x2_master", zeros, grad,
                                       zeros, [[[0, 0, 0]]], 0.1, 0, 0, 1, 1e-8, 1, 0.1)
        self.close(weights, zeros)
        self.close(fisher[0][0], grad[0][0][2:])
        scaled, = self.invoke("scale_stack_f32", grad, 0.5)
        self.close(scaled[0][0][4], 0.25 * grad[0][0][4])
        factor, = self.invoke("gradient_factor", grad, grad, [[0]], 0.001)
        self.close(factor, 1)

    def test_rank_one_fisher(self):
        w, _, fisher = self.invoke("stack_update_sfd_block2x2_master", [[[1, 1]]], [[[1, 1]]],
                                   [[[0, 0]]], [[[0, 0, 0]]], 0.1, 0, 0, 1, 1e-8, 1, 0)
        self.close(w, [[[0.95, 0.95]]])
        self.close(fisher, [[[1, 1, 1]]])

    def test_fisher_projection_and_overflow(self):
        for grad in [[1e4, 1], [3e38, -3e38]]:
            w, _, fisher = self.invoke("stack_update_sfd_block2x2_master", [[[1, 1]]], [[grad]],
                                       [[[0, 0]]], [[[0, 0, 0]]], 0.1, 0, 0, 1, 1e-8, 0.1, 0)
            a, b, c = fisher[0][0]
            self.assertGreaterEqual(a*c, b*b)
            self.assertGreater(a, 0)
            self.assertTrue(all(0.8999 <= value <= 1.1001 for value in w[0][0]))
        w, _, f = self.invoke("embedding_update_sfd_master", [[1]], [[3e38]], [[0]], [[0]],
                              10, 0, 0, 1, 1e-8, 0.1, 0)
        self.close(w, [[0.9]])
        self.close(f, [[1e6]])

    def test_embedding_sfd_shadow(self):
        args = ([[0.01, -0.02, 0.1]], [[0.003, -0.002, 0]],
                [[0.005, -0.006, -0.007]], [[0.0001, 0, 0.0003]],
                0.001, 0.9, 0.99, 7, 1e-8, 0.1, 0.001)
        master, momentum, fisher = self.invoke("embedding_update_sfd_master", *args)
        shadow, = self.invoke("master_weights_to_f16_2d", master)
        result = self.invoke("embedding_update_sfd_with_shadow", *args)
        self.close(result, [master, momentum, fisher, shadow])

    def test_invalid_diffusion(self):
        for args in [(1, 3, 1), (2, 4, 2), (1, 4, 3), (0, 4, 2), (1, 4, -1), (1, 4, 63)]:
            self.invoke("rsf_forward", [[1, 2, 3, 4]], [[0, 0]]*2, [[0, 0]]*2,
                        -5, 5, True, *args, rejected=True)

    def test_identity_and_overflow(self):
        entire_range = [[[65504, -65504]]]
        empty = "empty([0][1][2]f16)"
        for entry in ["rsf_stack_forward", "rsf_stack_inverse",
                      "rsf_stack_forward_causal", "rsf_stack_inverse_causal"]:
            out, = self.invoke(entry, entire_range, empty, empty, -5, 5, False, 1, 2, 1)
            self.close(out, entire_range)
        self.invoke("rsf_forward", [[65504, 0]], [[0, 5]], [[0, 0]],
                    -5, 5, False, 1, 2, 1, rejected=True)
        self.invoke("rsf_forward", [[0, 1]], [[0, 100]], [[0, 0]],
                    -5, 100, False, 1, 2, 1, rejected=True)

    def test_small_spectral_target(self):
        matrix = [[0, 1, 0], [0, 0, 2], [3, 0, 0]]
        normalized, _, _, _, _ = self.invoke("embedding_spectral_normalize", matrix,
                                              [1, 0, 0], [0, 1, 0], 1, 1e-8)
        self.assertGreater(normalized[2][0], 9.99e-9)
        self.assertLessEqual(normalized[2][0], 1e-8)

    def test_checkpointed_adjoint(self):
        weights = [[[0, 0]]]*10
        result = self.invoke("rsf_stack_midpoint_fused", [[[1, 2]]], [[[3, 4]]], [1],
                             weights, weights, -5, 5, 0, False, True, 1, 1, 2, 1)
        self.close(result[2], [[[-3, 5]]])
        self.close(result[3], 17)
        self.close(result[0][0], [[-6, -3]])
        self.close(result[1][-1], [[7, math.sqrt(2)]])

    def test_multilayer_roundtrip(self):
        x = [[[1, 2, 3, 4, 5, 6]]]
        args = ([[[0, 0]]*3]*5, [[[0, 0]]*3]*5, -5, 5, True, 3, 2, 1)
        y, = self.invoke("rsf_stack_forward", x, *args)
        z, = self.invoke("rsf_stack_inverse", y, *args)
        self.close(z, x, 0.006)

    def test_causal_masks(self):
        x = [[[1, 2], [3, 4], [1, 2]]]
        args = ([[[0.125, 0]]], [[[0.25, 0]]], -5, 5, False, 1, 2, 1)
        strict, = self.invoke("rsf_stack_forward_causal", x, *args)
        for mask in [[[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 0, 0], [0, 0, 0], [1, 0, 0]]]:
            y, = self.invoke("rsf_causal_bitmask_forward_stack", x, mask, *args)
            z, = self.invoke("rsf_causal_bitmask_inverse_stack", y, mask, *args)
            self.close(z, x, 0.005)
            if mask[2][1]:
                self.close(y, strict)
            else:
                self.assertNotEqual(y, strict)
        self.invoke("rsf_causal_bitmask_forward_stack", x, [[0, 1, 0], [0]*3, [0]*3],
                    *args, rejected=True)

    def test_active_tokens_and_gradients(self):
        x = [[[1, 2], [3, 4]]]
        t = [[[0, 0], [0, 0]]]
        weights = [[[0, 0]]]
        params = (weights, weights, -5, 5, False, 1, 2, 1)
        y, = self.invoke("rsf_stack_forward", x, *params)
        for mean, factor in [(True, 1), (False, 2)]:
            s, tr, dx, loss, recon, ld = self.invoke(
                "rsf_stack_backward_gradients_fused", y, t, x, [1], weights, weights,
                mean, 1, -5, 5, 0.5, 0.5, -0.25, False, 1, 2, 1)
            self.close(loss, 1.25*factor, 0.005)
            self.assertLess(recon, 1e-5)
            self.close(ld, 0)
            self.close(s, [[[factor, factor*0.5]]], 0.005)
            self.close(tr, [[[factor, factor]]], 0.005)
            self.close(dx, [[[factor*0.5, factor], [0, 0]]], 0.005)
        for length in [-1, 0]:
            result = self.invoke("rsf_stack_backward_gradients_fused", y, t, x, [length],
                                 weights, weights, True, 1, -5, 5, 1, 1, 0, False, 1, 2, 1)
            self.close(result, [weights, weights, t, 0, 0, 0])

    def test_sub_half_delta_survives_embedding_reduction(self):
        scale = 2 ** -27
        w = [[[0, 0]]]
        x = [[[1, 0], [1, 0], [1, 0]]]
        y = [[[1, 1], [1, 1], [1, 1]]]
        target = [[[0, 0], [0, 0], [0, 0]]]
        _, _, delta, _, _, _ = self.invoke(
            "rsf_stack_backward_gradients_fused", y, target, x, [2], w, w,
            True, 1, -5, 5, 0, scale, 0, False, 1, 2, 1)
        expected = scale / math.sqrt(2)
        self.close(delta, [[[expected, 0], [expected, 0], [0, 0]]], 1e-13)
        gradient, = self.invoke("embedding_backward_padded", [1, 1, 0], [2],
                                [0, 1, 2], delta, [[0, 0], [0, 0]])
        self.close(gradient, [[0, 0], [2 * expected, 0]], 1e-13)

    def test_saturated_residual(self):
        w = [[[0, 0]]]
        result = self.invoke("rsf_stack_backward_gradients_fused", [[[200, -200]]], [[[0, 0]]],
                             [[[1, 1]]], [1], w, w, True, 1, 0, 0, 0, 1, 1, False, 1, 2, 1)
        self.close(result[:4], [w, [[[-100 * math.sqrt(2), -100 * math.sqrt(2)]]], [[[0, -100 * math.sqrt(2)]]], 30000])

    def test_embedding_geometry(self):
        independent = self.invoke("embedding_geometry", [[1, 0], [0, 1]])
        collapsed = self.invoke("embedding_geometry", [[1, 0], [1, 0]])
        self.close(independent, [1, 1, 1, 0, 2, 0.25, math.sqrt(0.5)])
        self.close(collapsed, [1, 1, 1, 1, 1, 0, 1])
        self.close(self.invoke("embedding_geometry", [[0, 0]]), [0] * 7)

    def test_reduction_consistency(self):
        target = [[[0.5, -1], [1, -0.5]]]
        x = [[[1, 2], [2, 1]]]
        ws = [[[0.125, -0.125]], [[0.25, 0]]]
        wt = [[[0, 0.125]], [[0.25, 0]]]
        for name in ("rsf_train_prediction", "rsf_train_causal", "rsf_stack_midpoint_fused"):
            def run(mean):
                args = [-5, 5, 0.25, True, mean, 1] if name == "rsf_stack_midpoint_fused" else [
                    mean, 1, -5, 5, 0, 1, 0.25, True]
                return self.invoke(name, target, x, [2], ws, wt, *args, 1, 2, 1)
            mean, total = run(True), run(False)
            def multiply(value, factor):
                if isinstance(value, list):
                    return [multiply(v, factor) for v in value]
                return value * factor
            for i, value in enumerate(mean):
                scale = 2 if i == 5 or (i == 4 and name == "rsf_stack_midpoint_fused") else 4
                expected = multiply(value, scale)
                if name == "rsf_train_causal" and i < 2:
                    for layer in expected:
                        for row in layer:
                            row[2:] = [x * 4 for x in row[2:]]
                self.close(expected, total[i], 0.0001)

    def test_prediction_finite_differences(self):
        ws = [[[0.125, -0.125]], [[0.25, 0]]]
        wt = [[[0, 0.125]], [[0.25, 0]]]
        x = [[[1, 2], [2, 1]]]
        target = [[[0.5, -1], [1, -0.5]]]
        def evaluate():
            return self.invoke("rsf_train_prediction", target, x, [2], ws, wt,
                               True, 1, -5, 5, 0.2, 0.8, 0.25, True, 1, 2, 1)
        gs, gt, delta, loss, reverse, volume = evaluate()
        self.assertGreater(loss, 0)
        self.assertGreater(reverse, 0)
        self.assertTrue(math.isfinite(volume))
        step = 1/512
        for weights, grad in [(ws, gs), (wt, gt), (x, delta)]:
            for layer in range(len(weights)):
                for row in range(len(weights[layer])):
                    for i in range(2):
                        old = weights[layer][row][i]
                        weights[layer][row][i] = old + step
                        hi = evaluate()[3]
                        weights[layer][row][i] = old - step
                        lo = evaluate()[3]
                        weights[layer][row][i] = old
                        self.close(grad[layer][row][i], (hi-lo)/(2*step), 0.001)

    def test_causal_finite_differences(self):
        ws = [[[0.125, -0.125]], [[0.25, 0]]]
        wt = [[[0, 0.125]], [[0.25, 0]]]
        x = [[[1, 2], [2, 1]]]
        target = [[[0.5, -1], [1, -0.5]]]
        def evaluate():
            return self.invoke("rsf_train_causal", target, x, [2], ws, wt,
                               True, 1, -5, 5, 0, 1, 0.25, True, 1, 2, 1)
        gs, gt, delta, loss, reverse, volume = evaluate()
        self.assertGreater(loss, 0)
        self.assertLess(reverse, 1e-9)
        self.assertTrue(math.isfinite(volume))
        step = 1/512
        for weights, grad in [(ws, gs), (wt, gt), (x, delta)]:
            for layer in range(len(weights)):
                for row in range(len(weights[layer])):
                    for i in range(2):
                        old = weights[layer][row][i]
                        weights[layer][row][i] = old + step
                        hi = evaluate()[3]
                        weights[layer][row][i] = old - step
                        lo = evaluate()[3]
                        weights[layer][row][i] = old
                        self.close(grad[layer][row][i], (hi-lo)/(2*step), 0.001)

    def test_radix_one_and_clipping_boundary(self):
        w = [[[0, 0]]]
        result, = self.invoke("rsf_stack_forward", [[[1, 2]]], w, w, -5, 5, True, 1, 2, 1)
        self.close(result, [[[1, -2]]], 0.001)
        for lo, hi in [(0, 1), (-1, 0)]:
            grad = self.invoke("rsf_train_prediction", [[[1, 2]]], [[[2, 1]]], [1],
                               w, w, True, 1, lo, hi, 0.3, 1, 0.25, True, 1, 2, 1)
            self.close(grad[0], w)

    def test_midpoint_finite_differences(self):
        ws = [[[0.125, 0]], [[0.25, 0]]]
        wt = [[[0, 0]], [[0, 0]]]
        def evaluate():
            return self.invoke("rsf_stack_midpoint_fused", [[[1, 2]]], [[[2, 1]]], [1], ws, wt,
                               -5, 5, 0.25, False, True, 1, 1, 2, 1)
        def objective():
            _, _, _, collision, left, right = evaluate()
            return collision + 0.25*((left+right)/2)**2
        gs, gt, _, _, left, right = evaluate()
        self.close(left, 0.25)
        self.close(right, 0.25/math.sqrt(2))
        step = 1/256
        for weights, grad in [(ws, gs), (wt, gt)]:
            for layer in range(2):
                for i in range(2):
                    weights[layer][0][i] += step
                    hi = objective()
                    weights[layer][0][i] -= 2*step
                    lo = objective()
                    weights[layer][0][i] += step
                    self.close(grad[layer][0][i], (hi-lo)/(2*step), 0.001)


if __name__ == "__main__":
    unittest.main()
