# Reversible dense training and graph feedback

This branch changes the 1,006,813,184 parameter CUDA trainer. Existing Dense-01 and Dense-Chat-01 weights remain unchanged. The runs below are short optimization benchmarks on disposable copies of Dense-Chat-01. They do not establish convergence or new accuracy scores.

## Training

The forward pass keeps the BF16 scale and translation projections. Backward propagation inverts the normalized Walsh–Hadamard transform and rotation, subtracts translation, divides by the positive scale and recomputes normalization and its adjoint. This removes the per-layer FP32 state, gate and scale activation tapes. The BF16 projection storage still grows linearly with depth. For a batch of B tokens of width D the full projection tape holds 33 × B × D BF16 values.

A detached lookup of the target token's vocabulary projection scaled by the square root of the width anchors the reverse branch. It passes through the inverse of layers 22 to 12. The auxiliary loss is 0.01 times the mean squared distance to the forward state after layer 11. The two derivatives have opposite signs. The inverse branch accumulates parameter gradients into the upper half on top of next-token cross entropy. Target states never enter the logits. The original question weight 0.35 and answer weight 1 apply to cross entropy. The collision term covers all positions. The logged loss is the unweighted language loss, with midpoint MSE logged separately.

The dense SFD adaptation groups consecutive scalar parameters in disjoint pairs, including embeddings, projections and biases. It tracks both diagonal entries and the off-diagonal entry of the moving gradient outer product. It applies the inverse damped 2×2 block to momentum with trace scaling and a common step bound for each pair. The estimate uses the clipped minibatch gradient. This is a block approximation to the Fisher matrix. The old diagonal RSF weight/bias layout does not apply to a 4,096 by 4,096 dense matrix.

JAIDED02 retains the 48-byte header and three FP32 vectors and appends N/2 FP32 off-diagonal values. A fresh process importing JAIDED01 initializes these values to zero. Both versions export JAIDEB01. Existing runs resume with the executable in their config. Start a new run to use the new algorithm.

## Reproduction

Use the environment, volume and Zig build described in [dense dialogue](dense-dialogue.md). The benchmark needs the existing dense-chat-01 full snapshot, BF16 export, evaluation predictions and tokenized SmolTalk files. The GPU commands use one paid B200 per invocation.

```sh
zig build dialogue test-crev -Dcpu=x86_64_v3 -Doptimize=ReleaseSafe
python -m modal run scripts/modal_dense.py::build
python -m modal run scripts/modal_dense.py::benchmark --steps 32
python -m modal run scripts/modal_dense.py::benchmark --steps 32 --sweep
```

Two warmup updates precede each timed interval. Each trial reloads the same parent and processes complete dialogues at a fixed learning rate of 0.00001. The timing includes gradient computation, clipping and weight updates. It excludes loading, inverse checks, evaluation and checkpoint I/O. The sweep changes the tokens per optimizer update. A larger batch is a throughput choice with an unmeasured effect on convergence.

| Batch cap | Collision | Timed tokens | Tokens/s | Device MiB |
| ---: | :---: | ---: | ---: | ---: |
| 8,192 | yes | 254,954 | 72,404 | 26,495 |
| 16,384 | yes | 515,254 | 77,125 | 33,087 |
| 32,768 | yes | 1,039,890 | 79,054 | 46,271 |
| 16,384 | no | 515,254 | 112,409 | 29,247 |

The earlier trainer sustained approximately 131k tokens/s at 16,384 with 49,218 MiB sampled. The new path trades speed for lower activation memory and a second objective. A dense BF16 pass through the RSF matrices and vocabulary head requires about 5.23 billion floating-point operations per training token before collision, elementwise kernels and optimizer work. Even the lower target of 2.5 million tokens/s would require over 13 PFLOP/s.

All 415,140 evaluation predictions matched the original BF16 file. Combined input and target reconstruction error was below 0.000013 RMS on each first batch. All three sweep trials saved and reopened a temporary D02 at step 16,519. The benchmark discards the temporary updates. To run a full new epoch separately use

```sh
python -m modal run --detach scripts/modal_dense.py::main --run --name dense-reversible-01 --batch-cap 32768
```

## Inference

```sh
python scripts/test_dense_feedback.py results/mgt.vocab
python -m modal run scripts/jaide_dense_chat.py --name dense-chat-01 --facts 'Water causes erosion.' --question 'What causes erosion?' --temperature 0
```

The test needs tokens.hex beside the original mgt.vocab. CREV extracts facts into a request-local NSIR graph. ESSO searches a graph copy. Matching relation weights and node phases adjust evidence in the original graph. Edges added by the search cannot introduce facts. The decoder biases the next-token logits toward retrieved cues. Generated entity tokens reactivate outgoing links up to three hops with decay. A single direct cue stops generation when the model emits its entire token sequence. This is assisted generation. Raw next-token evaluation bypasses graph assistance. Generated text is never persisted as verified knowledge. No graph state is shared across requests. The existing relation patterns primarily cover English.
