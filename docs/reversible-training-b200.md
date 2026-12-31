# Reversible triple-signal training on B200

The wide CUDA kernels implement the prediction, inverse reconstruction and log-determinant gradients from `main.fut`. They keep layer state on chip and reconstruct it during the backward pass. The Futhark trainer still runs the SFD updates and applies global clipping. Set `JAIDE_TRIPLE_WIDE=1` when invoking `scripts/modal_status_bench.py` to enable the specialized path for the supported 32,768-dimensional configuration.

## Throughput on SmolTalk

The model used 24 RSF layers, a 30,720-entry vocabulary, a sequence cap of 512, reconstruction weight 0.3 and log-determinant weight 0.01. The denominator for each measurement was wall time across steps 4–18. Token counts exclude padding.

| Batch | Active tokens counted | Tokens/s | GPU memory in MiB |
| ---: | ---: | ---: | ---: |
| 4 | 18,375 | 17,532 | 39,136 |
| 32 | 173,807 | 48,567 | 46,816 |
| 64 | 340,807 | 50,232 | 54,600 |
| 96 | 518,540 | 57,195 | 65,864 |
| 128 | 691,874 | 58,255 | 66,760 |

The batch 4 and 32 trials used a spectral normalization interval of 10. The larger trials used the original run's interval of 100. The original Futhark kernel reached 2,038 tokens/s over its last ten logged steps with batch 4. Each throughput run ended after its short measurement window.

- [Batch 4 and 32 logs](https://modal.com/apps/kollarsandor04/main/ap-SNdgY2XyGkydc9u4KefOuN)
- [Batch 64, 96 and 128 logs](https://modal.com/apps/kollarsandor04/main/ap-fN0j2I9lpA9ICzMcxWqeK3)
- [Original Futhark run](https://modal.com/apps/kollarsandor04/main/ap-YpbTm6qWrzZo79KUVjsxp2)

## Embedding SFD and kernel variants

Generating the FP16 embedding weights in the same Futhark kernel as the FP32 SFD update brought batch 128 to 59,081 tokens/s over the same 691,874 active tokens. The revised OFTB kernel reached about 103,800 tokens/s in an isolated kernel trial. Its relative gradient error against the Futhark reference was at most 1.23e-6 in the parity test. Combining both changes measured 54,243 tokens/s over the training window. Median step time was 768 ms, compared with 777 ms for the SFD-only change. The isolated kernel speed does not describe full training throughput.

- [Combined Futhark embedding update](https://modal.com/apps/kollarsandor04/main/ap-IkvaY6QdmrQcZ3xPA5rGv1)
- [Combined end-to-end measurement](https://modal.com/apps/kollarsandor04/main/ap-QrbdP4VYS7yrayJhIJgKXp)

On a single B200, an A/B/A comparison used 1,247,290 active positions per run over steps 6–32. Both binaries used the fused Futhark SFD update. The original CUDA kernel runs reached 60,016 and 59,406 tokens/s. The revised CUDA kernel reached 60,811 tokens/s. [A/B/A logs](https://modal.com/apps/kollarsandor04/main/ap-UqecDsWP5culV3tGZw8cKz)

The same-device comparison of the portable and native SM100 builds reached 62,075 and 73,434 tokens/s respectively, using 1,247,290 active positions in each run. Both used the same revised CUDA OFTB kernel and fused Futhark SFD update. GPU memory was 66,760 MiB with either build. The Modal launcher defaults to SM100 on B200 and includes this setting in the binary cache fingerprint. The 150,000 tokens/s target remains open. [Portable and native logs](https://modal.com/apps/kollarsandor04/main/ap-JrEtXsLZbRX7lFOOVHUt7h)
