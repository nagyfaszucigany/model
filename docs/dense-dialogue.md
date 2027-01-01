# JAIDE Dense dialogue

The dense dialogue path uses Zig 0.14.1 for MGT and causal SSI/Ranker context and CUDA 12.8 with cuBLAS on a single B200 for training and scoring. Run commands from a Linux x86-64 checkout with an authenticated Modal CLI. The reference environment used Python 3.12 and Modal 1.7.1. Training, evaluation and question answering allocate paid compute.

## Ask a question

Build the encoder for the container CPU. Use the same Modal workspace that owns the volume. The following commands use the existing `dense-01` run and its vocabulary.

```sh
uv sync --extra evaluation
. .venv/bin/activate
zig build dialogue vocab-train -Dcpu=x86_64_v3 -Doptimize=ReleaseSafe
python -m modal run scripts/modal_dense.py
python -m modal run scripts/jaide_dense_chat.py --name dense-01 --question "What is the capital of France?" --temperature 0 --limit 96
```

The question goes through the same encoder as training. Each call starts a fresh single-turn prompt. The command accepts up to 3,000 question characters. The serving buffer holds 4,096 MGT positions including generated tokens. Temperature zero selects the highest logit. Positive temperatures use top-40 sampling with seed 42 by default. Decoding ends on EOS or a length limit. The generation path does not call an external language model or a fact lookup service.

The Modal volume `jaide-1b-fineweb-ssi` stores the data in `/dense-dialogue`. The volume name predates this corpus. The `JAIDED01` checkpoint contains an FP32 master vector, first moments and second moments. The inference export `JAIDEB01` contains the exact BF16 weights used by the forward pass. Both formats use a 48-byte little-endian header with magic, width, layer count, vocabulary size, parameter count, step, cursor and epoch size. Use this branch's native decoder for both formats. The v11 Zig HTTP server uses a different checkpoint layout.

To download a completed export and its tokenizer, run

```sh
modal volume get jaide-1b-fineweb-ssi /dense-dialogue/dense-01/model.bf16 ./model.bf16
modal volume get jaide-1b-fineweb-ssi /dense-dialogue/mgt.vocab ./mgt.vocab
modal volume get jaide-1b-fineweb-ssi /dense-dialogue/tokens.hex ./tokens.hex
```

## Model and optimizer

Each of the 22 RSF layers maps an 8,192-dimensional state through two 4,096 by 4,096 affine transforms with biases. Channel groups select current or earlier positions at lags 1, 2, 4 and a layer-dependent 8, 16, 32 or 64. Positions before the dialogue boundary are zeroed. The scaling branch uses an exponential of a bounded log scale. Translation depends on the updated half. An orthogonal pair rotation and normalized Walsh–Hadamard mixing follow each coupling. Each dialogue gets a new SSI index and ranker stream. The four input IDs select an embedding and hashed context features. They do not specify a four-token sequence limit.

| Component | Trainable parameters |
| --- | ---: |
| MGT input embeddings | 134,217,728 |
| Dense RSF scales and translations | 738,377,728 |
| Vocabulary projection | 134,217,728 |
| Total | 1,006,813,184 |

The model predicts the next token using a 16,384-entry vocabulary with three reserved outputs masked. Gradient weights are 0.35 on prompts and 1 on assistant positions including EOS. The log reports unweighted cross-entropy and separate assistant statistics. The published dense-01 and dense-chat-01 runs used BF16 matrix operands, FP32 accumulation, saved activations, global gradient clipping at 1, and bias-corrected first and diagonal second moments with decoupled weight decay.

## Reversible SFD training

Build with Zig 0.14.1 and Futhark 0.30.1 on PATH. The Modal build links their outputs with CUDA 12.8. The training binary retains one RSF state and reuses layer scratch during inversion. Activation storage is independent of layer count at fixed batch and width. Weights, gradients, Fisher statistics, vocabulary logits and workspace still consume memory. BF16 reconstruction is approximate.

The CUDA reduction sends 8,192 partial norms to Zig Tensor.normL2 for global clipping. Futhark CUDA updates adjacent pairs within each dense matrix row and within each bias vector using the shared 2 by 2 SFD Fisher inverse. The block learning rate is scaled by eight times the square root of damping. Embeddings and the output projection use diagonal updates. Matrix products use BF16 cuBLAS. The new JAIDES01 checkpoint adds 369,188,864 FP32 cross terms. JAIDED01 initialization starts with zero cross terms. BF16 exports retain JAIDEB01. Resuming a run uses its recorded executable and batch capacity.

Run these checks in the original Modal workspace after building the executable. The first uses the dense-01 checkpoint and compares gradients against a test-only implementation retaining all layers. FP8 is experimental and confined to this comparison. The second runs the new and original trainers on the same prefix of train.bin with a 16,384-position cap. It interrupts the new run after step 50, checks the checkpoint, resumes, evaluates both runs and verifies the two published BF16 exports against their stored predictions. Temporary checkpoints stay inside the container.

```sh
zig build test-dense-tensor -Doptimize=ReleaseSafe
zig build test-futhark-numerics
python -m modal run scripts/modal_reversible_test.py
python -m modal run scripts/modal_dense_smoke.py
```

### Reversible gradient check

With the dense-01 weights on three SmolTalk batches, the BF16 full-gradient relative L2 errors were 0.2381%, 0.2453% and 0.2792%. Minimum gradient cosine similarity was 0.9999964. Reconstructed input errors ranged from 1.05% to 1.06%. The experimental FP8 path gave 2.89–3.29% gradient error. At 16,384 positions, the isolated comparison allocated 50.55 GB with saved states and 21.82 GB with reconstruction. These allocation figures exclude the new SFD cross terms and Futhark temporaries.

### Short B200 comparison

Both 1,006,813,184-parameter runs started from seed 42 and used 2,475 dialogues (1,048,538 positions, 66 steps). The table shows throughput over steps 6–50, device memory sampled with nvidia-smi at step 50, and next-token scores over 309,947 held-out assistant positions after step 66. The reversible run resumed from step 50. Its first step took 15.72 seconds including startup. The original took 0.70 seconds.

| Executable | Positions/s | Device MiB | Assistant NLL | Top 1 | Top 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 5c1c2eae3420035b | 134,993 | 49,204 | 5.28147 | 28.6162% | 45.0064% |
| Reversible SFD 701b7977c274650e | 93,481 | 28,738 | 5.30355 | 27.8444% | 44.3515% |

The initial block scale of one times the square root of damping gave 22.9407% top 1. The factor of eight was selected after inspecting that result, so this split served as validation. Performance across a full run remains unmeasured. Both published BF16 exports reproduced all 415,140 stored predictions each.

## Train a new model

The first two commands below provision an empty dialogue directory once. Skip them on a volume with prepared data. The selection uses the first user and assistant turns from [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/tree/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa), drops system messages and deduplicates normalized questions with priority given to the official test split. Length filters keep 6–950 question characters and 2–2,200 answer characters. The shuffle seed is 351. The vocabulary uses up to 32 MiB of training records. Tokenization keeps questions and answers separate at the response boundary. Each training batch contains complete dialogues up to 16,384 positions.

```sh
python -m modal run scripts/jaide_dialogue_data.py::main
python -m modal run scripts/jaide_dialogue_data.py::tokenize
python -m modal run scripts/modal_dense.py
python -m modal run --detach scripts/modal_dense.py --run --name dense-02
```

The build produces a content-addressed SM100 executable. A new run trains from scratch for one pass, publishes snapshots every 3,000 steps and at the end, reloads the last checkpoint and evaluates the test split. To continue an interrupted run with a published snapshot, use `python -m modal run --detach scripts/modal_dense.py --resume --name dense-02`. A resume requires the saved executable and the original corpus. The final snapshot has no remaining positions.

## Reproduce the evaluation

Use an empty local output folder and the desired completed run. The scoring binary comes from the current checkout. The training binary remains recorded in the run's config. The command that uploads `benchmark.bin` is needed only on a fresh volume without that benchmark.

```sh
run=dense-01
vol=jaide-1b-fineweb-ssi
mkdir -p results
for f in test.jsonl test.bin tokens.hex mgt.vocab; do
  modal volume get "$vol" "/dense-dialogue/$f" "results/$f"
done
python -m modal run scripts/dialogue_baseline.py --output results/baseline.bin
python scripts/dialogue_bench.py prepare results
python -m modal run scripts/dialogue_overlap.py --folder results
modal volume put "$vol" results/benchmark.bin /dense-dialogue/benchmark.bin
python -m modal run scripts/modal_dense.py
python -m modal run scripts/jaide_dense_chat.py --test --name "$run" --limit 96 --output results/generations.json
for f in pred.bin evaluation/correct.pred evaluation/correct.pred.nll evaluation/alternate.pred evaluation/alternate.pred.nll; do
  modal volume get "$vol" "/dense-dialogue/$run/$f" "results/${f##*/}"
done
python scripts/dialogue_bench.py report results
```

* The primary SmolTalk measure is next-token accuracy on assistant positions with the preceding reference tokens supplied. Perplexity is the exponential of average negative log likelihood in nats. Report the tokenizer with either measure. The alphanumeric subset requires a decoded letter or digit and excludes special tokens.
* The frequency baselines count assistant targets from training only. The bigram baseline conditions on the immediately preceding token. Unseen continuations fall back to the global frequency ranking.
* The control sorts test questions by token length, swaps adjacent questions and checks that every answer target stays identical. The paired bootstrap resamples whole dialogues 5,000 times with seed 42.
* [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155) uses all 1,221 validation questions. Rank five candidate answer strings by mean token log likelihood excluding EOS. The secondary calibrated score subtracts each answer's mean log likelihood after a neutral question. Ties use the first candidate. This is a likelihood-based zero-shot test. It does not measure free-form answer accuracy.
* The overlap audit applies Unicode NFKC, case folding and whitespace normalization. A second SmolTalk score excludes exact training question or answer matches. A second CommonsenseQA score excludes every validation question found as a substring of any training question or answer. These checks do not detect paraphrases.
* The free-generation test records 14 fixed prompts with greedy decoding and sampling at temperature 0.75. It retains all generated token IDs, the unedited decoded text and the stopping reason. The consistency check compares prefix-only predictions with full-batch predictions at selected answer offsets.

## Hungarian and English adaptation

The optional `dense-chat-01` branch keeps the full `dense-01` snapshot intact. It loads the parent weights, step and moment estimates, resets the corpus cursor and makes one pass over new instructions at a peak learning rate of 0.000035. This is a separate research variant. Alpaca and No Robots carry non-commercial licensing terms. Review all source licenses before reuse.

The extra training set contains 24,332 Hungarian Alpaca pairs, 44,011 English Alpaca pairs, 4,047 No Robots pairs and 25,000 NQ Open pairs. The data tool excludes the fixed free-generation prompts and validation questions from CommonsenseQA as normalized substrings. It also removes exact normalized question matches against the original train and test splits and exact matches against the SmolTalk test answers. Four groups of 256 held-out questions are reserved before training. The adaptation decision followed inspection of the original free-generation examples. These examples therefore serve as regression checks.

Once the base evaluation above has produced `results/generations.json` and `results/csqa.parquet`, the preparation and training commands for a fresh variant are

```sh
python -m modal run scripts/dialogue_adapt.py::main --folder results
python -m modal run --detach scripts/dialogue_adapt.py::fit
```

For a completed variant, use the following commands to compare the additional held-out groups and run the same generation test. Use the existing `dense-chat-01` name with the question command above to try a custom prompt.

```sh
mkdir -p adapted
vol=jaide-1b-fineweb-ssi
modal volume get "$vol" /dense-dialogue/adapt-test.bin adapted/adapt-test.bin
for f in config.json before.pred before.pred.nll after.pred after.pred.nll; do
  modal volume get "$vol" "/dense-dialogue/dense-chat-01/$f" "adapted/$f"
done
python scripts/dialogue_transfer.py adapted
python -m modal run scripts/jaide_dense_chat.py --name dense-chat-01 --test --output adapted/generations.json
```

The exact-match column requires every greedy next-token prediction including EOS to match the reference on the supplied reference prefixes. This strict measure rejects equally valid paraphrases.

## Recorded measurements

[Full metrics, prompts, raw outputs and token IDs](dense-dialogue-results.json) cover both checkpoints. The 254,907,312-position SmolTalk pass took 1,963.75 seconds including local snapshots. Adapting the copy on another 10,703,767 positions took 88.78 seconds. All 415,140 held-out positions had identical top predictions in each checkpoint's training and BF16 export paths.

| Test | Dense-01 | Dense-Chat-01 |
| --- | ---: | ---: |
| SmolTalk assistant next-token accuracy | 62.94% | 60.54% |
| Hungarian Alpaca next-token accuracy | 7.75% | 47.90% |
| CommonsenseQA after overlap filtering | 262/1,149 | 279/1,149 |
| Exact answers on the additional held-out groups | 0/1,024 | 1/1,024 |

The model identified Paris in both decoding modes. It failed the Hungarian capital and elementary addition probes. Free-form responses remain unreliable.
