# Verifying goai across the library

A CPU optimization can return the right logits while breaking a strided tensor, a saved optimizer state or a backward pass. Exercise the public operation and its downstream use, compare the actual outputs with an independent oracle, and confirm the intended backend ran. The compact replay below checks 32 named cases from 16 packages and fails if a required case is missing or skipped. The full short suite exercises additional shapes, models and error paths. [Replay manifest](../scripts/check-library-contracts.py)

## What to compare

| Contract | Useful independent comparison or invariant | Existing goai checks |
| --- | --- | --- |
| Tensor views and arithmetic | Verify shape, dtype, element offsets, storage sharing and exact integer results. Run a contiguous copy and a strided view through the same operation. Include singleton axes and nonzero offsets. | [View semantics](../tensor/view_test.go), [reference value generator](../testdata/gen.py) |
| Linear algebra | Check reconstruction, orthogonality and residual norm on well-conditioned and nearly singular inputs. Eigenvectors can differ by sign and degenerate subspaces admit multiple bases. | [SVD reconstruction](../linalg/svd_test.go) |
| Primitive kernels and acceleration | Supply identical inputs, layout, dtype and attributes to the backend under test and the reference. Include an independent framework fixture for complex operators. Check one-row, exact-tile, odd-tail and masked shapes. | [F64 and F32 attention backward](../backend/cpu/mha_backward_parity_test.go), [PyTorch grid sampling](../ops/gridsample_test.go), [flash attention with deliberately different schedules](../backend/ref/flashattn_exact_test.go) |
| Gradients | Use smooth f64 inputs and central differences for small shapes. Also send a nonuniform cotangent through the tape. A sum of outputs can hide swapped Jacobian rows. | [GradCheck](../autograd/gradcheckapi.go), [bad-VJP control](../autograd/gradcheckapi_test.go), [explicit-cotangent PyTorch parity and finite differences](../autograd/backwardgrad_test.go) |
| Storage and quantization | Load files written by another implementation, compare names, shapes, dtype and payload, and check row projections against independently dequantized weights. Run the existing fuzz seeds in the ordinary suite. A loader and writer can share the same bug in a round trip. | [Python safetensors fixtures](../format/safetensors/safetensors_test.go), [PyTorch checkpoints](../format/pytorch/pytorch_test.go), [NumPy fixtures](../format/npy/npy_test.go), [GGUF Q3_K decode](../format/gguf/q3k_test.go) |
| Training and resumption | Compare forward loss, every parameter gradient, individual optimizer steps and restart from a checkpoint. Use changing gradients to expose loss of state on resume. Include a negative control that omits state. | [Optimizer trajectories](../nn/optim_test.go), [checkpoint continuation and negative control](../nn/optim_state_test.go), [ViT loss and every parameter gradient](../vision/vit_loss_grad_test.go) |
| Model and task behavior | Match inputs and preprocessing before comparing outputs. Use model-specific targets such as image logits, log-mel features, predictions, transition returns or token logits. Compare intermediate values when aggregate outputs match. | [Vision transformer versus PyTorch](../vision/vit_parity_test.go), [Whisper log-mel](../audio/mel_test.go), [GBM versus scikit-learn](../classic/gbm_test.go), [RL returns](../rl/gae_test.go) |

Floating-point comparisons need a contract per operation. Check shape and dtype first, then expected nonfinite positions and signs. For toleranced operations compare every finite value using both an absolute and a relative bound. Record the worst error and its coordinate. Use exact bits where the API or optimized kernel promises the same reduction order. A scalar cosine score alone can hide a wrong element. ONNX uses operator cases alongside model cases. NumPy's `assert_allclose` documents the absolute and relative comparison and its NaN policy. [ONNX backend test design](https://github.com/onnx/onnx/blob/main/docs/OnnxBackendTest.md) · [NumPy numerical assertions](https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html)

For a differentiable function `f`, compare `u·(f(x+h·v)−f(x−h·v))/(2h)` with `v·VJP(f,x,u)`. Fixed, independently chosen directions keep large checks affordable. Small f64 fixtures can check each coordinate. Choose inputs away from ReLU kinks, ties or other nondifferentiable points when testing classical derivatives. A separate explicit test should cover the specified convention at those points. [PyTorch gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html) · [JAX directional gradient checks](https://docs.jax.dev/en/latest/_autosummary/jax.test_util.check_grads.html)

GoAI's public tape runs its backward computation on a non-recording context. `BackwardGrad` supplies an explicit cotangent for a first-order vector–Jacobian product. Generic double backward would require a differentiable backward graph. Higher-order verification, where a model provides such a derivative, can compare its Hessian-vector product against central differences of independently recomputed first gradients. The current compact suite covers first-order AD. [Tape implementation](../autograd/autograd.go) · [PyTorch higher-order checks](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)

## Run and interpret the checks

From the repository root, the default compact replay uses the native Go target and disables cgo. On an arm64 Mac with Rosetta installed, the second command cross-builds darwin/amd64 binaries and actually executes them under translation. This exercises a second ISA's compiled paths on one physical machine. Run the native command on physical x86-64 hosts to establish native behavior there.

```sh
python3 scripts/check-library-contracts.py --log /tmp/goai-native.jsonl
python3 scripts/check-library-contracts.py --rosetta --log /tmp/goai-amd64.jsonl
CGO_ENABLED=0 go test -json -short -count=1 ./... > /tmp/goai-library.jsonl
```

The compact JSON summary includes the source commit, target, required case count, missing or skipped required cases and Go's exit code. The underlying JSONL retains subtests, package results and diagnostics. Accelerator paths require a separate native execution on the relevant device. A CUDA compile/link job checks the binary build. To establish a CUDA numerical result, the specific test must run a device kernel and compare its output. GoAI already runs explicit strict backward tests and backend-specific jobs in CI. [CI matrix](../.github/workflows/ci.yml) · [Tagged corpus verification boundary](decisions/ADR-0029-tagged-test-corpus-verification-boundary.md)

The optional PyTorch replay regenerates four independent fixture sets in a temporary directory, checks tensor names, shapes, dtypes and values against the checked-in references, and reports exact byte matches. It requires Python with PyTorch and NumPy installed. The sole intentional NaN is the scalar mean loss when all cross-entropy targets are ignored.

```sh
python3 scripts/replay-library-oracles.py
```

## Recorded CPU campaign on M2 Pro

The whole-tree pure-Go campaign ran on Darwin arm64 at `6560e9bb9`, Go 1.27.5, with `GOMAXPROCS=8` and `-p 2`. Forty-three packages passed their tests. Thirty-two package entries had no tests to run. The event log contains 5,451 passing top-level tests, examples or fuzz seed targets and 2,748 passing subtests. It also contains 83 skipped test/subtest events. Those skips remain outside the coverage claim. The compact suite required all 32 named cases on both native arm64 and translated amd64, including a deliberately bad VJP that the checker must detect.

| Fresh fixture replay with PyTorch 2.12.1 and NumPy 2.5.1 | Arrays | Values | Byte-exact arrays |
| --- | ---: | ---: | ---: |
| Explicit-cotangent backward | 5 | 76 | 5 |
| Gradient hooks | 4 | 70 | 4 |
| Grid sampling | 12 | 1,478 | 12 |
| Cross-entropy with ignored targets | 34 | 492 | 34 |

These figures distinguish independent reference generation, compact contract coverage and whole-suite outcomes. A performance result still needs a separate timing run on the intended hardware, dtype, batch shape and checkpoint.

The [trained-checkpoint inference matrix](inference-correctness.md) applies independent full-logit, cache-shape, context and tokenizer checks to real GGUFs.
