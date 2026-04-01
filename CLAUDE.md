# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**ops-nn** is Huawei's CANN (Compute Architecture for Neural Networks) high-level neural network operator library. It implements operators for Ascend AI accelerators (Atlas A2/A3, Ascend 950) using C++17 and AscendC for kernel implementation.

## Build Commands

The primary entry point is `build.sh`. Run `bash build.sh --help` or `bash build.sh --<subcommand> --help` for full options.

**Build a deployable operator package:**
```bash
bash build.sh --pkg --soc=ascend910b --ops=<op_name> -j8
# Multiple ops/socs:
bash build.sh --pkg --soc=ascend910b,ascend910_93 --ops=transpose_batch_mat_mul,fatrelu_mul
# Debug build:
bash build.sh --pkg --soc=ascend910b --ops=<op_name> --build-type=Debug
# Experimental operators:
bash build.sh --pkg --experimental --soc=ascend910b --ops=<op_name>
```

**Build individual components:**
```bash
bash build.sh --ophost       # Host-side library only
bash build.sh --opgraph      # Graph mode library only
bash build.sh --opapi        # ACLnn API library only
bash build.sh --opkernel --soc=ascend910b --ops=<op_name>   # Binary kernel only
```

**Run an operator example:**
```bash
bash build.sh --run_example <op_name> eager
bash build.sh --run_example <op_name> graph
bash build.sh --run_example <op_name> eager cust --vendor_name=custom
```

**Scaffold a new operator directory:**
```bash
bash build.sh --genop=<op_class>/<op_name>
bash build.sh --genop_aicpu=<op_class>/<op_name>
```

**Clean:**
```bash
bash build.sh --make_clean        # Clean build artifacts
bash build.sh --make_clean_all    # Clean all artifacts including generated files
```

Supported SoC values: `ascend310b`, `ascend310p`, `ascend910b`, `ascend910_93`, `ascend950`, `ascend910`, `kirinx90`, `kirin9030`, `mc62cm12a`

## Testing

```bash
bash build.sh -u                  # Build and run all unit tests
bash build.sh -u --ophost         # Host-side UT only
bash build.sh -u --opkernel       # Kernel UT only
bash build.sh -u --opgraph        # Graph UT only
bash build.sh -u --opapi          # API UT only
bash build.sh -u --noexec         # Compile UT without executing
```

Tests use Google Test (GTest). Test source files follow the pattern `tests/ut/**/test_<op_name>.cpp`.

**Python test dependencies:**
```bash
pip install -r requirements.txt
```

## Code Architecture

### Operator Directory Structure

Each operator follows this layout:
```
<op_class>/<op_name>/
├── op_host/                  # Host-side code (CPU, runs before kernel launch)
│   ├── <op_name>_def.cpp     # Operator registration and metadata
│   ├── <op_name>_tiling.cpp  # Tiling strategy (how to partition data across cores)
│   ├── <op_name>_infershape.cpp
│   ├── config/<soc>/         # Binary compilation config per SoC
│   └── op_api/               # ACLnn API implementation (user-facing C API)
├── op_kernel/                # Device-side code (AscendC, runs on NPU cores)
│   ├── <op_name>.cpp         # Kernel implementation
│   ├── <op_name>.h
│   └── <op_name>_tiling_data.h   # Shared tiling data struct (host↔kernel boundary)
├── op_graph/                 # Graph mode support (fusion passes, proto definitions)
├── examples/                 # Invocation examples (aclnn and graph mode)
├── tests/ut/                 # GTest unit tests per component
├── CMakeLists.txt
└── README.md
```

The reference implementation to understand is `examples/add_example/`.

### Operator Categories

| Directory | Domain |
|-----------|--------|
| `activation/` | ~50 activation functions (GELU, ReLU, etc.) |
| `matmul/` | ~25 matrix multiply variants (quantized, fused, batch) |
| `conv/` | ~13 convolution operators (2D, 3D, transposed, deformable) |
| `norm/` | Normalization operators |
| `loss/` | Loss function operators |
| `index/` | Index/scatter/gather operations |
| `pooling/` | Pooling operations |
| `rnn/` | RNN operators |
| `quant/` | Quantization operators |
| `vfusion/` | Operator fusion |
| `experimental/` | Community-contributed operators (organized by the same categories) |

### Common Infrastructure

- `common/inc/` — Public headers shared across all operators
- `common/src/` — Shared source code
- `common/stub/` — Framework stubs used in UT to avoid hardware dependencies
- `cmake/` — CMake modules: `opbuild.cmake` (core build logic), `ut.cmake` (test config), `func.cmake` (utilities), `gen_ops_info.cmake` (operator registration)
- `scripts/` — Build tooling, operator code generation (`scripts/opgen/`), packaging

### Key Concepts

**Tiling:** The host-side `_tiling.cpp` computes how to split tensors across NPU cores. The result is a `TilingData` struct (defined in `op_kernel/<op>_tiling_data.h`) passed to the kernel at launch.

**Two execution modes:**
- **Eager (aclnn):** Direct C API call via `op_host/op_api/`. User calls `aclnnOpName(...)`.
- **Graph:** Operator registered in a compute graph, dispatched through CANN's graph engine.

**AICPU vs AICore:** Most ops target AICore (AscendC vector/matrix units). AICPU variants (`op_kernel_aicpu/`) run on embedded CPU cores for ops not suited to the NPU pipeline.

## Contributing New Operators

New operators should go under `experimental/<op_class>/<op_name>/`. Minimum required files:
- `<op_name>.cpp` — Kernel implementation
- `tests/test_<op_name>.py` — Test file
- `CMakeLists.txt`
- `README.md`

CI is triggered by commenting `compile` on a PR. It checks compilation, static analysis, UT, and smoke tests.
