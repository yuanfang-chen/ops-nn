# ReluV3 测试说明

交付与目录约定见仓库 `docs/zh/develop/aicore_develop_guide.md`。

## Host UT（Infershape / Tiling）

```bash
bash build.sh -u --ophost --ops=relu_v3 --experimental --soc=ascend910b
```

## Kernel UT（ICPU，`DTYPE_X=float`）

当前工程 `AddOpTestCase` 对同一算子仅一种 kernel 编译选项；FP16/BF16/INT8 等 dtype 在 **Host Tiling UT** 中覆盖，Device 侧仅保留 **float** ICPU 用例（含双核分块与 tail tile）。

```bash
bash build.sh -u --opkernel --ops=relu_v3 --experimental --soc=ascend910b
```

## aclnn 示例

```bash
bash build.sh --run_example relu_v3 eager --experimental --soc=ascend910b
```

具体参数以 `bash build.sh --run_example --help` 为准。