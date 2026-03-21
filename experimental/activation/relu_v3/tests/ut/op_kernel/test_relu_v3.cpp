/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * DTYPE_X=float ICPU UT（单 tile / 双核分块 / 单核 tail）。勿用 GET_TPL_TILING_KEY。
 * 算子验证流程见 docs/zh/develop/aicore_develop_guide.md。
 */
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../op_kernel/relu_v3.cpp"
#include "../../../op_kernel/relu_v3_tiling_data.h"
#include "test_relu_v3_icpu_common.h"

using namespace std;

class relu_v3_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "relu_v3_kernel_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "relu_v3_kernel_test TearDown" << endl;
    }
};

TEST_F(relu_v3_kernel_test, sch_mode_0_no_compute)
{
#ifdef __CCE_KT_TEST__
    const size_t n = 8;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = 0;
    tilingData->blockLen = 256;
    tilingData->blockNum = 1;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_0>(gx, gy, gmask, ws, gt);
    };

    std::memset(y, 0x5A, yBytes);
    std::memset(mask, 0xA5, maskBytes);

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    for (size_t i = 0; i < yBytes; ++i) {
        EXPECT_EQ(y[i], static_cast<uint8_t>(0x5A)) << "y byte i=" << i;
    }
    for (size_t i = 0; i < maskBytes; ++i) {
        EXPECT_EQ(mask[i], static_cast<uint8_t>(0xA5)) << "mask byte i=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
#else
    GTEST_SKIP() << "ICPU UT only built with __CCE_KT_TEST__";
#endif
}

TEST_F(relu_v3_kernel_test, sch_mode_1_single_tile_relu_and_mask)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 256;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = (i % 3 == 0) ? (-1.0f * static_cast<float>(i)) : (0.5f * static_cast<float>(i));
    }

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));

    std::memcpy(x, xHost.data(), xBytes);

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = static_cast<int64_t>(n);
    tilingData->blockLen = static_cast<int64_t>(n);
    tilingData->totalBlocks = 1;
    tilingData->blockNum = 1;
    tilingData->loopCount = 1;
    tilingData->bigCoreCount = 0;
    tilingData->tailElementCount = static_cast<int64_t>(n);
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        float want = std::fmax(xHost[i], 0.0f);
        EXPECT_FLOAT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = xHost[i] > 0.0f;
        EXPECT_EQ(ReluV3Uint1MaskBit(mask, i), wantMask) << "mask i=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
#else
    GTEST_SKIP() << "ICPU UT only built with __CCE_KT_TEST__";
#endif
}

TEST_F(relu_v3_kernel_test, sch_mode_1_two_cores_512_elements)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 512;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = (i % 5 == 0) ? (-2.0f) : (0.25f * static_cast<float>(i));
    }

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));

    std::memcpy(x, xHost.data(), xBytes);

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = static_cast<int64_t>(n);
    tilingData->blockLen = 256;
    tilingData->totalBlocks = 2;
    tilingData->blockNum = 2;
    tilingData->loopCount = 1;
    tilingData->bigCoreCount = 0;
    tilingData->tailElementCount = 256;
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 2, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        float want = std::fmax(xHost[i], 0.0f);
        EXPECT_FLOAT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = xHost[i] > 0.0f;
        EXPECT_EQ(ReluV3Uint1MaskBit(mask, i), wantMask) << "mask i=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
#else
    GTEST_SKIP() << "ICPU UT only built with __CCE_KT_TEST__";
#endif
}

TEST_F(relu_v3_kernel_test, sch_mode_1_single_core_two_tiles_with_tail)
{
#ifdef __CCE_KT_TEST__
    const uint32_t n = 320;
    const size_t xBytes = n * sizeof(float);
    const size_t yBytes = n * sizeof(float);
    const size_t maskBytes = (n + 7) / 8;
    const size_t tilingSize = sizeof(ReluV3TilingData);

    vector<float> xHost(n);
    for (uint32_t i = 0; i < n; ++i) {
        xHost[i] = (i % 7 == 0) ? (-3.0f) : (0.1f * static_cast<float>(i));
    }

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* mask = static_cast<uint8_t*>(AscendC::GmAlloc(maskBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(1024U * 1024U * 16U));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingSize));

    std::memcpy(x, xHost.data(), xBytes);

    auto* tilingData = reinterpret_cast<ReluV3TilingData*>(tilingBuf);
    tilingData->totalLength = static_cast<int64_t>(n);
    tilingData->blockLen = 256;
    tilingData->totalBlocks = 2;
    tilingData->blockNum = 1;
    tilingData->loopCount = 2;
    tilingData->bigCoreCount = 0;
    tilingData->tailElementCount = 64;
    tilingData->tmpBufMode = 0;

    auto kernel = [](GM_ADDR gx, GM_ADDR gy, GM_ADDR gmask, GM_ADDR ws, GM_ADDR gt) {
        relu_v3<ELEMENTWISE_TPL_SCH_MODE_1>(gx, gy, gmask, ws, gt);
    };

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(ELEMENTWISE_TPL_SCH_MODE_1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, y, mask, workspace, tilingBuf);

    vector<float> yHost(n);
    std::memcpy(yHost.data(), y, yBytes);

    for (uint32_t i = 0; i < n; ++i) {
        float want = std::fmax(xHost[i], 0.0f);
        EXPECT_FLOAT_EQ(yHost[i], want) << "i=" << i;
        const bool wantMask = xHost[i] > 0.0f;
        EXPECT_EQ(ReluV3Uint1MaskBit(mask, i), wantMask) << "mask i=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
#else
    GTEST_SKIP() << "ICPU UT only built with __CCE_KT_TEST__";
#endif
}
