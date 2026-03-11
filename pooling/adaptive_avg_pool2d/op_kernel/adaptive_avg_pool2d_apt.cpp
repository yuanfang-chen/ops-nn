/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool_v2_grad.cpp
 * \brief
 */
#include "arch35/adaptive_avg_pool2d_small_kernel.h"
#include "pooling/adaptive_pool2d_common/op_kernel/arch35/adaptive_pool2d_tiling_struct.h"

using namespace AscendC;
using namespace AdaptivePool2DTiling;

template <uint32_t TEMPLATE_MODE, uint32_t DYTPE_MODE, uint32_t FORMAT_MODE>
__global__ __aicore__ void avg_pool_v2_grad(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AdaptivePool2dTilingData);
    if constexpr (TEMPLATE_MODE == TPL_MODE_0) {
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 0", AdaptivePool2dSmallKernelTilingData);
        GET_TILING_DATA_WITH_STRUCT(AdaptivePool2dSmallKernelTilingData, tilingData, tiling);
        AdaptivePool2dSmallKernelNamespace::AdaptivePool2dSmallKernel<DTYPE_X> op(&tilingData, &pipe);
        op.Init(x, y);
        op.Process();
    }
}