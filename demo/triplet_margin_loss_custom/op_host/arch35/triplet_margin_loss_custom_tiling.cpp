/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file triplet_margin_loss_custom_tiling.cpp
 * \brief
 */

#include <cstring>
#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/triplet_margin_loss_custom_tiling_data.h"
#include "../../op_kernel/arch35/triplet_margin_loss_custom_tiling_key.h"

namespace optiling {

struct TripletMarginLossCustomCompileInfo {};

const uint32_t BLOCK_DIM = 16;

static ge::graphStatus TripletMarginLossCustomTilingFunc(gert::TilingContext* context)
{
    // 获取 anchor 的 shape: [N, D]
    const gert::StorageShape* anchorShape = context->GetInputShape(0);
    uint32_t N = static_cast<uint32_t>(anchorShape->GetStorageShape().GetDim(0));
    uint32_t D = static_cast<uint32_t>(anchorShape->GetStorageShape().GetDim(1));

    context->SetBlockDim(BLOCK_DIM);

    // 获取属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    // attr 0: margin (float)
    float margin = *(attrs->GetAttrPointer<float>(0));
    // attr 1: p (float) - 不使用，仅支持 p=2
    // attr 2: swap_flag (int)
    int64_t swapFlagAttr = *(attrs->GetAttrPointer<int64_t>(2));
    // attr 3: reduction_mode (int): 0=mean, 1=sum
    int64_t reductionModeAttr = *(attrs->GetAttrPointer<int64_t>(3));

    uint32_t reductionMode = static_cast<uint32_t>(reductionModeAttr);
    uint32_t swapFlag = static_cast<uint32_t>(swapFlagAttr);
    uint32_t rowsPerCore = N / BLOCK_DIM;

    TripletMarginLossCustomTilingData* tiling = context->GetTilingData<TripletMarginLossCustomTilingData>();
    tiling->usedCoreNum = BLOCK_DIM;
    tiling->N = N;
    tiling->D = D;
    tiling->rowsPerCore = rowsPerCore;
    tiling->margin = margin;
    tiling->swapFlag = swapFlag;
    tiling->reductionMode = reductionMode;

    // 设置 TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);

    // workspace: sysWorkspaceSize + BLOCK_DIM * sizeof(float) 用于核间通信
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = sysWorkspaceSize + BLOCK_DIM * sizeof(float);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTripletMarginLossCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(TripletMarginLossCustom).Tiling(TripletMarginLossCustomTilingFunc).TilingParse<TripletMarginLossCustomCompileInfo>(TilingParseForTripletMarginLossCustom);
} // namespace optiling
