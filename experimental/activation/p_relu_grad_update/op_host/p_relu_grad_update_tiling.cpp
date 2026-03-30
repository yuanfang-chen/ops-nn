/*
*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file p_relu_grad_update_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "p_relu_grad_update/op_kernel/p_relu_grad_update_tiling_data.h"
#include "p_relu_grad_update/op_kernel/p_relu_grad_update_tiling_key.h"
#include "../op_kernel/p_relu_grad_update_tiling_data.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
const int64_t REMAIN_UB_SIZE = 8 * 1024; //为select预留UB空间
const int64_t DOUBLE_BUFFER = 2;
const int64_t INPUT_TENSOR_USED = 3 * DOUBLE_BUFFER;
const int64_t OUTPUT_TENSOR_USED = 2 * DOUBLE_BUFFER;
const int64_t COMPARE_MASK_TENSOR_USED = 1; //uint8类型
const int64_t NO_CAST_TEMP_TENSOR_USED = 2; //float32类型
const int64_t CAST_TEMP_TENSOR_EXTRA_USED = 3 + 1; //  3 for 3 inputes, 1 for all outputs, float32类型
const uint64_t FLOAT32_SIZE = 4;
const uint64_t FLOAT16_SIZE = 2;
const uint64_t UINT8_SIZE = 1;
const uint64_t BLOCK_SIZE = 256; //compare约束
const uint64_t ALIGN_GM_SIZE = 512; //GM搬运对齐约束

struct PReluGradUpdateCompileInfo {};

// tiling 分发入口
static ge::graphStatus PReluGradUpdateTilingFunc(gert::TilingContext* context)
{
    auto featureShape = context->GetInputShape(0)->GetOriginShape();

    uint64_t totalLength = featureShape.GetShapeSize();
    ge::DataType dataType = context->GetInputTensor(0)->GetDataType();
    uint32_t dataTypeSize = ge::GetSizeByDataType(dataType);
    uint32_t alignedNum = BLOCK_SIZE / dataTypeSize;
    uint32_t alignGm = ALIGN_GM_SIZE / dataTypeSize;
    
    auto ascendPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendPlatform.GetCoreNumAiv();
    uint64_t ubNum = 0;
    ascendPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubNum);
    
    ubNum -= REMAIN_UB_SIZE; //为select预留UB空间
    // ubNum /= dataTypeSize;
   // ubNum = (ubNum / alignedNum) * alignedNum; //保证UB的使用满足对齐要求
    
    uint32_t tmpfloat32TensorNum = NO_CAST_TEMP_TENSOR_USED;
    if(dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        tmpfloat32TensorNum += CAST_TEMP_TENSOR_EXTRA_USED;
    }

    /**  ubNum >= (tileLength * INPUT_TENSOR_USED + tileLength * OUTPUT_TENSOR_USED) * dataTypeSize
            + tileLength * COMPARE_MASK_TENSOR_USED * UINT8_SIZE + tmpfloat32TensorNum * tileLength * FLOAT32_SIZE
    */
    uint32_t tileLength = ubNum / (INPUT_TENSOR_USED * dataTypeSize + OUTPUT_TENSOR_USED * dataTypeSize + COMPARE_MASK_TENSOR_USED * UINT8_SIZE + tmpfloat32TensorNum * FLOAT32_SIZE);
    tileLength = (tileLength / alignedNum) * alignedNum; //保证tileLength满足对齐要求
    if (tileLength == 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t needCoreNum = (totalLength + tileLength - 1) / tileLength;
    needCoreNum = std::min(needCoreNum, coreNum);
    
    uint64_t formerLength = totalLength / needCoreNum;
    formerLength = (formerLength + alignGm - 1) / alignGm * alignGm;
    needCoreNum = (totalLength + formerLength - 1) / formerLength;
    uint64_t tailLength = totalLength - (needCoreNum - 1) * formerLength;
    uint64_t formerNum = needCoreNum - 1;
    
    if(formerLength < tileLength){
        tileLength = (formerLength + alignedNum - 1) / alignedNum * alignedNum;
    }

    uint32_t formerTileNum = (formerLength + tileLength - 1) / tileLength;
    uint32_t formerLastTileLength = formerLength - (formerTileNum - 1) * tileLength;
    uint32_t tailTileNum = (tailLength + tileLength - 1) / tileLength;
    uint32_t tailLastTileLength = tailLength - (tailTileNum - 1) * tileLength;

    PReluGradUpdateTilingData *tiling = context->GetTilingData<PReluGradUpdateTilingData>();
    tiling->totalLength = totalLength;
    tiling->coreNum = needCoreNum;
    tiling->formerNum = formerNum;
    tiling->formerLength = formerLength;
    tiling->tailLength = tailLength;
    tiling->tileLength = tileLength;
    tiling->formerTileNum = formerTileNum;
    tiling->formerLastTileLength = formerLastTileLength;
    tiling->tailTileNum = tailTileNum;
    tiling->tailLastTileLength = tailLastTileLength;


    context->SetBlockDim(needCoreNum);
    // printf("totalLength: %lu\n coreNum: %u\n formerNum: %lu\n formerLength: %lu\n tailLength: %lu\n tileLength: %u\n formerTileNum: %u\n formerLastTileLength: %u\n tailTileNum: %u\n tailLastTileLength: %u\n", totalLength, needCoreNum, formerNum, formerLength, tailLength, tileLength, formerTileNum, formerLastTileLength, tailTileNum, tailLastTileLength);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForPReluGradUpdate([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(PReluGradUpdate).Tiling(PReluGradUpdateTilingFunc).TilingParse<PReluGradUpdateCompileInfo>(TilingParseForPReluGradUpdate);
} // namespace optiling
