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
 * \file add_rms_norm_dynamic_mx_quant.cpp
 * \brief
 */
#include "add_rms_norm_dynamic_mx_quant.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/common_types.h"
#include "opdev/platform.h"
#include "aclnn_kernels/cast.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(AddRmsNormDynamicMxQuant); // 完成算子原型的关联
static constexpr size_t DIGIT_TWO = 2;
static constexpr size_t BLOCK_SIZE = 32;

// 获取mxScaleOut的shape
static Shape GetMxOutPutShape(const aclTensor* x1) {
    Shape mxScaleShape = x1->GetViewShape();
    size_t x1DimNum = x1->GetViewShape().GetDimNum();
    size_t x1LastDimIdx = x1DimNum - 1;
    size_t x1LastDim = x1->GetViewShape().GetDim(x1LastDimIdx);
    size_t x1LastDimAligned = (x1LastDim + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mxScaleShape.SetDim(x1LastDimIdx, (x1LastDimAligned + DIGIT_TWO - 1) / DIGIT_TWO);
    // mxScaleShape.AppendDim(DIGIT_TWO); // 由于是last轴量化，mxScale不需要交织处理，不用额外加一维
    return mxScaleShape;
}

static Shape GetRstdOutPutShape(const aclTensor* x1, const aclTensor* gamma) {
    Shape rstdShape;
    size_t x1DimNum = x1->GetViewShape().GetDimNum();
    size_t gammaDimNum = gamma->GetViewShape().GetDimNum();
    for (uint32_t i = 0; i < x1DimNum - gammaDimNum; ++i) {
        rstdShape.AppendDim(x1->GetViewShape().GetDim(i));
    }
    for (uint32_t i = 0; i < gammaDimNum; ++i) {
        rstdShape.AppendDim(1);
    }
    return rstdShape;
}

const std::array<aclTensor*, ADD_RMS_NORM_DYNAMIC_MX_QUANT_OUT_NUM> AddRmsNormDynamicMxQuant(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* betaOptional, double epsilonOptional,
    char* roundModeOptional, int quantAlgOptional, int dstTypeOptional, int64_t mode, aclOpExecutor* executor)
{
    // 调用接口，将算子执行任务加到执行器executor中
    L0_DFX(AddRmsNormDynamicMxQuant, x1, x2, gamma, betaOptional, epsilonOptional, roundModeOptional,
                                     quantAlgOptional, dstTypeOptional);
    
    Shape dummyShape({0});
    if(mode == ADD_RMS_NORM_MODE) {
        Shape rstdShape;
        size_t x1DimNum = x1->GetViewShape().GetDimNum();
        size_t gammaDimNum = gamma->GetViewShape().GetDimNum();
        for (uint32_t i = 0; i < x1DimNum - gammaDimNum; ++i) {
            rstdShape.AppendDim(x1->GetViewShape().GetDim(i));
        }
        for (uint32_t i = 0; i < gammaDimNum; ++i) {
            rstdShape.AppendDim(1);
        }
        dummyShape = rstdShape;
    }

    auto yOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), x1->GetViewFormat());
    auto xOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), x1->GetViewFormat());
    if (mode == PRE_RMS_NORM_MODE) {
        xOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), x1->GetViewFormat());
    } else if (mode == POST_RMS_NORM_MODE) {
        xOut = executor->AllocTensor(dummyShape, x1->GetDataType(), x1->GetViewFormat());
    }
    Shape mxScaleShape = GetMxOutPutShape(x1);
    auto mxScaleOut = executor->AllocTensor(mxScaleShape, DataType::DT_FLOAT8_E8M0);
    auto rstdOut = executor->AllocTensor(dummyShape, DataType::DT_FLOAT, x1->GetViewFormat());

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        AddRmsNormDynamicMxQuant, OP_INPUT(x1, x2, gamma, betaOptional), OP_OUTPUT(yOut, xOut, mxScaleOut, rstdOut),
        OP_ATTR(static_cast<float>(epsilon), quantAlgOptional, roundModeOptional, dstTypeOptional));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AddRmsNormDynamicMxQuant ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr, nullptr, nullptr, nullptr};
    }
    return {yOut, xOut, mxScaleOut, rstdOut};
}
}