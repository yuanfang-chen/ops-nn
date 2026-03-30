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
 * \file p_relu_grad_update_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t GRADS_IDX = 0;
static constexpr int64_t FEATURES_IDX = 1;
static constexpr int64_t WEIGHTS_IDX = 2;
static constexpr int64_t DX_IDX = 0;
static constexpr int64_t UPDATE_IDX = 1;

static ge::graphStatus CheckInputShapes(const gert::Shape* gradShape, const gert::Shape* featureShape, const gert::Shape* weightShape) {
    if (gradShape->GetDimNum() != featureShape->GetDimNum() || gradShape->GetDimNum() != weightShape->GetDimNum()) {
        OP_LOGE("CheckInputShapes", "Input shapes dim num are not equal");
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < gradShape->GetDimNum(); i++) {
        if (gradShape->GetDim(i) != featureShape->GetDim(i) || gradShape->GetDim(i) != weightShape->GetDim(i)) {
            OP_LOGE("CheckInputShapes", "Input shapes dim are not equal");
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapePReluGradUpdate(gert::InferShapeContext* context)
{

    //检查输入输出数量和SHAPE是否符合预期
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapePReluGradUpdate");

    // get input shapes
    const gert::Shape* gradShape = context->GetInputShape(GRADS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    const gert::Shape* featureShape = context->GetInputShape(FEATURES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, featureShape);

    const gert::Shape* weightShape = context->GetInputShape(WEIGHTS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightShape);

    ge::graphStatus status = CheckInputShapes(gradShape, featureShape, weightShape);

    if(status != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Input shapes check failed in InferShapePReluGradUpdate");
        return status;
    }

    // get output shapes
    gert::Shape* dxShape = context->GetOutputShape(DX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxShape);
    
    gert::Shape* updateShape = context->GetOutputShape(UPDATE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, updateShape);

    *dxShape = *featureShape;
    *updateShape = *weightShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapePReluGradUpdate");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(PReluGradUpdate).InferShape(InferShapePReluGradUpdate);
} // namespace ops