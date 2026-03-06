/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_grad_v2_graph_infer.cpp
 * \brief infer shape and dtype for SigmoidCrossEntropyWithLogitsGradV2
 */

#include "sigmoid_cross_entropy_with_logits_grad_v2_proto.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

// 定义常量索引，方便引用
static constexpr int64_t INPUT_PREDICT_IDX = 0;
static constexpr int64_t OUTPUT_GRADIENT_IDX = 0;

// 1. 数据类型推导 (InferDataType)
// 逻辑：输出的 dtype = 输入 predict 的 dtype
static graphStatus InferDataTypeSigmoidGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeSigmoidGrad");
    
    // 获取第0个输入 (predict) 的类型
    DataType input_dtype = context->GetInputDataType(INPUT_PREDICT_IDX);
    
    // 设置第0个输出 (gradient) 的类型
    context->SetOutputDataType(OUTPUT_GRADIENT_IDX, input_dtype);
    
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeSigmoidGrad");
    return GRAPH_SUCCESS;
}

// 2. 形状推导 (InferShape)
// 逻辑：输出的 shape = 输入 predict 的 shape
static graphStatus InferShapeSigmoidGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSigmoidGrad");
    
    // 获取第0个输入 (predict) 的形状
    const gert::Shape* x_shape = context->GetInputShape(INPUT_PREDICT_IDX);
    // 获取第0个输出 (gradient) 的形状指针
    gert::Shape* out_shape = context->GetOutputShape(OUTPUT_GRADIENT_IDX);
    
    if (x_shape == nullptr || out_shape == nullptr) {
        return GRAPH_FAILED;
    }

    // 形状复制
    *out_shape = *x_shape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeSigmoidGrad");
    return GRAPH_SUCCESS;
}

// 3. 注册推导函数
// 使用 IMPL_OP 宏绑定推导逻辑
IMPL_OP(SigmoidCrossEntropyWithLogitsGradV2)
    .InferDataType(InferDataTypeSigmoidGrad)
    .InferShape(InferShapeSigmoidGrad);

} // namespace ops