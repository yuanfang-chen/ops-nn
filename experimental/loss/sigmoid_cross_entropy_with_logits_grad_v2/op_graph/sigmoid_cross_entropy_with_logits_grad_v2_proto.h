/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_grad_v2_proto.h
 * \brief definition of SigmoidCrossEntropyWithLogitsGradV2 op
 */

#ifndef OP_PROTO_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_PROTO_H_
#define OP_PROTO_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {

/**
 * @brief Computes the gradients of sigmoid cross entropy with logits.
 * @par Inputs:
 * @li predict: A tensor. Type: float16, float32, bfloat16.
 * @li target: A tensor. Type: float16, float32, bfloat16.
 * @li dout: A tensor. Type: float16, float32, bfloat16.
 * @li weight: (Optional) A tensor. Type: float16, float32, bfloat16.
 * @li pos_weight: (Optional) A tensor. Type: float16, float32, bfloat16.
 * @par Attributes:
 * @li reduction: (Optional) A string. Defaults to "mean".
 * @par Outputs:
 * @li gradient: A tensor. Type: float16, float32, bfloat16.
 */

REG_OP(SigmoidCrossEntropyWithLogitsGradV2)
    // 1. 必选输入 
    .INPUT(predict, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(target, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(dout, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    // 2. 可选输入
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(pos_weight, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    // 3. 输出
    .OUTPUT(gradient, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    // 4. 属性
    .ATTR(reduction, String, "mean")
    // 5. 结束注册
    .OP_END_FACTORY_REG(SigmoidCrossEntropyWithLogitsGradV2);

} // namespace ge

#endif // OP_PROTO_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_PROTO_H_