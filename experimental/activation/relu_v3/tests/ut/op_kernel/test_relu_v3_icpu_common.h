/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * ReluV3 ICPU UT 共用：UINT1 mask 按字节内 bit0 起对应连续元素（CompareScalar 小端 bit 序）。
 */
#ifndef EXPERIMENTAL_ACTIVATION_RELU_V3_TEST_RELU_V3_ICPU_COMMON_H
#define EXPERIMENTAL_ACTIVATION_RELU_V3_TEST_RELU_V3_ICPU_COMMON_H

#include <cstddef>
#include <cstdint>

inline bool ReluV3Uint1MaskBit(const uint8_t* mask, size_t elemIndex)
{
    return (mask[elemIndex >> 3] >> (elemIndex & 7U)) & 1U;
}

#endif
