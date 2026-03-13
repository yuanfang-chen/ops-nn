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
 * \file triplet_margin_loss_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __TRIPLET_MARGIN_LOSS_CUSTOM_TILLING_DATA_H__
#define __TRIPLET_MARGIN_LOSS_CUSTOM_TILLING_DATA_H__

struct TripletMarginLossCustomTilingData {
    uint32_t usedCoreNum;       // 使用的核数
    uint32_t N;                 // batch size (总行数)
    uint32_t D;                 // feature dimension (每行元素数)
    uint32_t rowsPerCore;       // 每核处理的行数
    float margin;               // margin 参数
    uint32_t swapFlag;          // 0 或 1，是否使用 swap
    uint32_t reductionMode;     // 0=mean, 1=sum
};
#endif
