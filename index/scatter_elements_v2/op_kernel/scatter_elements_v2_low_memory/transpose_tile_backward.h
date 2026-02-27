/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file transpose_tile_backward.h
 * \brief 完成workspace向var/indices/updates的转置，并在转置过程中进行cast操作
 *      T是srcGm即workspace的类型。U是dstGm即var/indices/updates的类型。
 *      U: float T: float
 *      U: int32_t T: int32_t
 *      U: half T: float
 *      U: bf16 T: float
 *      U: uint8 T: half
 *      U: int8 T: half
 *      U: bool T: half
 */

#ifndef TRANSPOSE_TILE_BACKWARD_H
#define TRANSPOSE_TILE_BACKWARD_H
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "transpose_tile_forward.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;

template <typename T, typename U>
class TransposeTileBackward : public TransposeTileBase<T, U> {
public:
    __aicore__ inline TransposeTileBackward() {}

    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<U>& dstGm, LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
        this->srcUbLocal = this->allUbLocal.template ReinterpretCast<T>();
        this->dstUbLocal = this->allUbLocal[CACHE_CAPACITY * sizeof(T)].template ReinterpretCast<T>();
        this->gatherIndices = this->allUbLocal[CACHE_CAPACITY * sizeof(int32_t) + CACHE_CAPACITY * sizeof(int32_t)].template ReinterpretCast<uint32_t>();
    }
    
    __aicore__ inline void SetShape(uint32_t rows, uint32_t cols, uint32_t tileStartCol, uint32_t tensorCols) {
        this->rows = rows;
        this->cols = cols;
        this->tileStartCol = tileStartCol;
        this->tensorCols = tensorCols;
    }

    __aicore__ inline void Process() {
        if (this->cols >= this->rows) { 
            this->CoreSplitByColumns();
        } else {
            this->CoreSplitByRows();
        }
    }

private:
    __aicore__ inline void CoreSplitByColumns() {
        uint64_t usedCores = this->coreNums;
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t baseCols = this->cols / usedCores;
        uint32_t extraCols = this->cols % usedCores;
        baseCols = ((baseCols + aliged - 1) / aliged) * aliged;
        usedCores = this->cols / baseCols;
        extraCols = this->cols - usedCores * baseCols;

        for (uint32_t j = 0; j <= usedCores; j++) {
            if (j == usedCores && extraCols == 0) {
                break;
            }
            uint64_t transposeCols = j == usedCores ? extraCols : baseCols;
            uint64_t transposeStartCol = j * baseCols;
            this->GetNextCore(this->coreId);
            if (GetBlockIdx() != this->coreId) {
                continue;
            }
            this->DoTileTranspose(transposeStartCol, transposeCols, 0, this->rows);
        }
    }

    __aicore__ inline void CoreSplitByRows() {
        uint64_t usedCores = this->coreNums;
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t baseRows = this->rows / usedCores;
        uint32_t extraRows = this->rows % usedCores;
        baseRows = ((baseRows + aliged - 1) / aliged) * aliged;
        usedCores = this->rows / baseRows;
        extraRows = this->rows - usedCores * baseRows;
        
        for (uint32_t j = 0; j <= usedCores; j++) {
            if (j == usedCores && extraRows == 0) {
                break;
            }
            uint64_t transposeRows = j == usedCores ? extraRows : baseRows;
            uint64_t transposeStartRow = j * baseRows;
            uint64_t transposeCols = this->cols;
            uint64_t transposeStartCol = 0;
            this->GetNextCore(this->coreId);
            if (GetBlockIdx() != this->coreId) {
                continue;
            }
            this->DoTileTranspose(transposeStartCol, transposeCols, transposeStartRow, transposeRows);
        }
    }

    __aicore__ inline uint32_t CalculateSrcOffset(uint32_t startRow, uint32_t rowBlockIdx, uint32_t startCol, uint32_t colBlockIdx) {
        return (startRow + rowBlockIdx * BASE_TILE_SIZE) * this->cols + startCol + colBlockIdx * BASE_TILE_SIZE;
    }

    __aicore__ inline uint32_t CalculateDstOffset(uint32_t startCol, uint32_t colBlockIdx, uint32_t startRow, uint32_t rowBlockIdx) {
        return (startCol + colBlockIdx * BASE_TILE_SIZE) * this->tensorCols + this->tileStartCol + startRow + rowBlockIdx * BASE_TILE_SIZE;
    }

    __aicore__ inline void LoadDataToUb(uint32_t srcOffset, uint32_t rowSize, uint32_t colSize, uint32_t rowLength) {
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t colSizeAligned = (colSize + aliged - 1) / aliged * aliged;
        uint32_t dstStride = (BASE_TILE_SIZE - colSizeAligned) / aliged;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowSize),
            static_cast<uint32_t>(colSize * sizeof(T)),
            static_cast<uint32_t>(rowLength * sizeof(T) - colSize * sizeof(T)),
            dstStride,
            0
        };
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(this->srcUbLocal[0], this->srcGm[srcOffset], copyParams, padParams);
    }

    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize) {
        auto dstUbLocalU = this->dstUbLocal.template ReinterpretCast<U>();
        if constexpr (is_same<U, half>::value || is_same<U, bfloat16_t>::value ||
                    is_same<U, uint8_t>::value || is_same<U, int8_t>::value) {
            Cast(dstUbLocalU, this->dstUbLocal, RoundMode::CAST_NONE, colSize * BASE_TILE_SIZE);
            this->PIPE_V_S();
        }
        if constexpr (is_same<U, bool>::value) {
            auto compareMaskLocal = this->srcUbLocal.template ReinterpretCast<uint8_t>();
            CompareScalar(compareMaskLocal, this->dstUbLocal, static_cast<half>(1), CMPMODE::LT, colSize * BASE_TILE_SIZE);
            PipeBarrier<PIPE_V>();
            Duplicate(this->dstUbLocal, static_cast<half>(0), colSize * BASE_TILE_SIZE);
            PipeBarrier<PIPE_V>();
            Select(this->dstUbLocal, compareMaskLocal, this->dstUbLocal, static_cast<half>(1), SELMODE::VSEL_TENSOR_SCALAR_MODE, colSize * BASE_TILE_SIZE);
            PipeBarrier<PIPE_V>();
            Cast(this->dstUbLocal.template ReinterpretCast<uint8_t>(), this->dstUbLocal, RoundMode::CAST_NONE, colSize * BASE_TILE_SIZE);
            this->PIPE_V_S();
        }

        uint32_t aliged = BYTE_ALIGNMENT / sizeof(U);
        uint32_t rowSizeAligned = (rowSize + aliged - 1) / aliged * aliged;
        uint32_t srcStride = (BASE_TILE_SIZE - rowSizeAligned) / aliged;
        DataCopyExtParams dstCopyParams{
            static_cast<uint16_t>(colSize),
            static_cast<uint32_t>(rowSize * sizeof(U)),
            srcStride,
            static_cast<uint32_t>(this->tensorCols * sizeof(U) - rowSize * sizeof(U)),
            0
        };
        DataCopyPad(this->dstGm[dstOffset], dstUbLocalU, dstCopyParams);
    }

private:
    uint32_t tensorCols = 0;
};
}

# endif