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
 * \file transpose_tile_forward.h
 * \brief 完成var/indices/updates向workspace的转置，并在转置过程中进行cast操作
 *      T: float U: float
 *      T: int32_t U: int32_t
 *      T: half U: float
 *      T: bf16 U: float
 *      T: uint8 U: half
 *      T: int8 U: half
 *      T: bool U: half
 *      T: int64 U: int32
 */

#ifndef TRANSPOSE_TILE_FORWARD_H
#define TRANSPOSE_TILE_FORWARD_H
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;
constexpr uint32_t CACHE_CAPACITY = 16384;
constexpr uint32_t BYTE_ALIGNMENT = 32;
constexpr uint32_t HALF_BYTE_ALIGNMENT = 16;
constexpr uint32_t BASE_TILE_SIZE = 128;
constexpr uint32_t HALF_TILE_SIZE = 64;

template <typename T, typename U>
class TransposeTileBase {
protected:
    __aicore__ inline TransposeTileBase() {}

    __aicore__ inline void SetCoreNums(uint32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void SetCoreId(uint32_t coreId) {
        this->coreId = coreId;
    }

    __aicore__ inline void Process() {
        if (this->tileCols >= this->rows) {
            this->CoreSplitByColumns();
        } else {
            this->CoreSplitByRows();
        }
    }

    __aicore__ inline void GetNextCore(uint32_t& coreId) {
        coreId += 1;
        if (coreId == this->coreNums) {
            coreId = 0;
        }
    }

    __aicore__ inline void CoreSplitByColumns() {
        uint64_t usedCores = this->coreNums;
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t baseCols = this->tileCols / usedCores;
        uint32_t extraCols = this->tileCols % usedCores;
        baseCols = ((baseCols + aliged - 1) / aliged) * aliged;
        usedCores = this->tileCols / baseCols;
        extraCols = this->tileCols - usedCores * baseCols;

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
            uint64_t transposeCols = this->tileCols;
            uint64_t transposeStartCol = 0;
            this->GetNextCore(this->coreId);
            if (GetBlockIdx() != this->coreId) {
                continue;
            }
            this->DoTileTranspose(transposeStartCol, transposeCols, transposeStartRow, transposeRows);
        }
    }

    __aicore__ inline void DoTileTranspose(uint32_t startCol, uint32_t taskCols, uint32_t startRow, uint32_t taskRows) {
        uint32_t colBlocks = taskCols / BASE_TILE_SIZE;
        uint32_t colLeft = taskCols % BASE_TILE_SIZE;
        uint32_t rowBlocks = taskRows / BASE_TILE_SIZE;
        uint32_t rowLeft = taskRows % BASE_TILE_SIZE;
        
        for (uint32_t rowBlockIdx = 0; rowBlockIdx <= rowBlocks; rowBlockIdx++) {
            if (rowBlockIdx == rowBlocks && rowLeft == 0) {
                break;
            }
            uint32_t rowSize = (rowBlockIdx == rowBlocks ? rowLeft : BASE_TILE_SIZE); 
            for (uint32_t colBlockIdx = 0; colBlockIdx <= colBlocks; colBlockIdx++) {
                if (colBlockIdx == colBlocks && colLeft == 0) {
                    break;
                }
                uint32_t colSize = (colBlockIdx == colBlocks ? colLeft : BASE_TILE_SIZE); 
                uint32_t srcOffset = this->CalculateSrcOffset(startRow, rowBlockIdx, startCol, colBlockIdx);
                uint32_t dstOffset = this->CalculateDstOffset(startRow, rowBlockIdx, startCol, colBlockIdx);
                this->LoadDataToUb(srcOffset, rowSize, colSize, this->cols);
                this->PIPE_MTE2_S();
                this->DoTranspose();
                this->PIPE_V_S();
                this->StoreDataToGm(dstOffset, rowSize, colSize);
                this->PIPE_MTE3_S();
            }
        }
    }

    __aicore__ inline void TransposeFloat(
        LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal, const uint64_t& h, const uint64_t& w)
    {
        uint64_t srcList[HALF_BYTE_ALIGNMENT];
        uint64_t dstList[HALF_BYTE_ALIGNMENT];
        uint64_t hAlign = (h + HALF_BYTE_ALIGNMENT - 1) / HALF_BYTE_ALIGNMENT * HALF_BYTE_ALIGNMENT;
        uint64_t blockNum = BYTE_ALIGNMENT / sizeof(float);
        uint64_t wAlign = (w + blockNum - 1) / blockNum * blockNum;
        uint64_t blockPerTransLen = HALF_BYTE_ALIGNMENT / blockNum;

        for (size_t j = 0; j < hAlign / HALF_BYTE_ALIGNMENT; j++) {
            for (size_t i = 0; i < HALF_BYTE_ALIGNMENT; i++) {
                srcList[i] = (uint64_t)(srcLocal[j * HALF_BYTE_ALIGNMENT * wAlign + i * wAlign].GetPhyAddr());
                dstList[i] =
                    (uint64_t)(dstLocal[j * HALF_BYTE_ALIGNMENT + i / blockPerTransLen * hAlign + i % blockPerTransLen * blockNum]
                                   .GetPhyAddr());
            }
            TransDataTo5HDParams transDataParams;
            transDataParams.repeatTimes = wAlign / blockNum;
            if (transDataParams.repeatTimes == 1) {
                transDataParams.srcRepStride = 0;
                transDataParams.dstRepStride = 0;
            } else {
                transDataParams.srcRepStride = 1;
                transDataParams.dstRepStride = hAlign;
            }
            TransDataTo5HD<float>(dstList, srcList, transDataParams);
        }
    }

    __aicore__ inline void TransposeHalf(
        LocalTensor<half>& dstLocal, LocalTensor<half>& srcLocal, const uint64_t& h, const uint64_t& w)
    {
        uint64_t srcList[HALF_BYTE_ALIGNMENT];
        uint64_t dstList[HALF_BYTE_ALIGNMENT];
        uint64_t hAlign = (h + HALF_BYTE_ALIGNMENT - 1) / HALF_BYTE_ALIGNMENT * HALF_BYTE_ALIGNMENT;
        uint64_t blockNum = BYTE_ALIGNMENT / sizeof(half);
        uint64_t wAlign = (w + blockNum - 1) / blockNum * blockNum;

        for (size_t j = 0; j < hAlign / HALF_BYTE_ALIGNMENT; j++) {
            for (size_t i = 0; i < HALF_BYTE_ALIGNMENT; i++) {
                srcList[i] = (uint64_t)(srcLocal[j * HALF_BYTE_ALIGNMENT * wAlign + i * wAlign].GetPhyAddr());
                dstList[i] = (uint64_t)(dstLocal[j * HALF_BYTE_ALIGNMENT + i * hAlign].GetPhyAddr());
            }
            TransDataTo5HDParams transDataParams;
            transDataParams.repeatTimes = wAlign / blockNum;
            if (transDataParams.repeatTimes == 1) {
                transDataParams.srcRepStride = 0;
                transDataParams.dstRepStride = 0;
            } else {
                transDataParams.srcRepStride = 1;
                transDataParams.dstRepStride = hAlign;
            }
            TransDataTo5HD<half>(dstList, srcList, transDataParams);
        }
    }

    __aicore__ inline void PIPE_V_S() {
        event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIDVToS);
        WaitFlag<HardEvent::V_S>(eventIDVToS);
    }

    __aicore__ inline void PIPE_MTE2_S() {
        event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
    }

    __aicore__ inline void PIPE_MTE3_S() {
        event_t eventIDMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
        WaitFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
    }

protected:
    GlobalTensor<T> srcGm;
    GlobalTensor<U> dstGm;
    LocalTensor<uint8_t> allUbLocal;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t tileCols = 0;
    uint32_t coreNums = 0;
    uint32_t coreId = 0;
    uint32_t tileStartCol = 0;
    
    LocalTensor<U> srcUbLocal;
    LocalTensor<U> dstUbLocal;
    LocalTensor<uint32_t> gatherIndices;
};

template <typename T, typename U>
class TransposeTileForward : public TransposeTileBase<T, U> {
public:
    __aicore__ inline TransposeTileForward() {}

    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<U>& dstGm, LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
        this->srcUbLocal = this->allUbLocal.template ReinterpretCast<U>();
        this->dstUbLocal = this->allUbLocal[CACHE_CAPACITY * sizeof(U)].template ReinterpretCast<U>();
        this->gatherIndices = this->allUbLocal[CACHE_CAPACITY * sizeof(int32_t) + CACHE_CAPACITY * sizeof(int32_t)].template ReinterpretCast<uint32_t>();
    }
    
    __aicore__ inline void SetShape(uint32_t rows, uint32_t cols, uint32_t tileStartCol, uint32_t tileCols) {
        this->rows = rows;
        this->cols = cols;
        this->tileStartCol = tileStartCol;
        this->tileCols = tileCols;
    }

    __aicore__ inline void Process() {
        TransposeTileBase<T, U>::Process();
    }

private:
    __aicore__ inline uint32_t CalculateSrcOffset(uint32_t startRow, uint32_t rowBlockIdx, uint32_t startCol, uint32_t colBlockIdx) {
        return ((startRow + rowBlockIdx * BASE_TILE_SIZE) * this->cols + this->tileStartCol + startCol + colBlockIdx * BASE_TILE_SIZE);
    }

    __aicore__ inline uint32_t CalculateDstOffset(uint32_t startRow, uint32_t rowBlockIdx, uint32_t startCol, uint32_t colBlockIdx) {
        return ((startCol + colBlockIdx * BASE_TILE_SIZE) * this->rows + rowBlockIdx * BASE_TILE_SIZE + startRow);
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
        if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
            DataCopyPad(this->srcUbLocal[0], this->srcGm[srcOffset], copyParams, padParams);
        } else {
            auto srcUbLocalT = is_same<T, int64_t>::value ? 
                this->srcUbLocal.template ReinterpretCast<T>() : 
                this->srcUbLocal.template ReinterpretCast<T>()[CACHE_CAPACITY];
            DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
            this->PIPE_MTE2_S();
            if constexpr (is_same<T, bool>::value) {
                Cast(this->srcUbLocal, srcUbLocalT.template ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, CACHE_CAPACITY);
            } else {
                Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, CACHE_CAPACITY);
            }
            this->PIPE_V_S();
        }
    }

    __aicore__ inline void DoTranspose() {
        if constexpr (is_same<U, float>::value || is_same<U, int32_t>::value) {
            LocalTensor<float> dstLocal = this->dstUbLocal.template ReinterpretCast<float>();
            LocalTensor<float> srcLocal = this->srcUbLocal.template ReinterpretCast<float>();
            this->TransposeFloat(dstLocal, srcLocal, BASE_TILE_SIZE, BASE_TILE_SIZE);
        } else if constexpr (is_same<U, half>::value) {
            LocalTensor<half> dstLocal = this->dstUbLocal.template ReinterpretCast<half>();
            LocalTensor<half> srcLocal = this->srcUbLocal.template ReinterpretCast<half>();
            this->TransposeHalf(dstLocal, srcLocal, BASE_TILE_SIZE, BASE_TILE_SIZE);
        }
    }

    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize) {
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(U);
        uint32_t rowSizeAligned = (rowSize + aliged - 1) / aliged * aliged;
        uint32_t srcStride = (BASE_TILE_SIZE - rowSizeAligned) / aliged;
        DataCopyExtParams dstCopyParams{
            static_cast<uint16_t>(colSize),
            static_cast<uint32_t>(rowSize * sizeof(U)),
            srcStride,
            static_cast<uint32_t>(this->rows * sizeof(U) - rowSize * sizeof(U)),
            0
        };
        DataCopyPad(this->dstGm[dstOffset], this->dstUbLocal[0], dstCopyParams);
    }
};
}

# endif