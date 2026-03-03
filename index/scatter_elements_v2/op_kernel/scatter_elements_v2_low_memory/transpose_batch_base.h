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
 * \file transpose_batch_base.h
 * \brief Transpose Batch操作的基类
 */

#ifndef TRANSPOSE_BATCH_BASE_H
#define TRANSPOSE_BATCH_BASE_H
#include "common.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;

template <typename T, typename U, typename V>
class TransposeBatchBase {
public:
    __aicore__ inline TransposeBatchBase() {}

    __aicore__ inline void SetShape(uint32_t batchSize, uint32_t rows, uint32_t cols) {
        this->batchSize = batchSize;
        this->rows = rows;
        this->cols = cols;
    }

    __aicore__ inline void SetCoreId(uint32_t* coreId) {
        this->coreId = coreId;
    }

    __aicore__ inline void SetCoreNums(uint32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void Process() {
        if (this->cols >= this->rows) {
            this->ProcessByColumns();
        } else {
            this->ProcessByRows();
        }
    }

protected:
    __aicore__ inline void LoadDataToUb(uint32_t srcOffset, uint32_t rowSize, uint32_t colSize) {}
    __aicore__ inline void DoTranspose() {}
    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize) {}
    __aicore__ inline void ProcessByColumns() {
        uint64_t batchCores = this->coreNums / this->batchSize; // 每个batch可用的核数
        batchCores = batchCores > 0 ? batchCores : 1;
        
        // 按列分核
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T); // todo: 可能向32对齐性能更好。
        uint32_t baseCols = this->cols / batchCores; // batch上的core需要处理的列数
        uint32_t extraCols = this->cols % batchCores; // batch上的core需要处理的额外列数
        if (baseCols > 0) {
            // 重新划分，以让整块列数对齐
            baseCols = ((baseCols + aliged - 1) / aliged) * aliged;
            batchCores = this->cols / baseCols;
            extraCols = this->cols - batchCores * baseCols;
        }
        
        // 处理每个batch
        for (uint32_t i = 0; i < this->batchSize; i++) {
            // 处理每个batch的每个列块
            uint32_t batchSrcGm = i * this->rows * this->cols; // 每个batch的起始地址
            uint32_t batchDstGm = i * this->cols * this->rows; // 每个batch的起始地址
            for (uint32_t j = 0; j <= batchCores; j++) {
                if (j == batchCores && extraCols == 0) {
                    break;
                }
                uint64_t transposeCols = j == batchCores ? extraCols : baseCols; // 要处理的列数
                uint64_t transposeStartCol = j * baseCols; // 要处理的起始列
                this->GetNextCore(this->coreId); // 获取下一个核，用于处理当前块
                if (GetBlockIdx() != *this->coreId) {
                    continue;
                }
                // 当前核处理当前块
                this->ProcessTask(transposeStartCol, transposeCols, batchSrcGm, batchDstGm, 0, this->rows);
            }
        }
    }

    __aicore__ inline void ProcessByRows() {
        uint64_t batchCores = this->coreNums / this->batchSize; // 每个batch可用的核数
        batchCores = batchCores > 0 ? batchCores : 1;
        
        // 按行分核，以复用this->ProcessTask为主要设计思路
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t baseRows = this->rows / batchCores;
        uint32_t extraRows = this->rows % batchCores;
        if (baseRows > 0) {
            // 重新划分，以让整块行数对齐
            baseRows = ((baseRows + aliged - 1) / aliged) * aliged;
            batchCores = this->rows / baseRows;
            extraRows = this->rows - batchCores * baseRows;
        }
        
        // 处理每个batch
        for (uint32_t i = 0; i < this->batchSize; i++) {
            // 处理每个batch的每个行块
            uint32_t batchSrcGm = i * this->rows * this->cols; // 每个batch的起始地址
            uint32_t batchDstGm = i * this->cols * this->rows; // 每个batch的起始地址
            for (uint32_t j = 0; j <= batchCores; j++) {
                if (j == batchCores && extraRows == 0) {
                    break;
                }
                uint64_t transposeRows = j == batchCores ? extraRows : baseRows; // 要处理的行数
                uint64_t transposeStartRow = j * baseRows; // 要处理的起始行
                uint64_t transposeCols = this->cols; // 要处理的列数
                uint64_t transposeStartCol = 0; // 要处理的起始列
                this->GetNextCore(this->coreId); // 获取下一个核，用于处理当前块
                if (GetBlockIdx() != *this->coreId) {
                    continue;
                }
                // 当前核处理当前块
                this->ProcessTask(transposeStartCol, transposeCols, batchSrcGm, batchDstGm, transposeStartRow, transposeRows);
            }
        }
    }

    __aicore__ inline void GetNextCore(uint32_t* coreId) {
        *coreId += 1;
        if (*coreId == this->coreNums) {
            *coreId = 0;
        }
    }

    __aicore__ inline void ProcessTask(uint32_t startCol, uint32_t taskCols, uint32_t batchSrcGm, uint32_t batchDstGm,
                                       uint32_t startRow, uint32_t taskRows) {
        // 对rows和cols都按BASE_TILE_SIZE分核，方便双重for循环处理每一块。
        // 对taskCols按BASE_TILE_SIZE分核
        uint32_t colBlocks = taskCols / BASE_TILE_SIZE;
        uint32_t colLeft = taskCols % BASE_TILE_SIZE;
        // 对taskRows按BASE_TILE_SIZE分核
        uint32_t rowBlocks = taskRows / BASE_TILE_SIZE;
        uint32_t rowLeft = taskRows % BASE_TILE_SIZE;
        
        // 双重for循环处理每一块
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
                // 计算当前块的起始地址
                uint32_t srcOffset = (batchSrcGm + (startRow + rowBlockIdx * BASE_TILE_SIZE) * this->cols + startCol + colBlockIdx * BASE_TILE_SIZE);
                uint32_t dstOffset = (batchDstGm + (startCol + colBlockIdx * BASE_TILE_SIZE) * this->rows + rowBlockIdx * BASE_TILE_SIZE + startRow);
                // 从全局内存加载当前块到ub
                this->LoadDataToUb(srcOffset, rowSize, colSize);
                PIPE_MTE2_S();
                this->DoTranspose(); // 无论有多少数据，都是做128 * 128的转置
                PIPE_V_S();
                // 存储当前块到全局内存
                this->StoreDataToGm(dstOffset, rowSize, colSize);
                PIPE_MTE3_S();
            }
        }
    }

protected:
    GlobalTensor<T> srcGm;
    GlobalTensor<U> dstGm;
    LocalTensor<uint8_t> allUbLocal;
    uint32_t batchSize;
    uint32_t rows;
    uint32_t cols;
    uint32_t coreNums;
    uint32_t* coreId;
    
    LocalTensor<V> srcUbLocal;
    LocalTensor<V> dstUbLocal;
    LocalTensor<uint32_t> gatherIndices;
};

}

#endif
