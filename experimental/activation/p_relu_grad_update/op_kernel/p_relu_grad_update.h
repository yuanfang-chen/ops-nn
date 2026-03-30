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
 * \file p_relu_grad_update.h
 * \brief
 */
#ifndef __P_RELU_GRAD_UPDATE_H__
#define __P_RELU_GRAD_UPDATE_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "p_relu_grad_update_tiling_data.h"
#include "p_relu_grad_update_tiling_key.h"

namespace NsPReluGradUpdate {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t CMP_BLOCK_SIZE = 256;

template <typename T>
class PReluGradUpdate {
public:
    __aicore__ inline PReluGradUpdate(){};

    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR features, GM_ADDR weights, GM_ADDR dx, GM_ADDR update, PReluGradUpdateTilingData* tilingData,TPipe* pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length, uint32_t alignedLength);
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length, uint32_t alignedLength);
    __aicore__ inline void Compute(uint32_t length);

private:
    GlobalTensor<T> gradsGm, featuresGm, weightsGm, dxGm, updateGm;
    TQue<TPosition::VECIN, 1> gradsQue, featuresQue, weightsQue;
    TQue<TPosition::VECOUT, 1> dxQue, updateQue;
    TBuf<TPosition::VECCALC> oneBuf, zeroBuf, oneFirstBuf, zeroFirstBuf, gradsBuf, featuresBuf, weightsBuf, resultBuf; //float32类型
    TBuf<TPosition::VECCALC> maskBuf; // uint8类型

    LocalTensor<float> oneLocal, zeroLocal; // float32类型
    LocalTensor<uint8_t> maskLocal; // uint8类型
    LocalTensor<float> gradsTmp, featuresTmp, weightsTmp, resultTmp; // float32类型

    uint32_t tileLength;
    uint32_t lastTileLength;
    uint32_t tileNum;
    uint32_t blockIdx;
    uint32_t coreNum;
    uint32_t alignedNum;
    uint32_t alignedNum256;
    uint64_t blockLength;
    uint64_t offset = 0;
    RoundMode roundModeIn;
    RoundMode roundModeOut;
};

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::Init(GM_ADDR grads, GM_ADDR features, GM_ADDR weights, GM_ADDR dx, GM_ADDR update, PReluGradUpdateTilingData* tilingData, TPipe* pipe)
{
    blockIdx = GetBlockIdx();
    coreNum = tilingData->coreNum;
    if(blockIdx >= coreNum) {
        return;
    }
    tileLength = tilingData->tileLength;
  
    if (blockIdx < tilingData->formerNum) {
        lastTileLength = tilingData->formerLastTileLength;
        tileNum = tilingData->formerTileNum;
        offset = blockIdx * tilingData->formerLength;
        blockLength = tilingData->formerLength;
    } else {
        lastTileLength = tilingData->tailLastTileLength;
        tileNum = tilingData->tailTileNum;
        offset = tilingData->formerLength * tilingData->formerNum + (blockIdx - tilingData->formerNum) * tilingData->tailLength;
        blockLength = tilingData->tailLength;
    }

    gradsGm.SetGlobalBuffer((__gm__ T*)grads + offset, blockLength);
    featuresGm.SetGlobalBuffer((__gm__ T*)features + offset, blockLength);
    weightsGm.SetGlobalBuffer((__gm__ T*)weights + offset, blockLength);
    dxGm.SetGlobalBuffer((__gm__ T*)dx + offset, blockLength);
    updateGm.SetGlobalBuffer((__gm__ T*)update + offset, blockLength);

    pipe->InitBuffer(gradsQue, BUFFER_NUM, tileLength * sizeof(T));
    pipe->InitBuffer(featuresQue, BUFFER_NUM, tileLength * sizeof(T));
    pipe->InitBuffer(weightsQue, BUFFER_NUM, tileLength * sizeof(T));
    pipe->InitBuffer(dxQue, BUFFER_NUM, tileLength * sizeof(T));
    pipe->InitBuffer(updateQue, BUFFER_NUM, tileLength * sizeof(T));

    pipe->InitBuffer(oneBuf, tileLength * sizeof(float));
    pipe->InitBuffer(zeroBuf, tileLength * sizeof(float));
    pipe->InitBuffer(maskBuf, tileLength * sizeof(uint8_t));

    if(sizeof(T) != sizeof(float)) {
        pipe->InitBuffer(gradsBuf, tileLength * sizeof(float));
        pipe->InitBuffer(featuresBuf, tileLength * sizeof(float));
        pipe->InitBuffer(weightsBuf, tileLength * sizeof(float));
        pipe->InitBuffer(resultBuf, tileLength * sizeof(float));
        if(std::is_same<T, half>::value) {
            roundModeIn = RoundMode::CAST_NONE;
            roundModeOut = RoundMode::CAST_NONE;
        }else {
            roundModeIn = RoundMode::CAST_NONE;
            roundModeOut = RoundMode::CAST_RINT;
        }

        gradsTmp = gradsBuf.Get<float>();
        featuresTmp = featuresBuf.Get<float>();
        weightsTmp = weightsBuf.Get<float>();
        resultTmp = resultBuf.Get<float>();
    } 
    alignedNum = BLOCK_SIZE / sizeof(T);
    alignedNum256 = CMP_BLOCK_SIZE / sizeof(T);

    maskLocal = maskBuf.Get<uint8_t>();
    oneLocal = oneBuf.Get<float>();
    zeroLocal = zeroBuf.Get<float>();

    Duplicate<float>(oneLocal, 1.0f, tileLength);
    Duplicate<float>(zeroLocal, 0.0f, tileLength);
   // printf("kernel offset: %lu, tileLength: %u, lastTileLength: %u, tileNum: %u, blockIdx: %u, coreNum: %u\n", offset, tileLength, lastTileLength, tileNum, blockIdx, coreNum);
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::CopyIn(uint32_t offset, uint32_t length, uint32_t alignedLength)
{
    LocalTensor<T> gradsLocal = gradsQue.AllocTensor<T>();
    LocalTensor<T> featuresLocal = featuresQue.AllocTensor<T>();
    LocalTensor<T> weightsLocal = weightsQue.AllocTensor<T>();
    if(length == alignedLength) {
        DataCopy(gradsLocal, gradsGm[offset], alignedLength);
        DataCopy(featuresLocal, featuresGm[offset], alignedLength);
        DataCopy(weightsLocal, weightsGm[offset], alignedLength);
    } else {
        DataCopyParams dataCopyParams = {1, 0, 0, 0};
        DataCopyPadParams dataCopyPadParams = {true, 0, 0, 0};
        dataCopyParams.blockLen = length * sizeof(T);
        dataCopyPadParams.rightPadding = alignedLength - length;
        DataCopyPad(gradsLocal, gradsGm[offset], dataCopyParams, dataCopyPadParams);
        DataCopyPad(featuresLocal, featuresGm[offset], dataCopyParams, dataCopyPadParams);
        DataCopyPad(weightsLocal, weightsGm[offset], dataCopyParams, dataCopyPadParams);
    }
    gradsQue.EnQue<T>(gradsLocal);
    featuresQue.EnQue<T>(featuresLocal);
    weightsQue.EnQue<T>(weightsLocal);
    // DumpTensor<T>(gradsLocal[alignedLength - alignedNum], 158, alignedNum);
    // DumpTensor<T>(featuresLocal[alignedLength - alignedNum], 159, alignedNum);
    // DumpTensor<T>(weightsLocal[alignedLength - alignedNum], 160, alignedNum);
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::CopyOut(uint32_t offset, uint32_t length, uint32_t alignedLength)
{
    LocalTensor<T> dxLocal = dxQue.DeQue<T>();
    LocalTensor<T> updateLocal = updateQue.DeQue<T>();
    if(length == alignedLength){
        DataCopy(dxGm[offset], dxLocal, length);
        DataCopy(updateGm[offset], updateLocal, length);
    } else {
        DataCopyParams dataCopyParams = {1, 0, 0, 0};
        dataCopyParams.blockLen = length * sizeof(T);
        DataCopyPad(dxGm[offset], dxLocal, dataCopyParams);
        DataCopyPad(updateGm[offset], updateLocal, dataCopyParams);
    }
    dxQue.FreeTensor(dxLocal);
    updateQue.FreeTensor(updateLocal);   
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::Compute(uint32_t length)
{
    LocalTensor<T> gradsLocal = gradsQue.DeQue<T>();
    LocalTensor<T> featuresLocal = featuresQue.DeQue<T>();
    LocalTensor<T> weightsLocal = weightsQue.DeQue<T>();
    LocalTensor<T> dxLocal = dxQue.AllocTensor<T>();
    LocalTensor<T> updateLocal = updateQue.AllocTensor<T>();

    if constexpr (std::is_same<T, float>::value) {
        Compare(maskLocal, featuresLocal, zeroLocal, CMPMODE::GT, length);
        Mul<T>(dxLocal, weightsLocal, gradsLocal, length);
        Select(dxLocal, maskLocal, gradsLocal, dxLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, length);
        Select(updateLocal, maskLocal, zeroLocal, featuresLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, length);
        Mul<T>(updateLocal, updateLocal, gradsLocal, length);
    } else {
        Cast(gradsTmp, gradsLocal, roundModeIn, length);
        Cast(featuresTmp, featuresLocal, roundModeIn, length);
        Cast(weightsTmp, weightsLocal, roundModeIn, length);
        Compare(maskLocal, featuresTmp, zeroLocal, CMPMODE::GT, length);

        Select(resultTmp, maskLocal, oneLocal, weightsTmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, length);
        Mul<float>(resultTmp, resultTmp, gradsTmp, length);
        Cast(dxLocal, resultTmp, roundModeOut, length);

        Select(resultTmp, maskLocal, zeroLocal, featuresTmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, length);
        Mul<float>(resultTmp, resultTmp, gradsTmp, length);
        Cast(updateLocal, resultTmp, roundModeOut, length);
    }
    dxQue.EnQue<T>(dxLocal);
    updateQue.EnQue<T>(updateLocal);
    gradsQue.FreeTensor(gradsLocal);
    featuresQue.FreeTensor(featuresLocal);
    weightsQue.FreeTensor(weightsLocal);
    // DumpTensor<T>(dxLocal[length - alignedNum], 161, alignedNum);
    // DumpTensor<T>(updateLocal[length - alignedNum], 162, alignedNum);
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::Process()
{
    for(int i = 0; i < tileNum; i++) {
        uint32_t length = (i == tileNum - 1) ? lastTileLength : tileLength;
        uint32_t alignedLength = (length + alignedNum - 1) / alignedNum * alignedNum;
        uint32_t alignedLength256 = (length + alignedNum256 - 1) / alignedNum256 * alignedNum256;
        uint32_t offset = i * tileLength;
        CopyIn(offset, length, alignedLength);
        Compute(alignedLength256);
        CopyOut(offset, length, alignedLength);
    }
}

} // namespace NsPReluGradUpdate
#endif // P_RELU_GRAD_UPDATE_H
