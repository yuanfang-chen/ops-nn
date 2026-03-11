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
 * \file adaptive_avg_pool2d_small_kernel.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL2D_SMALL_KERNEL_H_
#define ADAPTIVE_AVG_POOL2D_SMALL_KERNEL_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pooling/adaptive_pool2d_common/op_kernel/arch35/adaptive_pool2d_tiling_struct.h"

namespace AdaptivePool2dSmallKernelNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptivePool2DTiling;

constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t TRANS_LEN_B32 = 8;

struct BlockSplitParam {
    int64_t ncIdx;
    int64_t hoIdx;
    int64_t woIdx;
    int64_t ncNum;
    int64_t hoNum;
    int64_t woNum;

    int64_t hiDataLen;
    int64_t wiDataLen;
    int64_t xOffset;
};

template <typename T>
class AdaptivePool2dSmallKernel {
public:
    __aicore__ inline AdaptivePool2dSmallKernel(const AdaptivePool2dSmallKernelTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void CalInputBlockPara(int64_t curBlockIdx, BlockSplitParam& blockPara);
    __aicore__ inline void CopyInput(uint32_t ncNum, uint32_t hiDataLen, uint32_t wiDataLen, int64_t xOffset);
    __aicore__ inline void TransposeB16(
        LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void TransposeB32(
        LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void TransInput(uint32_t ncNum, uint32_t hiDataLen, uint32_t wiDataLen);
    __aicore__ inline void CustomSum(
        LocalTensor<T> inputLocal, LocalTensor<T> outLocal, uint32_t repeatTimes, uint32_t kernelSize,
        uint32_t srcMidStride);
    __aicore__ inline void PoolOnW(uint32_t hiDataLen, uint32_t wiDataLen, int64_t woIdx, uint32_t woNum);
    __aicore__ inline void PoolOnH(uint32_t hiDataLen, uint32_t woNum, int64_t hoIdx, uint32_t hoNum);
    __aicore__ inline void TransOut(int64_t hoNum, int64_t woNum);
    __aicore__ inline void CopyOut(int64_t ncNum, int64_t hoNum, int64_t woNum, int64_t yGmOffset);
    __aicore__ inline void Process();

protected:
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> inputQue_;
    TQue<QuePosition::VECOUT, 1> resQue_;
    TQue<QuePosition::VECOUT, 1> resTransQue_;
    TBuf<QuePosition::VECCALC> divBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    int64_t inHW_ = 1;
    int64_t outHW_ = 1;
    int64_t startBlockIdx_ = 0;
    int64_t endBlockIdx_ = 0;

    uint32_t vlNum_;
    uint32_t ubBlockSize_;
    uint32_t ubAlignNum_;
    BlockSplitParam blockPara_;
    const AdaptivePool2dSmallKernelTilingData* tilingData_;
};

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }
    inHW_ = tilingData_->hIn * tilingData_->wIn;
    outHW_ = tilingData_->hOut * tilingData_->wOut;

    vlNum_ = platform::GetVRegSize() / sizeof(T);
    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_ = ubBlockSize_ / sizeof(T);

    int64_t curHandleBlockNum = tilingData_->blockFactor;
    if (GetBlockIdx() == tilingData_->useCoreNum - 1) {
        curHandleBlockNum = tilingData_->blockTail;
    }
    startBlockIdx_ = GetBlockIdx() * tilingData_->blockFactor;
    endBlockIdx_ = startBlockIdx_ + curHandleBlockNum;

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_->InitBuffer(inputQue_, 1, tilingData_->maxInputBufferSize);
    pipe_->InitBuffer(resQue_, 1, tilingData_->maxInputBufferSize);
    pipe_->InitBuffer(resTransQue_, 1, tilingData_->maxInputBufferSize);
    pipe_->InitBuffer(divBuf_, tilingData_->divBufferSize);
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::CalInputBlockPara(int64_t curBlockIdx, BlockSplitParam& blockPara)
{
    int64_t hwOuter = tilingData_->hoOuter * tilingData_->woOuter;

    blockPara.ncIdx = curBlockIdx / hwOuter;
    blockPara.ncNum = (blockPara.ncIdx == (tilingData_->ncOuter - 1)) ? tilingData_->ncTail : tilingData_->ncFactor;

    int64_t tempTail = curBlockIdx % hwOuter;
    blockPara.hoIdx = tempTail / tilingData_->woOuter;
    blockPara.hoNum = (blockPara.hoIdx == (tilingData_->hoOuter - 1)) ? tilingData_->hoTail : tilingData_->hoFactor;

    blockPara.woIdx = tempTail % tilingData_->woOuter;
    blockPara.woNum = (blockPara.woIdx == (tilingData_->woOuter - 1)) ? tilingData_->woTail : tilingData_->woFactor;

    // out->in
    int64_t kerHStartIdx = ((blockPara.hoIdx * tilingData_->hoFactor) * tilingData_->hIn) / tilingData_->hOut;
    int64_t kerWStartIdx = ((blockPara.woIdx * tilingData_->woFactor) * tilingData_->wIn) / tilingData_->wOut;

    int64_t kerHEndIdx =
        ops::Ceil((blockPara.hoIdx * tilingData_->hoFactor + blockPara.hoNum) * tilingData_->hIn, tilingData_->hOut);
    int64_t kerWEndIdx =
        ops::Ceil((blockPara.woIdx * tilingData_->woFactor + blockPara.woNum) * tilingData_->wIn, tilingData_->wOut);

    blockPara.hiDataLen = kerHEndIdx - kerHStartIdx;
    blockPara.wiDataLen = kerWEndIdx - kerWStartIdx;
    blockPara.xOffset = blockPara.ncIdx * tilingData_->ncFactor * inHW_ + kerHStartIdx * tilingData_->wIn +
                        kerWStartIdx;
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::CopyInput(
    uint32_t ncNum, uint32_t hiDataLen, uint32_t wiDataLen, int64_t xOffset)
{
    LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();

    uint32_t wiDataAlign = ops::CeilAlign(wiDataLen, ubAlignNum_);
    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hiDataLen), static_cast<uint32_t>(wiDataLen * sizeof(T)),
        static_cast<uint32_t>((tilingData_->wIn - wiDataLen) * sizeof(T)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = inHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = hiDataLen * wiDataAlign * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, xGm_[xOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::TransposeB16(
    LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubAlignNum_;
    if (colNum == transPoseAlign) {
        /* repeat在行方向，一次处理16*8个b32或者16*16个B16 */
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        /* dstSride16*sizeof(T), srcSride16dataBlock */
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;
        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        /* repeatTimes不会为1, colNum为vl或者hw，hw在外面已经对齐ubAlignNum_ */
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        /* repeat在列方向,一次处理16*8个b32或者16*16个B16， 行方向一次处理16行 */
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::TransposeB32(
    LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubAlignNum_;
    if (colNum == transPoseAlign) {
        /* repeat在行方向，一次处理16*8个b32或者16*16个B16 */
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        /* dstSride大小为16*sizeof(T), srcSride大小为16个dataBlock */
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(xLocalTrans[i * rowNum + transPoseAlign].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
         /* repeatTimes不会为1, colNum为vl或者hw，hw在外面已经对齐ubAlignNum_ */
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        /* repeat在列方向, 一次处理16*8个b32或者16*16个B16, 行方向一次处理16行 */
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] =
                    static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::TransInput(uint32_t ncNum, uint32_t hiDataLen, uint32_t wiDataLen)
{
    uint32_t wiDataAlign = ops::CeilAlign(wiDataLen, ubAlignNum_);
    LocalTensor<T> xLocal = inputQue_.DeQue<T>();
    LocalTensor<T> xLocalTransVL = resQue_.AllocTensor<T>();
    if constexpr (IsSameType<T, float>::value) {
        TransposeB32(xLocalTransVL, xLocal, vlNum_, hiDataLen * wiDataAlign);
    } else {
        TransposeB16(xLocalTransVL, xLocal, vlNum_, hiDataLen * wiDataAlign);
    }
    inputQue_.FreeTensor(xLocal);
    resQue_.EnQue(xLocalTransVL);
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::CustomSum(
    LocalTensor<T> inputLocal, LocalTensor<T> outLocal, uint32_t repeatTimes, uint32_t kernelSize,
    uint32_t srcMidStride)
{
    __ubuf__ T* inputAddr = (__ubuf__ T*)inputLocal.GetPhyAddr();
    __ubuf__ T* outAddr = (__ubuf__ T*)outLocal.GetPhyAddr();

    int64_t vfLen = platform::GetVRegSize() / sizeof(T);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> inputReg;
        MicroAPI::RegTensor<T> sumReg;

        MicroAPI::MaskReg preg = MicroAPI::CreateMask<T, MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < repeatTimes; i++) {
            auto srcOfset = inputAddr + i * srcMidStride * vfLen;
            auto dstOfset = outAddr + i * vfLen;

            MicroAPI::DataCopy(sumReg, srcOfset);
            for (uint16_t k = 1; k < kernelSize; k++) {
                MicroAPI::DataCopy(inputReg, srcOfset + k * vfLen);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }
            MicroAPI::DataCopy(dstOfset, sumReg, preg);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::PoolOnW(
    uint32_t hiDataLen, uint32_t wiDataLen, int64_t woIdx, uint32_t woNum)
{
    LocalTensor<T> xTransLocal = resQue_.DeQue<T>();
    LocalTensor<T> maxOutLocal = resTransQue_.AllocTensor<T>();

    uint32_t wiDataAlign = ops::CeilAlign(wiDataLen, ubAlignNum_);
    int64_t kerWStartIdxGlobal = ((woIdx * tilingData_->woFactor) * tilingData_->wIn) / tilingData_->wOut;
    // w方向多个窗口
    for (int32_t kernelIdx = 0; kernelIdx < woNum; kernelIdx++) {
        int64_t kerWStartIdx = ((woIdx * tilingData_->woFactor + kernelIdx) * tilingData_->wIn) / tilingData_->wOut;
        int64_t kerWEndIdx =
            ops::Ceil((woIdx * tilingData_->woFactor + kernelIdx + 1) * tilingData_->wIn, tilingData_->wOut);
        uint32_t kernelSize = kerWEndIdx - kerWStartIdx;

        // [hiDataLen, wiDataLenAlign, vl] w方向偏移
        int64_t inputOffset = (kerWStartIdx - kerWStartIdxGlobal) * vlNum_;
        // [woNumAlign, hiDataLen, vl] w第i个窗口偏移
        int64_t maxBufferOffset = kernelIdx * hiDataLen * vlNum_;
        CustomSum(xTransLocal[inputOffset], maxOutLocal[maxBufferOffset], hiDataLen, kernelSize, wiDataAlign);
    }
    resQue_.EnQue(xTransLocal);
    // resQue_.FreeTensor(xTransLocal);
    resTransQue_.EnQue(maxOutLocal);
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::PoolOnH(
    uint32_t hiDataLen, uint32_t woNum, int64_t hoIdx, uint32_t hoNum)
{
    LocalTensor<T> wTransLocal = resTransQue_.DeQue<T>();
    LocalTensor<T> maxOutLocal = resQue_.DeQue<T>();
    // LocalTensor<T> maxOutLocal = resQue_.AllocTensor<T>();

    uint32_t woNumAlign = ops::CeilAlign(woNum, ubAlignNum_);
    int64_t kerHStartIdxGlobal = ((hoIdx * tilingData_->hoFactor) * tilingData_->hIn) / tilingData_->hOut;
    // h方向多个窗口
    for (int32_t kernelIdx = 0; kernelIdx < hoNum; kernelIdx++) {
        int64_t kerHStartIdx = ((hoIdx * tilingData_->hoFactor + kernelIdx) * tilingData_->hIn) / tilingData_->hOut;
        int64_t kerHEndIdx =
            ops::Ceil((hoIdx * tilingData_->hoFactor + kernelIdx + 1) * tilingData_->hIn, tilingData_->hOut);
        uint32_t kernelSize = kerHEndIdx - kerHStartIdx;

        // [woNumAlign, hiDataLen, vl] h方向偏移
        int64_t inputOffset = (kerHStartIdx - kerHStartIdxGlobal) * vlNum_;
        // [hoNum, woNumAlign, vl] h第i个窗口偏移
        int64_t maxBufferOffset = kernelIdx * woNumAlign * vlNum_;
        CustomSum(wTransLocal[inputOffset], maxOutLocal[maxBufferOffset], woNum, kernelSize, hiDataLen);
    }
    resTransQue_.EnQue(wTransLocal);
    // resTransQue_.FreeTensor(wTransLocal);
    resQue_.EnQue(maxOutLocal);
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::TransOut(int64_t hoNum, int64_t woNum)
{
    int64_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(ubAlignNum_));
    int64_t rowNum = hoNum * woNumAlign;

    LocalTensor<T> dTransLocal = resQue_.DeQue<T>();
    LocalTensor<T> maxOutLocal = resTransQue_.DeQue<T>();
    // LocalTensor<T> maxOutLocal = resTransQue_.AllocTensor<T>();

    /* 5HD transpose时rowNum按16对齐 */
    uint64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(rowNum), TRANS_ADDR_LEN);
    if constexpr (IsSameType<T, float>::value) {
        TransposeB32<T>(maxOutLocal, dTransLocal, rowNumAlign, vlNum_);
    } else {
        TransposeB16(maxOutLocal, dTransLocal, rowNumAlign, vlNum_);
    }
    resQue_.FreeTensor(dTransLocal);
    resTransQue_.EnQue(maxOutLocal);
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::CopyOut(
    int64_t ncNum, int64_t hoNum, int64_t woNum, int64_t yGmOffset)
{
    uint32_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(ubAlignNum_));
    LocalTensor<T> maxOutLocal = resTransQue_.DeQue<T>();

    DataCopyExtParams valueParams;
    valueParams.blockCount = hoNum;
    valueParams.blockLen = woNum * sizeof(T);
    valueParams.srcStride = 0;
    valueParams.dstStride = (tilingData_->wOut - woNum) * sizeof(T);

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = hoNum * woNumAlign * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(yGm_[yGmOffset], maxOutLocal, valueParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    resTransQue_.FreeTensor(maxOutLocal);
}

template <typename T>
__aicore__ inline void AdaptivePool2dSmallKernel<T>::Process()
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }

    if (startBlockIdx_ >= endBlockIdx_) {
        return;
    }
    // 第一个块先搬运
    CalInputBlockPara(startBlockIdx_, blockPara_);
    /* outshape: [vl, hiDataLen, wiDataLenAlign] */
    CopyInput(blockPara_.ncNum, blockPara_.hiDataLen, blockPara_.wiDataLen, blockPara_.xOffset);
    for (int64_t curIdx = startBlockIdx_; curIdx < endBlockIdx_ - 1; curIdx++) {
        int64_t ncIdx = blockPara_.ncIdx;
        int64_t hoIdx = blockPara_.hoIdx;
        int64_t woIdx = blockPara_.woIdx;
        int64_t ncNum = blockPara_.ncNum;
        int64_t hoNum = blockPara_.hoNum;
        int64_t woNum = blockPara_.woNum;

        int64_t hiDataLen = blockPara_.hiDataLen;
        int64_t wiDataLen = blockPara_.wiDataLen;
        int64_t xOffset = blockPara_.xOffset;

        /* outshape: [hiDataLen, wiDataLenAlign, vl] */
        TransInput(ncNum, hiDataLen, wiDataLen);

        // 提前搬运下一轮数据
        CalInputBlockPara(curIdx + 1, blockPara_);
        CopyInput(blockPara_.ncNum, blockPara_.hiDataLen, blockPara_.wiDataLen, blockPara_.xOffset);

        /* outshape: [woNumAlign, hiDataLen, vl] */
        PoolOnW(hiDataLen, wiDataLen, woIdx, woNum);

        /* outshape: [hoNum, woNumAlign, vl] */
        PoolOnH(hiDataLen, woNum, hoIdx, hoNum);

        int64_t yOffset = ncIdx * tilingData_->ncFactor * outHW_ + hoIdx * tilingData_->hoFactor * tilingData_->wOut +
                          woIdx * tilingData_->woFactor;
        /* outshape: [vl, hoNum, woNumAlign] */
        TransOut(hoNum, woNum);
        CopyOut(ncNum, hoNum, woNum, yOffset);
    }

    // 最后一个块直接处理
    TransInput(blockPara_.ncNum, blockPara_.hiDataLen, blockPara_.wiDataLen);
    PoolOnW(blockPara_.hiDataLen, blockPara_.wiDataLen, blockPara_.woIdx, blockPara_.woNum);
    PoolOnH(blockPara_.hiDataLen, blockPara_.woNum, blockPara_.hoIdx, blockPara_.hoNum);
    int64_t yOffset = blockPara_.ncIdx * tilingData_->ncFactor * outHW_ +
                      blockPara_.hoIdx * tilingData_->hoFactor * tilingData_->wOut +
                      blockPara_.woIdx * tilingData_->woFactor;
    TransOut(blockPara_.hoNum, blockPara_.woNum);
    CopyOut(blockPara_.ncNum, blockPara_.hoNum, blockPara_.woNum, yOffset);
}
} // namespace AdaptivePool2dSmallKernelNamespace
#endif // ADAPTIVE_AVG_POOL2D_SMALL_KERNEL_H_
