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
 * \file max_pool_grad_small_kernel_impl_scatter.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_SMALL_KERNEL_IMPL_SCATTER_H
#define MAX_POOL_GRAD_SMALL_KERNEL_IMPL_SCATTER_H

#include "max_pool_grad_small_kernel_scatter.h"
#include "max_pool_grad_small_kernel.h"

namespace MaxPoolGradSmallKernelNameSpace {

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(TYPE_ORIG_X);
    LocalTensor<TYPE_ORIG_X> yLocal = outputQue_.AllocTensor<TYPE_ORIG_X>();
    Duplicate(yLocal, TYPE_ORIG_X(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
    return;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wArgmaxActual = wArgmaxActual_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    uint16_t wProBatchSize = curWProBatchSize_;
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(TYPE_ARGMAX);
    uint16_t repeatimes = wFullBatchCount / computeSizeT2;
    uint16_t wRemain = wArgmaxActual - repeatimes * wProBatchSize * computeSizeT2;
    uint32_t wRemainBatchCount = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;
    uint32_t one = 1;
    uint32_t all = computeSizeT2;
    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
        uint32_t highIndexOffset = highIdx * hArgmaxActual * wArgmaxActual;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
            {
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                    }
                    AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                    AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));
                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);
                    GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize);
                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t offset =
                                (wBatchIdx + wRepeatIdx * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
                                 highArgmaxOffset);
                            uint32_t indexOffset =
                                (wBatchIdx + wRepeatIdx * computeSizeT2 * wProBatchSize + hIdx * wArgmaxActual +
                                 highIndexOffset);
                            AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                            DoSingleNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, all, wOutputConstReg,
                                curHIndex, curWIndex, hOutputActual, wOutputAligned, highOutputOffset, zeroConstReg,
                                wMaxReg, hMaxReg);
                        }
                    }
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                        }
                        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                        AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));
                        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);
                        GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize);
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t offset =
                                (wBatchIdx + repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
                                 highArgmaxOffset);
                            uint32_t indexOffset =
                                (wBatchIdx + repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxActual +
                                 highIndexOffset);
                            AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                            DoSingleNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, wRemainBatchCount,
                                wOutputConstReg, curHIndex, curWIndex, hOutputActual, wOutputAligned, highOutputOffset,
                                zeroConstReg, wMaxReg, hMaxReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t offset =
                                (wBatchIdx + wRemainBatchCount * wProBatchSize +
                                 repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned + highArgmaxOffset);
                            uint32_t indexOffset =
                                (wBatchIdx + wRemainBatchCount * wProBatchSize +
                                 repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxActual + highIndexOffset);
                            AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                            DoSingleNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, one, wOutputConstReg,
                                curHIndex, curWIndex, hOutputActual, wOutputAligned, highOutputOffset, zeroConstReg,
                                wMaxReg, hMaxReg);
                        }
                    }
                }
            }
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::multipleLineHwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    int64_t wOutput = wOutput_;

    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;

    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);

    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;

    int64_t wArgmaxAligned = wArgmaxAligned_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = hArgmaxActual_;

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;
    uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(TYPE_ARGMAX));

    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t blockOne = 1 * hConcurrentCount;
    uint32_t remainBatchOne = 1 * hRemainBatchCount;
    uint32_t remainTailOne = 1;
    uint32_t maskBlock = wFullBatchCount * hConcurrentCount;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount;
    uint32_t maskRemainTail = wFullBatchCount;
    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
        uint32_t highIndexOffset = highIdx * hArgmaxActual * wArgmaxActual;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial2DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxActual,
                wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual);
            GenInitial2DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize, hProBatchSize, wArgmaxAligned,
                wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne, hProBatchSize, wArgmaxAligned);

            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
                        TYPE_ARGMAX indexOffset =
                            (highIndexOffset + wBatchIdx + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                        DoSingleNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, maskBlock, wOutputConstReg,
                            curHIndex, curWIndex, hOutputActual, wOutputAligned, highOutputOffset, zeroConstReg,
                            wMaxReg, hMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        TYPE_ARGMAX indexOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount + highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                        DoSingleNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, blockOne, wOutputConstReg,
                            curHIndex, curWIndex, hOutputActual, wOutputAligned, highOutputOffset, zeroConstReg,
                            wMaxReg, hMaxReg);
                    }
                }
            }
        }

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial2DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxActual,
                wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual);
            GenInitial2DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize, hProBatchSize, wArgmaxAligned,
                wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne, hProBatchSize, wArgmaxAligned);

            for (uint16_t hIdx = blockConcurrentCount; hIdx < blockConcurrentCount + 1; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainBatchCount; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
                        TYPE_ARGMAX indexOffset =
                            (highIndexOffset + wBatchIdx + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                        DoSingleNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, maskRemainBatch,
                            wOutputConstReg, curHIndex, curWIndex, hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        TYPE_ARGMAX indexOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount + highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                        DoSingleNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, remainBatchOne,
                            wOutputConstReg, curHIndex, curWIndex, hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg);
                    }
                }
                for (uint16_t hProBatchIdx = hRemainBatchCount; hProBatchIdx < hRemainBatchCount + 1; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        TYPE_ARGMAX indexOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount + highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                        DoSingleNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, remainTailOne,
                            wOutputConstReg, curHIndex, curWIndex, hOutputActual, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg);
                    }
                }
            }
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::multipleLineProcessVF2(
    __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;
    uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(TYPE_ARGMAX));
    uint32_t hConcurrentCountAll = hFullBatchCount * hConcurrentCount;

    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t blockOne = 1 * hConcurrentCount;
    uint32_t remainBatchOne = 1 * hRemainBatchCount;
    uint32_t remainTailOne = 1;
    uint32_t maskBlock = wFullBatchCount * hConcurrentCount;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount;
    uint32_t maskRemainTail = wFullBatchCount;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
        uint32_t highIndexOffset = highIdx * hArgmaxActual * wArgmaxActual;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));
            AscendC::MicroAPI::RegTensor<T3> hwOutputConstReg;
            AscendC::MicroAPI::Duplicate(hwOutputConstReg, T3(wOutput * hOutputActual));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial2DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxActual,
                wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual);
            GenInitial2DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize, hProBatchSize, wArgmaxAligned,
                wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne, hProBatchSize, wArgmaxAligned);

            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
                        TYPE_ARGMAX indexOffset =
                            (highIndexOffset + wBatchIdx + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                        DoMulNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, maskBlock, wOutputConstReg,
                            curHIndex, curWIndex, wOutputAligned, highOutputOffset, hOutputActual, zeroConstReg,
                            hMaxReg, wMaxReg, hOutputActual * wArgmaxAligned, hArgmaxActual * wArgmaxActual, helpAddr);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        TYPE_ARGMAX indexOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount + highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                        DoMulNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, blockOne, wOutputConstReg,
                            curHIndex, curWIndex, wOutputAligned, highOutputOffset, hOutputActual, zeroConstReg,
                            hMaxReg, wMaxReg, hOutputActual * wArgmaxAligned, hArgmaxActual * wArgmaxActual, helpAddr);
                    }
                }
            }

            for (uint16_t hIdx = blockConcurrentCount; hIdx < blockConcurrentCount + 1; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainBatchCount; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
                        TYPE_ARGMAX indexOffset =
                            (highIndexOffset + wBatchIdx + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                        DoMulNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, maskRemainBatch,
                            wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset, hOutputActual,
                            zeroConstReg, hMaxReg, wMaxReg, hOutputActual * wArgmaxAligned,
                            hArgmaxActual * wArgmaxActual, helpAddr);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        TYPE_ARGMAX indexOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount + highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                        DoMulNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, remainBatchOne,
                            wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset, hOutputActual,
                            zeroConstReg, hMaxReg, wMaxReg, hOutputActual * wArgmaxAligned,
                            hArgmaxActual * wArgmaxActual, helpAddr);
                    }
                }
                for (uint16_t hProBatchIdx = hRemainBatchCount; hProBatchIdx < hRemainBatchCount + 1; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        TYPE_ARGMAX indexOffset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                             hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount + highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                        DoMulNCNchw<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, remainTailOne,
                            wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset, hOutputActual,
                            zeroConstReg, hMaxReg, wMaxReg, hOutputActual * wArgmaxAligned,
                            hArgmaxActual * wArgmaxActual, helpAddr);
                    }
                }
            }
        }
    }
}

} // namespace MaxPoolGradSmallKernelNameSpace
#endif // MAX_POOL_GRAD_SMALL_KERNEL_IMPL_SCATTER_H
