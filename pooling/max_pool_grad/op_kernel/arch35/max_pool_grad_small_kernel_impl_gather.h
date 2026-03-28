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
 * \file max_pool_grad_small_kernel_impl_gather.h
 * \brief
 */
#ifndef MAX_POOL_GRAD_SMALL_KERNEL_IMPL_GATHER_H
#define MAX_POOL_GRAD_SMALL_KERNEL_IMPL_GATHER_H

#include "max_pool_grad_small_kernel_gather.h"
#include "max_pool_grad_small_kernel.h"

namespace MaxPoolGradSmallKernelNameSpace {

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlign(
    MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, TYPE_ARGMAX left, TYPE_ARGMAX wInput,
    TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg, int32_t ncInputOffset)
{
    MicroAPI::RegTensor<TYPE_ARGMAX> hIndexReg;
    MicroAPI::RegTensor<int32_t> constReg;
    MicroAPI::RegTensor<int32_t> divResultReg;
    MicroAPI::RegTensor<TYPE_ARGMAX> divResultRegUnpack;
    MicroAPI::RegTensor<TYPE_ARGMAX> wIndexReg;
    MicroAPI::RegTensor<int32_t> wIndexRegUnpack;
    MicroAPI::RegTensor<TYPE_ARGMAX> zeroReg;
    MicroAPI::MaskReg negInfMask;
    MicroAPI::MaskReg allMaskB32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg allMaskT2 = MicroAPI::CreateMask<TYPE_ARGMAX, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(constReg, static_cast<int32_t>(wStrideOffset));
    MicroAPI::Adds(srcReg, srcReg, -ncInputOffset, allMaskB32);
    MicroAPI::Div(divResultReg, srcReg, constReg, allMaskB32);
    MicroAPI::Mul(divResultReg, divResultReg, constReg, allMaskB32);
    MicroAPI::Sub(wIndexRegUnpack, srcReg, divResultReg, allMaskB32);
    if constexpr (std::is_same<TYPE_ARGMAX, int64_t>::value) {
        MicroAPI::UnPack(divResultRegUnpack, divResultReg);
        MicroAPI::UnPack(wIndexReg, wIndexRegUnpack);
        MicroAPI::Adds(hIndexReg, divResultRegUnpack, hIndexBase, allMaskT2);
        MicroAPI::Adds(wIndexReg, wIndexReg, left, allMaskT2);
    } else {
        MicroAPI::Adds(hIndexReg, divResultReg, hIndexBase, allMaskB32);
        MicroAPI::Adds(wIndexReg, wIndexRegUnpack, left, allMaskB32);
    }
    if (IS_PAD) {
        MicroAPI::Compare<TYPE_ARGMAX, CMPMODE::LT>(negInfMask, hIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(hIndexReg, zeroReg, hIndexReg, negInfMask);
        MicroAPI::Compare<TYPE_ARGMAX, CMPMODE::LT>(negInfMask, wIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(wIndexReg, zeroReg, wIndexReg, negInfMask);
    }
    MicroAPI::Muls(hIndexReg, hIndexReg, wInput, allMaskT2);
    MicroAPI::Add(dstReg, hIndexReg, wIndexReg, allMaskT2);
    return;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ProcessW(
    __local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset, uint16_t wStrideOffset, uint16_t hInputActualPad,
    MicroAPI::RegTensor<int32_t>& indexReg, uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem,
    MicroAPI::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation, uint32_t wDilation)
{
    MicroAPI::RegTensor<int32_t> indexWithOffset;
    MicroAPI::RegTensor<TYPE_ORIG_X> calcReg;
    MicroAPI::RegTensor<int32_t> calcMaxIndexReg;
    uint32_t maskCount = repeatElem;
    MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg gatherMask = MicroAPI::UpdateMask<TYPE_ORIG_X>(maskCount);
    MicroAPI::RegTensor<TYPE_ORIG_X> maxReg;
    MicroAPI::MaskReg neMask;
    MicroAPI::MaskReg gtMask;
    MicroAPI::MaskReg tmpMask;
    MicroAPI::UnalignReg u0;

    SetNegInfReg<TYPE_ORIG_X>(maxReg);

    MicroAPI::Adds(maxIndexReg, indexReg, hOffset, allMaskU32);
    MicroAPI::MaskReg allMaskT1 = MicroAPI::CreateMask<TYPE_ORIG_X, MicroAPI::MaskPattern::ALL>();
    for (int32_t hIndex = 0; hIndex < hKernel; hIndex++) {
        for (int32_t wIndex = 0; wIndex < wKernel; wIndex++) {
            MicroAPI::Adds(
                indexWithOffset, indexReg, hOffset + hIndex * hDilation * wStrideOffset + wIndex * wDilation,
                allMaskU32);
            MicroAPI::DataCopyGather(calcReg, computeAddr, indexWithOffset, gatherMask);
            MicroAPI::Compare(neMask, calcReg, maxReg, allMaskT1);
            MicroAPI::Select(maxReg, calcReg, maxReg, neMask);
            MicroAPI::MaskAnd(gtMask, neMask, gatherMask, allMaskT1);
            MicroAPI::Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlignNc(
    MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t hInputActualPad, TYPE_ARGMAX left,
    TYPE_ARGMAX wInput, TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg,
    int32_t ncInputOffset, int32_t ncOutputCount, int32_t inputNcSize)
{
    MicroAPI::RegTensor<TYPE_ARGMAX> hIndexReg;
    MicroAPI::RegTensor<TYPE_ARGMAX> wIndexReg;
    MicroAPI::RegTensor<int32_t> constReg;
    MicroAPI::RegTensor<int32_t> t3Reg;
    MicroAPI::RegTensor<int32_t> divResultReg;
    MicroAPI::RegTensor<TYPE_ARGMAX> divResultRegUnpack;
    MicroAPI::RegTensor<int32_t> wIndexRegUnpack;
    MicroAPI::RegTensor<TYPE_ARGMAX> zeroReg;
    MicroAPI::MaskReg negInfMask;
    MicroAPI::MaskReg allMaskB32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg allMaskT2 = MicroAPI::CreateMask<TYPE_ARGMAX, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(constReg, static_cast<int32_t>(wStrideOffset));
    MicroAPI::Duplicate(t3Reg, static_cast<int32_t>(wStrideOffset * hInputActualPad));
    MicroAPI::Duplicate(zeroReg, static_cast<TYPE_ARGMAX>(0));

    MicroAPI::RegTensor<int32_t> ncInputOffsetReg;
    MicroAPI::RegTensor<int32_t> ncReg;
    MicroAPI::RegTensor<int32_t> hwReg;
    MicroAPI::RegTensor<int32_t> tempReg;
    MicroAPI::Arange(ncReg, 0);
    MicroAPI::Duplicate(tempReg, ncOutputCount);
    MicroAPI::Div(ncReg, ncReg, tempReg, allMaskB32);
    MicroAPI::Muls(ncInputOffsetReg, ncReg, inputNcSize, allMaskB32);
    MicroAPI::Muls(tempReg, ncReg, inputNcSize, allMaskB32);
    MicroAPI::Sub(hwReg, srcReg, tempReg, allMaskB32);

    MicroAPI::Adds(hwReg, hwReg, -ncInputOffset, allMaskB32);
    MicroAPI::Div(divResultReg, hwReg, constReg, allMaskB32);
    MicroAPI::Mul(tempReg, divResultReg, constReg, allMaskB32);
    MicroAPI::Sub(wIndexRegUnpack, hwReg, tempReg, allMaskB32);

    if constexpr (std::is_same<TYPE_ARGMAX, int64_t>::value) {
        MicroAPI::UnPack(divResultRegUnpack, divResultReg);
        MicroAPI::UnPack(wIndexReg, wIndexRegUnpack);
        MicroAPI::Adds(hIndexReg, divResultRegUnpack, hIndexBase, allMaskT2);
        MicroAPI::Adds(wIndexReg, wIndexReg, left, allMaskT2);
    } else {
        MicroAPI::Adds(hIndexReg, divResultReg, hIndexBase, allMaskB32);
        MicroAPI::Adds(wIndexReg, wIndexRegUnpack, left, allMaskB32);
    }

    if (IS_PAD) {
        MicroAPI::Compare<TYPE_ARGMAX, CMPMODE::LT>(negInfMask, hIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(hIndexReg, zeroReg, hIndexReg, negInfMask);
        MicroAPI::Compare<TYPE_ARGMAX, CMPMODE::LT>(negInfMask, wIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(wIndexReg, zeroReg, wIndexReg, negInfMask);
    }

    MicroAPI::Muls(hIndexReg, hIndexReg, wInput, allMaskT2);
    MicroAPI::Add(dstReg, hIndexReg, wIndexReg, allMaskT2);
    MicroAPI::Add(dstReg, dstReg, ncInputOffsetReg, allMaskT2);
    return;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::SingleRowGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    int64_t wArgmaxActual = wArgmaxActual_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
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
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<int32_t> indexReg;
                MicroAPI::RegTensor<int32_t> maxIndexReg;
                MicroAPI::RegTensor<int32_t> wIndexReg;
                MicroAPI::RegTensor<TYPE_ARGMAX> dstReg;
                MicroAPI::RegTensor<TYPE_ORIG_X> maxReg;
                MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();

                for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset =
                            (wBatchIdx + wRepeatIdx * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
                             highArgmaxOffset);
                        GenInitial1DIndices(indexReg, wProBatchSize);
                        MicroAPI::Adds(indexReg, indexReg, offset, allMaskU32);
                        int32_t hOffset = curHIndex * wOutput + curWIndex;
                        ProcessW(
                            computeAddr, hOffset, wStrideH_, hInputActualPad_, indexReg, kernelH_, kernelW_, 1,
                            maxIndexReg, dilationH_, dilationW_);
                    }
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    uint32_t offset =
                        (wBatchIdx + repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
                         highArgmaxOffset);
                    GenInitial1DIndices(indexReg, wProBatchSize);
                    MicroAPI::Adds(indexReg, indexReg, offset, allMaskU32);
                    int32_t hOffset = curHIndex * wOutput + curWIndex;
                    ProcessW(
                        computeAddr, hOffset, wStrideH_, hInputActualPad_, indexReg, kernelH_, kernelW_, 1, maxIndexReg,
                        dilationH_, dilationW_);
                }
            }
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::MultiRowGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    int64_t wArgmaxActual = wArgmaxActual_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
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

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int32_t> indexReg;
            MicroAPI::RegTensor<int32_t> maxIndexReg;
            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
                        GenInitial2DIndices(indexReg, wProBatchSize, hProBatchSize, wArgmaxAligned, wFullBatchCount);
                        MicroAPI::Adds(indexReg, indexReg, offset, allMaskU32);
                        int32_t hOffset = curHIndex * wOutput + curWIndex;
                        ProcessW(
                            computeAddr, hOffset, wStrideH_, hInputActualPad_, indexReg, kernelH_, kernelW_, 1,
                            maxIndexReg, dilationH_, dilationW_);
                    }
                }
            }
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::MultiNcGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    int64_t wArgmaxActual = wArgmaxActual_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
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

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int32_t> indexReg;
            MicroAPI::RegTensor<int32_t> maxIndexReg;

            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        TYPE_ARGMAX offset =
                            (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
                        GenInitial3DHighIndices(
                            indexReg, highOutputOffset, wProBatchSize, hProBatchSize, wArgmaxAligned, wFullBatchCount);
                        MicroAPI::Adds(indexReg, indexReg, offset, allMaskU32);
                        int32_t hOffset = curHIndex * wOutput + curWIndex;
                        ProcessW(
                            computeAddr, hOffset, wStrideH_, hInputActualPad_, indexReg, kernelH_, kernelW_, 1,
                            maxIndexReg, dilationH_, dilationW_);
                    }
                }
            }
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::DupBufferNegInf(
    __local_mem__ TYPE_ORIG_X* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail)
{
    for (uint16_t loopIdx = 0; loopIdx < loop; loopIdx++) {
        for (uint16_t tailIdx = 0; tailIdx < tail; tailIdx++) {
            dstAddr[loopIdx * repeatElm + tailIdx] = TYPE_ORIG_X(-1e30);
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CopyToCalcBuffer(
    __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr, uint16_t batch, uint16_t rows,
    uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcRowStride,
    uint32_t dstBatchStride, uint32_t dstRowStride, uint32_t dstRowOffset, uint32_t dstColOffset)
{
    for (uint16_t batchIdx = 0; batchIdx < batch; batchIdx++) {
        for (uint16_t rowIdx = 0; rowIdx < rows; rowIdx++) {
            for (uint16_t colIdx = 0; colIdx < loopCols; colIdx++) {
                uint32_t srcOffset = batchIdx * srcBatchStride + rowIdx * srcRowStride + colIdx * repeatElm;
                uint32_t dstOffset = batchIdx * dstBatchStride + (rowIdx + dstRowOffset) * dstRowStride +
                                     colIdx * repeatElm + dstColOffset;
                for (uint32_t elmIdx = 0; elmIdx < repeatElm; elmIdx++) {
                    dstAddr[dstOffset + elmIdx] = srcAddr[srcOffset + elmIdx];
                }
            }
            if (tailCols > 0) {
                uint32_t srcOffset = batchIdx * srcBatchStride + rowIdx * srcRowStride + loopCols * repeatElm;
                uint32_t dstOffset = batchIdx * dstBatchStride + (rowIdx + dstRowOffset) * dstRowStride +
                                     loopCols * repeatElm + dstColOffset;
                for (uint32_t elmIdx = 0; elmIdx < tailCols; elmIdx++) {
                    dstAddr[dstOffset + elmIdx] = srcAddr[srcOffset + elmIdx];
                }
            }
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::DupAndCopyToCalcBuffer(
    __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr)
{
    uint32_t wInputPadActualAlign =
        CeilDivision(wInputActualPad_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
    uint32_t wOutputActualAlign = CeilDivision(wOutputActual_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
    uint16_t hPad = topOffsetToInputTop_;
    uint16_t wPad = leftOffsetToInputLeft_;
    uint16_t hRows = hInputActualNoPad_;
    uint16_t wCols = wInputActualNoPad_;
    uint16_t highAxis = highAxisActual_;
    uint32_t srcBatchStride =
        hInputActualNoPad_ * CeilDivision(wInputActualNoPad_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
    uint32_t dstBatchStride = (hRows + hPad + downOffsetToInputDown_) * wInputPadActualAlign;
    uint32_t srcRowStride = CeilDivision(wInputActualNoPad_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
    uint32_t dstRowStride = wInputPadActualAlign;
    uint32_t repeatElm = MAX_DATA_NUM_IN_ONE_BLOCK;
    uint16_t loopCols = wCols / repeatElm;
    uint16_t tailCols = wCols % repeatElm;

    DupBufferNegInf(
        dstAddr, repeatElm, highAxis * (hRows + hPad + downOffsetToInputDown_) * (wInputPadActualAlign / repeatElm),
        repeatElm);
    CopyToCalcBuffer(
        dstAddr, srcAddr, highAxis, hRows, loopCols, tailCols, repeatElm, srcBatchStride, srcRowStride, dstBatchStride,
        dstRowStride, hPad, wPad);
}

} // namespace MaxPoolGradSmallKernelNameSpace
#endif // MAX_POOL_GRAD_SMALL_KERNEL_IMPL_GATHER_H
