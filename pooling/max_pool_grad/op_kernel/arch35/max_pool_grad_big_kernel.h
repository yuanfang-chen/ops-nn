/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_GRAD_BIG_KERNEL_H_
#define MAX_POOL_GRAD_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"
#include "../inc/platform.h"
#include "max_pool_grad_backward_base.h"
#include "../../../max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_big_kernel.h"

namespace MaxPoolGradBigKernelNameSpace {
using namespace AscendC;
using MaxPoolGradNCHWTilingCommonData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using MaxPoolWithArgMaxV3BigKernel::CalcRealIndex;
using MaxPoolWithArgMaxV3BigKernel::DuplicateNegInf;
using MaxPoolWithArgMaxV3BigKernel::LoadOneElement;
using MaxPoolWithArgMaxV3BigKernel::LoadOneTensor;
using MaxPoolWithArgMaxV3BigKernel::ReduceMaxWithIndex;
using MaxPoolWithArgMaxV3BigKernel::StoreOneElement;

constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
constexpr int32_t BK_BUFFER_NUM = 2;

template <typename T1, typename T2, typename T3>
class MaxPoolGradBigKernel : public MaxPoolGradBackwardBaseNameSpace::MaxPoolGradBackwardBase<T1, T2, T3, 0> {
    using Base = MaxPoolGradBackwardBaseNameSpace::MaxPoolGradBackwardBase<T1, T2, T3, 0>;

public:
    __aicore__ inline MaxPoolGradBigKernel()
    {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR grad, GM_ADDR y, TPipe& pipeIn, const MaxPoolGradNCHWTilingCommonData& tilingData)
    {
        Base::ParseTilingData(tilingData);
        Base::blockIdx_ = GetBlockIdx();
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        Base::curCoreProcessNum_ =
            (Base::blockIdx_ + 1 == Base::usedCoreNum_) ? Base::tailCoreProcessNum_ : Base::normalCoreProcessNum_;
        xGm_.SetGlobalBuffer((__gm__ T1*)x);
        Base::gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
        Base::yGm_.SetGlobalBuffer((__gm__ T1*)y);

        inHW_ = Base::hOutput_ * Base::wOutput_;
        maxCount_ = Base::kernelH_ * Base::kernelW_;
        pipeIn.InitBuffer(inputQue_, BK_BUFFER_NUM, maxCount_ * sizeof(T1));
        pipeIn.InitBuffer(Base::outputQue_, BK_BUFFER_NUM, Base::outputBufferSize_);
        pipeIn.InitBuffer(Base::gradQue_, BK_BUFFER_NUM, Base::gradBufferSize_);
        pipeIn.InitBuffer(Base::argmaxBuf_, Base::argmaxBufferSize_);
        pipeIn.InitBuffer(Base::helpBuf_, HELP_BUFFER);
    }

    __aicore__ inline void Process()
    {
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }
        for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; loopNum++) {
            Base::ScalarCompute(loopNum);
            if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
                Base::ProcessNoArgmaxBlock();
                continue;
            }
            Base::CopyInGrad();
            Compute();
            Base::CopyOut();
        }
    }

private:
    TQue<QuePosition::VECIN, BK_BUFFER_NUM> inputQue_;
    GlobalTensor<T1> xGm_;
    int64_t inHW_ = 1;
    int64_t maxCount_ = 1;

    __aicore__ inline void Compute()
    {
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.Get<T2>();
        Duplicate(argmaxLocal, T2(0), Base::argmaxBufferSize_ / sizeof(T2));

        ForwardComputeArgmax();

        uint32_t calCount = Base::outputBufferSize_ / sizeof(computeType);
        LocalTensor<computeType> yLocal = Base::outputQue_.AllocTensor<computeType>();
        Duplicate(yLocal, computeType(0), calCount);

        LocalTensor<T1> gradLocal = Base::gradQue_.DeQue<T1>();
        __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
        __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        Base::BackwardCompute(yAddr, gradAddr, argmaxAddr);

        if constexpr (std::negation<std::is_same<T1, float>>::value) {
            Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
        }
        Base::outputQue_.EnQue(yLocal);
        Base::gradQue_.FreeTensor(gradLocal);
    }

    __aicore__ inline void ForwardComputeArgmax()
    {
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.Get<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        for (int64_t highIdx = 0; highIdx < Base::highAxisActual_; highIdx++) {
            int64_t ncOffset = Base::highAxisIndex_ * Base::highAxisInner_ + highIdx;
            for (int64_t hIdx = 0; hIdx < Base::hArgmaxActual_; hIdx++) {
                for (int64_t wIdx = 0; wIdx < Base::wArgmaxActual_; wIdx++) {
                    int64_t ho = Base::hArgmaxActualStart_ + hIdx;
                    int64_t wo = Base::wArgmaxActualStart_ + wIdx;

                    int64_t curOriginH = ho * Base::strideH_ - Base::padH_;
                    int64_t curOriginW = wo * Base::strideW_ - Base::padW_;
                    int64_t curkH = Base::kernelH_;
                    int64_t curkW = Base::kernelW_;

                    if (curOriginH < 0) {
                        curkH = curkH + curOriginH;
                        curOriginH = 0;
                    }
                    curkH = (curOriginH + curkH > Base::hOutput_) ? (Base::hOutput_ - curOriginH) : curkH;

                    if (curOriginW < 0) {
                        curkW = curkW + curOriginW;
                        curOriginW = 0;
                    }
                    curkW = (curOriginW + curkW > Base::wOutput_) ? (Base::wOutput_ - curOriginW) : curkW;

                    int64_t curOriginIndex = curOriginH * Base::wOutput_ + curOriginW;
                    int64_t curInOffset = ncOffset * inHW_ + curOriginIndex;

                    CopyInKernel(curInOffset, curkW, curkH);
                    ComputeSingleArgmax(argmaxAddr, curkH, curkW, curOriginIndex, highIdx, hIdx, wIdx);
                }
            }
        }
    }

    __aicore__ inline void CopyInKernel(int64_t offset, int64_t blockLen, int64_t blockCount)
    {
        LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
        DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
        DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = (Base::wOutput_ - blockLen) * sizeof(T1);
        extParams.dstStride = 0;
        DataCopyPad<T1, PaddingMode::Compact>(xLocal, xGm_[offset], extParams, padExtParams);
        inputQue_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeSingleArgmax(
        __local_mem__ T2* argmaxAddr, int64_t curkH, int64_t curkW, int64_t curOriginIndex, int64_t highIdx,
        int64_t hIdx, int64_t wIdx)
    {
        LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
        __local_mem__ T1* xLocalAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();

        int64_t dataCount = curkH * curkW;
        union {
            float f;
            unsigned int i;
        } minValue;
        minValue.i = FLOAT32_NEG_INF;

        constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(float);
        uint16_t repeatTimes = CeilDivision(dataCount, repeatElm);
        uint32_t num = repeatTimes * repeatElm;
        uint32_t padNum = num - dataCount;

        __VEC_SCOPE__
        {
            DuplicateNegInf<T1>(xLocalAddr, padNum, dataCount);
            MicroAPI::RegTensor<float> res;
            MicroAPI::RegTensor<int32_t> resIndex;
            MicroAPI::RegTensor<int32_t> index;
            MicroAPI::RegTensor<float> vd0;
            MicroAPI::MaskReg cmpMaskNanReg;
            MicroAPI::MaskReg cmpMaskReg;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            constexpr int32_t padIndex = -1;

            MicroAPI::Duplicate(resIndex, padIndex);
            MicroAPI::Duplicate(res, minValue.f);
            MicroAPI::Arange(index, 0);
            for (uint16_t i = 0; i < repeatTimes; i++) {
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(num);
                MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T1>(i, repeatElm);
                LoadOneTensor<T1>(xLocalAddr, vd0, p0, offset);
                MicroAPI::Compare<float, CMPMODE::NE>(cmpMaskNanReg, vd0, vd0, maskAll);
                MicroAPI::Compare<float, CMPMODE::GT>(cmpMaskReg, vd0, res, maskAll);
                MicroAPI::MaskXor(cmpMaskReg, cmpMaskReg, cmpMaskNanReg, maskAll);
                MicroAPI::Select(res, vd0, res, cmpMaskReg);
                MicroAPI::Select(resIndex, index, resIndex, cmpMaskReg);
                MicroAPI::Adds(index, index, repeatElm, maskAll);
            }
            ReduceMaxWithIndex<float>(res, index, res, resIndex, padIndex);

            MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MicroAPI::RegTensor<T2> realResIndex;
            CalcRealIndex<T2, false>(realResIndex, index, curkW, Base::wOutput_, curOriginIndex);

            int64_t bufferOffset =
                highIdx * Base::hArgmaxActual_ * Base::wArgmaxAligned_ + hIdx * Base::wArgmaxAligned_ + wIdx;
            StoreOneElement<T2, T2>(argmaxAddr, realResIndex, pregOne, bufferOffset);
        }
        inputQue_.FreeTensor(xLocal);
    }
};

} // namespace MaxPoolGradBigKernelNameSpace
#endif // MAX_POOL_GRAD_BIG_KERNEL_H_
