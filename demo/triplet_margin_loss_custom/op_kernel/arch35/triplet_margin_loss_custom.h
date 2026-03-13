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
 * \file triplet_margin_loss_custom.h
 * \brief
 */
#ifndef __TRIPLET_MARGIN_LOSS_CUSTOM_H__
#define __TRIPLET_MARGIN_LOSS_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "triplet_margin_loss_custom_tiling_data.h"
#include "triplet_margin_loss_custom_tiling_key.h"

namespace NsTripletMarginLossCustom {

using namespace AscendC;

constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
constexpr uint32_t BUFFER_NUM = 1;

template <typename T>
class TripletMarginLossCustom {
public:
    __aicore__ inline TripletMarginLossCustom() {}

    __aicore__ inline void Init(
        GM_ADDR anchor_ptr, GM_ADDR positive_ptr, GM_ADDR negative_ptr,
        GM_ADDR output_ptr, GM_ADDR workspace_ptr,
        const TripletMarginLossCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t row);
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();
    __aicore__ inline void CopyIn2();
    __aicore__ inline void Compute2();
    __aicore__ inline void CopyOut2();

    // VFCompute 辅助函数
    __aicore__ inline void VFComputeDistSq(
        const AscendC::LocalTensor<T>& srcA,
        const AscendC::LocalTensor<T>& srcB,
        const AscendC::LocalTensor<T>& dstBuf,
        uint32_t D);
    __aicore__ inline void VFComputeLoss(
        const AscendC::LocalTensor<T>& dapLocal,
        const AscendC::LocalTensor<T>& danLocal,
        const AscendC::LocalTensor<T>& sumLocal);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueAnchor;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePositive;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueNegative;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> workspaceInQueue;
    TBuf<QuePosition::VECCALC> dapBuf;
    TBuf<QuePosition::VECCALC> danBuf;
    TBuf<QuePosition::VECCALC> sumBuf;

    GlobalTensor<T> anchorGm;
    GlobalTensor<T> positiveGm;
    GlobalTensor<T> negativeGm;
    GlobalTensor<T> outputGm;
    GlobalTensor<T> workspaceGm;

    uint32_t usedCoreNum;
    uint32_t N;
    uint32_t D;
    uint32_t rowsPerCore;
    float margin;
    uint32_t swapFlag;
    uint32_t reductionMode;
    uint32_t programId;
};

// ============================================================================
// Init
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::Init(
    GM_ADDR anchor_ptr, GM_ADDR positive_ptr, GM_ADDR negative_ptr,
    GM_ADDR output_ptr, GM_ADDR workspace_ptr,
    const TripletMarginLossCustomTilingData* tiling_data)
{
    this->usedCoreNum = tiling_data->usedCoreNum;
    this->N = tiling_data->N;
    this->D = tiling_data->D;
    this->rowsPerCore = tiling_data->rowsPerCore;
    this->margin = tiling_data->margin;
    this->swapFlag = tiling_data->swapFlag;
    this->reductionMode = tiling_data->reductionMode;
    this->programId = AscendC::GetBlockIdx();

    uint32_t coreRowStart = this->programId * this->rowsPerCore;
    uint32_t coreElemStart = coreRowStart * this->D;
    uint32_t totalCoreElems = this->rowsPerCore * this->D;

    anchorGm.SetGlobalBuffer((__gm__ T*)anchor_ptr + coreElemStart, totalCoreElems);
    positiveGm.SetGlobalBuffer((__gm__ T*)positive_ptr + coreElemStart, totalCoreElems);
    negativeGm.SetGlobalBuffer((__gm__ T*)negative_ptr + coreElemStart, totalCoreElems);
    outputGm.SetGlobalBuffer((__gm__ T*)output_ptr, 1);
    workspaceGm.SetGlobalBuffer((__gm__ T*)workspace_ptr, this->usedCoreNum);

    pipe.InitBuffer(inQueueAnchor, 1, this->D * sizeof(T));
    pipe.InitBuffer(inQueuePositive, 1, this->D * sizeof(T));
    pipe.InitBuffer(inQueueNegative, 1, this->D * sizeof(T));
    pipe.InitBuffer(outQueue, 1, VL_FP32 * sizeof(T));
    pipe.InitBuffer(workspaceInQueue, 1, this->usedCoreNum * sizeof(T));
    pipe.InitBuffer(dapBuf, VL_FP32 * sizeof(T));
    pipe.InitBuffer(danBuf, VL_FP32 * sizeof(T));
    pipe.InitBuffer(sumBuf, VL_FP32 * sizeof(T));
}

// ============================================================================
// VFComputeDistSq: 计算两向量差的平方和，再开方，结果存入 dstBuf[0]
// d = sqrt(sum((srcA - srcB)^2))
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::VFComputeDistSq(
    const AscendC::LocalTensor<T>& srcA,
    const AscendC::LocalTensor<T>& srcB,
    const AscendC::LocalTensor<T>& dstBuf,
    uint32_t dimD)
{
    uint16_t vecLoops = static_cast<uint16_t>(dimD / VL_FP32);

    __local_mem__ T* ptrA = (__local_mem__ T*)srcA.GetPhyAddr();
    __local_mem__ T* ptrB = (__local_mem__ T*)srcB.GetPhyAddr();
    __local_mem__ T* ptrDst = (__local_mem__ T*)dstBuf.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> regA;
        AscendC::MicroAPI::RegTensor<T> regB;
        AscendC::MicroAPI::RegTensor<T> regDiff;
        AscendC::MicroAPI::RegTensor<T> regAcc;

        // 初始化累加器为 0
        AscendC::MicroAPI::Duplicate(regAcc, static_cast<T>(0));

        AscendC::MicroAPI::MaskReg maskAll =
            AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

        for (uint16_t j = 0; j < vecLoops; ++j) {
            AscendC::MicroAPI::DataCopy(regA, (__local_mem__ T*)ptrA + j * VL_FP32);
            AscendC::MicroAPI::DataCopy(regB, (__local_mem__ T*)ptrB + j * VL_FP32);
            AscendC::MicroAPI::Sub<T>(regDiff, regA, regB, maskAll);
            AscendC::MicroAPI::Mul<T>(regDiff, regDiff, regDiff, maskAll);
            AscendC::MicroAPI::Add<T>(regAcc, regAcc, regDiff, maskAll);
        }

        // 向量内规约求和
        AscendC::MicroAPI::ReduceSum(regAcc, regAcc, maskAll);

        // 开方
        AscendC::MicroAPI::MaskReg maskVL1 =
            AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::VL1>();
        AscendC::MicroAPI::Sqrt(regAcc, regAcc, maskVL1);

        // 存储到 dstBuf[0]
        AscendC::MicroAPI::DataCopy((__local_mem__ T*)ptrDst, regAcc, maskVL1);
    }
}

// ============================================================================
// VFComputeLoss: loss = max(0, d_ap - d_an + margin)，累加到 sumLocal[0]
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::VFComputeLoss(
    const AscendC::LocalTensor<T>& dapLocal,
    const AscendC::LocalTensor<T>& danLocal,
    const AscendC::LocalTensor<T>& sumLocal)
{
    __local_mem__ T* ptrDap = (__local_mem__ T*)dapLocal.GetPhyAddr();
    __local_mem__ T* ptrDan = (__local_mem__ T*)danLocal.GetPhyAddr();
    __local_mem__ T* ptrSum = (__local_mem__ T*)sumLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> regDap;
        AscendC::MicroAPI::RegTensor<T> regDan;
        AscendC::MicroAPI::RegTensor<T> regLoss;
        AscendC::MicroAPI::RegTensor<T> regSum;

        AscendC::MicroAPI::MaskReg maskVL1 =
            AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::VL1>();

        // 加载 d_ap 和 d_an
        AscendC::MicroAPI::DataCopy(regDap, (__local_mem__ T*)ptrDap);
        AscendC::MicroAPI::DataCopy(regDan, (__local_mem__ T*)ptrDan);

        // loss = d_ap - d_an + margin
        AscendC::MicroAPI::Sub<T>(regLoss, regDap, regDan, maskVL1);
        AscendC::MicroAPI::Adds(regLoss, regLoss, this->margin, maskVL1);

        // clamp: loss = max(0, loss)
        AscendC::MicroAPI::Maxs(regLoss, regLoss, static_cast<T>(0), maskVL1);

        // 累加到核内 sum
        AscendC::MicroAPI::DataCopy(regSum, (__local_mem__ T*)ptrSum);
        AscendC::MicroAPI::Add<T>(regSum, regSum, regLoss, maskVL1);
        AscendC::MicroAPI::DataCopy((__local_mem__ T*)ptrSum, regSum, maskVL1);
    }
}

// ============================================================================
// CopyIn: 加载第 row 行的 anchor、positive、negative
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::CopyIn(uint32_t row)
{
    AscendC::LocalTensor<T> anchorLocal = inQueueAnchor.AllocTensor<T>();
    AscendC::LocalTensor<T> positiveLocal = inQueuePositive.AllocTensor<T>();
    AscendC::LocalTensor<T> negativeLocal = inQueueNegative.AllocTensor<T>();

    AscendC::DataCopyPad(anchorLocal, anchorGm[row * this->D],
        AscendC::DataCopyParams{1, static_cast<uint16_t>(this->D * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    AscendC::DataCopyPad(positiveLocal, positiveGm[row * this->D],
        AscendC::DataCopyParams{1, static_cast<uint16_t>(this->D * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    AscendC::DataCopyPad(negativeLocal, negativeGm[row * this->D],
        AscendC::DataCopyParams{1, static_cast<uint16_t>(this->D * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});

    inQueueAnchor.EnQue(anchorLocal);
    inQueuePositive.EnQue(positiveLocal);
    inQueueNegative.EnQue(negativeLocal);
}

// ============================================================================
// Compute: 计算一行的 loss
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::Compute()
{
    AscendC::LocalTensor<T> anchorLocal = inQueueAnchor.DeQue<T>();
    AscendC::LocalTensor<T> positiveLocal = inQueuePositive.DeQue<T>();
    AscendC::LocalTensor<T> negativeLocal = inQueueNegative.DeQue<T>();
    AscendC::LocalTensor<T> dapLocal = dapBuf.Get<T>();
    AscendC::LocalTensor<T> danLocal = danBuf.Get<T>();
    AscendC::LocalTensor<T> sumLocal = sumBuf.Get<T>();

    // 计算 d_ap = sqrt(sum((anchor - positive)^2))
    VFComputeDistSq(anchorLocal, positiveLocal, dapLocal, this->D);

    // 计算 d_an = sqrt(sum((anchor - negative)^2))
    VFComputeDistSq(anchorLocal, negativeLocal, danLocal, this->D);

    // 如果 swap=1，计算 d_pn 并更新 d_an = min(d_an, d_pn)
    if (this->swapFlag == 1) {
        // 复用 dapLocal 作为 d_pn 的临时存储（d_ap 已经不再需要了...不对，后面还需要）
        // 我们需要一个临时缓冲区来存 d_pn。用 outQueue 的 buffer 临时做
        // 直接在 VFCompute 中计算 d_pn 并与 d_an 比较
        __local_mem__ T* ptrP = (__local_mem__ T*)positiveLocal.GetPhyAddr();
        __local_mem__ T* ptrN = (__local_mem__ T*)negativeLocal.GetPhyAddr();
        __local_mem__ T* ptrDan = (__local_mem__ T*)danLocal.GetPhyAddr();
        uint16_t vecLoops = static_cast<uint16_t>(this->D / VL_FP32);

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T> regP;
            AscendC::MicroAPI::RegTensor<T> regN;
            AscendC::MicroAPI::RegTensor<T> regDiff;
            AscendC::MicroAPI::RegTensor<T> regAccPn;

            AscendC::MicroAPI::Duplicate(regAccPn, static_cast<T>(0));

            AscendC::MicroAPI::MaskReg maskAll =
                AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

            for (uint16_t j = 0; j < vecLoops; ++j) {
                AscendC::MicroAPI::DataCopy(regP, (__local_mem__ T*)ptrP + j * VL_FP32);
                AscendC::MicroAPI::DataCopy(regN, (__local_mem__ T*)ptrN + j * VL_FP32);
                AscendC::MicroAPI::Sub<T>(regDiff, regP, regN, maskAll);
                AscendC::MicroAPI::Mul<T>(regDiff, regDiff, regDiff, maskAll);
                AscendC::MicroAPI::Add<T>(regAccPn, regAccPn, regDiff, maskAll);
            }

            AscendC::MicroAPI::ReduceSum(regAccPn, regAccPn, maskAll);

            AscendC::MicroAPI::MaskReg maskVL1 =
                AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::VL1>();
            AscendC::MicroAPI::Sqrt(regAccPn, regAccPn, maskVL1);

            // 加载 d_an，取 min(d_an, d_pn)
            AscendC::MicroAPI::RegTensor<T> regDan;
            AscendC::MicroAPI::DataCopy(regDan, (__local_mem__ T*)ptrDan);
            AscendC::MicroAPI::Min<T>(regDan, regDan, regAccPn, maskVL1);
            AscendC::MicroAPI::DataCopy((__local_mem__ T*)ptrDan, regDan, maskVL1);
        }
    }

    // 计算 loss = max(0, d_ap - d_an + margin) 并累加
    VFComputeLoss(dapLocal, danLocal, sumLocal);

    inQueueAnchor.FreeTensor(anchorLocal);
    inQueuePositive.FreeTensor(positiveLocal);
    inQueueNegative.FreeTensor(negativeLocal);
}

// ============================================================================
// CopyOut: 将核内 sum 写入 workspace[pid]
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::CopyOut()
{
    PipeBarrier<PIPE_ALL>();
    AscendC::LocalTensor<T> sumLocal = sumBuf.Get<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
    AscendC::DataCopyPad(workspaceGm[this->programId], sumLocal, copyParams);
}

// ============================================================================
// CopyIn2: 核0 加载所有核的局部 sum
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::CopyIn2()
{
    AscendC::LocalTensor<T> workspaceLocal = workspaceInQueue.AllocTensor<T>();
    AscendC::DataCopyPad(workspaceLocal, workspaceGm[0],
        AscendC::DataCopyParams{1, static_cast<uint16_t>(this->usedCoreNum * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    workspaceInQueue.EnQue(workspaceLocal);
}

// ============================================================================
// Compute2: 使用 MicroAPI 规约求和并根据 reduction 模式处理
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::Compute2()
{
    AscendC::LocalTensor<T> workspaceLocal = workspaceInQueue.DeQue<T>();
    AscendC::LocalTensor<T> outputLocal = outQueue.AllocTensor<T>();

    __local_mem__ T* wsSrc = (__local_mem__ T*)workspaceLocal.GetPhyAddr();
    __local_mem__ T* outDst = (__local_mem__ T*)outputLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> wsReg;
        AscendC::MicroAPI::RegTensor<T> totalReg;
        AscendC::MicroAPI::RegTensor<T> nReg;
        AscendC::MicroAPI::MaskReg pMask;

        // 加载所有核的 partial sum
        uint32_t sreg0 = usedCoreNum;
        pMask = AscendC::MicroAPI::UpdateMask<T>(sreg0);
        AscendC::MicroAPI::DataCopy(wsReg, (__local_mem__ T*)wsSrc);

        // 对所有核的 partial sum 求和
        AscendC::MicroAPI::ReduceSum(totalReg, wsReg, pMask);

        // 根据 reduction_mode 处理: mean 除以 N, sum 不除
        AscendC::MicroAPI::MaskReg pOne =
            AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::VL1>();

        AscendC::MicroAPI::Duplicate(nReg, static_cast<T>(N));
        uint16_t meanFlag = static_cast<uint16_t>(1 - reductionMode);
        for (uint16_t i = 0; i < meanFlag; ++i) {
            AscendC::MicroAPI::Div<T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(totalReg, totalReg, nReg, pOne);
        }

        // 写回 UB
        AscendC::MicroAPI::DataCopy((__local_mem__ T*)outDst, totalReg, pOne);
    }

    workspaceInQueue.FreeTensor(workspaceLocal);
    outQueue.EnQue(outputLocal);
}

// ============================================================================
// CopyOut2: 写出最终标量 loss
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::CopyOut2()
{
    AscendC::LocalTensor<T> outputLocal = outQueue.DeQue<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
    AscendC::DataCopyPad(outputGm[0], outputLocal, copyParams);

    outQueue.FreeTensor(outputLocal);
}

// ============================================================================
// Process: 主流程
// ============================================================================
template <typename T>
__aicore__ inline void TripletMarginLossCustom<T>::Process()
{
    // 初始化核内 sum 为 0
    AscendC::LocalTensor<T> sumLocal = sumBuf.Get<T>();
    sumLocal.SetValue(0, static_cast<T>(0));

    // Phase 1: 每个核处理自己的行
    for (uint32_t row = 0; row < this->rowsPerCore; ++row) {
        CopyIn(row);
        Compute();
    }

    // 将核内 sum 写入 workspace
    CopyOut();

    // 全核同步
    AscendC::SyncAll();

    // Phase 2: 核0 聚合
    if (this->programId == 0) {
        CopyIn2();
        Compute2();
        CopyOut2();
    }
}

} // namespace NsTripletMarginLossCustom
#endif // __TRIPLET_MARGIN_LOSS_CUSTOM_H__
