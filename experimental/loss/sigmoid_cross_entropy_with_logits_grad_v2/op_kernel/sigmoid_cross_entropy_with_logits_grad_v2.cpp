#include "sigmoid_cross_entropy_with_logits_grad_v2.h"
#include "sigmoid_cross_entropy_with_logits_grad_v2_tiling_key.h"
#include <type_traits>

using namespace AscendC;

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Init(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout,
    GM_ADDR gradient, GM_ADDR weight, GM_ADDR pos_weight,
    SigmoidCrossEntropyWithLogitsGradV2TilingData tiling)
{
    this->tiling = tiling;
    coreOffset = tiling.tileNum * tiling.tileLength * GetBlockIdx();
    uint32_t core_capacity = tiling.tileNum * tiling.tileLength;
    if (coreOffset >= tiling.totalLength) {
        coreLength = 0;
    } else {
        uint32_t remaining = tiling.totalLength - coreOffset;
        coreLength = (remaining < core_capacity) ? remaining : core_capacity;
    }

    predictGm.SetGlobalBuffer((__gm__ T*)predict + coreOffset, coreLength);
    targetGm.SetGlobalBuffer((__gm__ T*)target + coreOffset, coreLength);
    doutGm.SetGlobalBuffer((__gm__ T*)dout + coreOffset, coreLength);
    gradGm.SetGlobalBuffer((__gm__ T*)gradient + coreOffset, coreLength);

    if (tiling.has_weight) {
        uint32_t weight_gm_len = coreLength;
        __gm__ T* weight_base = (__gm__ T*)weight;
        if (tiling.bcast_mode_weight == 1) {
            weight_gm_len = 1;
        } else if (tiling.bcast_mode_weight == 2) {
            weight_gm_len = tiling.bcast_vec_len_weight;
        } else {
            weight_base = (__gm__ T*)weight + coreOffset;
        }
        weightGm.SetGlobalBuffer(weight_base, weight_gm_len);
    }

    if (tiling.has_pos_weight) {
        uint32_t pos_weight_gm_len = coreLength;
        __gm__ T* pos_weight_base = (__gm__ T*)pos_weight;
        if (tiling.bcast_mode_pos == 1) {
            pos_weight_gm_len = 1;
        } else if (tiling.bcast_mode_pos == 2) {
            pos_weight_gm_len = tiling.bcast_vec_len_pos;
        } else {
            pos_weight_base = (__gm__ T*)pos_weight + coreOffset;
        }
        posWeightGm.SetGlobalBuffer(pos_weight_base, pos_weight_gm_len);
    }

    pipe.InitBuffer(inQueuePredict, BUFFER_NUM, tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueDout, BUFFER_NUM, tiling.tileLength * sizeof(T));

    if (tiling.has_weight) {
        pipe.InitBuffer(inQueueWeight, BUFFER_NUM, tiling.tileLength * sizeof(T));
    }
    if (tiling.has_pos_weight) {
        pipe.InitBuffer(inQueuePosWeight, BUFFER_NUM, tiling.tileLength * sizeof(T));
    }

    pipe.InitBuffer(outQueueGrad, BUFFER_NUM, tiling.tileLength * sizeof(T));
    pipe.InitBuffer(calcBuf, FP32_BUF_NUM * tiling.tileLength * sizeof(float));
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Process()
{
    if (coreLength == 0) {
        return;
    }

    const int32_t tile_count = static_cast<int32_t>(tiling.tileNum);
    for (int32_t i = 0; i < tile_count; ++i) {
        uint32_t cur_len = GetCurTileLength(i);
        if (cur_len == 0) {
            break;
        }
        CopyIn(i, cur_len);
        Compute(i, cur_len);
        CopyOut(i, cur_len);
    }
}

template<typename T>
__aicore__ inline uint32_t KernelSigmoidCrossEntropyWithLogitsGradV2<T>::GetCurTileLength(int32_t index) const
{
    uint32_t offset = static_cast<uint32_t>(index) * tiling.tileLength;
    if (offset >= coreLength) {
        return 0;
    }
    uint32_t remain = coreLength - offset;
    return (remain < tiling.tileLength) ? remain : tiling.tileLength;
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::CopyIn(int32_t index, uint32_t cur_len)
{
    LocalTensor<T> predict_local = inQueuePredict.AllocTensor<T>();
    DataCopy(predict_local, predictGm[index * tiling.tileLength], cur_len);
    inQueuePredict.EnQue(predict_local);

    LocalTensor<T> target_local = inQueueTarget.AllocTensor<T>();
    DataCopy(target_local, targetGm[index * tiling.tileLength], cur_len);
    inQueueTarget.EnQue(target_local);

    LocalTensor<T> dout_local = inQueueDout.AllocTensor<T>();
    DataCopy(dout_local, doutGm[index * tiling.tileLength], cur_len);
    inQueueDout.EnQue(dout_local);

    if (tiling.has_weight) {
        LocalTensor<T> weight_local = inQueueWeight.AllocTensor<T>();
        if (tiling.bcast_mode_weight == 0) {
            DataCopy(weight_local, weightGm[index * tiling.tileLength], cur_len);
        } else if (tiling.bcast_mode_weight == 1) {
            Duplicate(weight_local, weightGm.GetValue(0), cur_len);
        } else {
            uint32_t vec_len = tiling.bcast_vec_len_weight;
            uint32_t tile_start = coreOffset + static_cast<uint32_t>(index) * tiling.tileLength;
            uint32_t vec_offset = (vec_len == 0) ? 0 : (tile_start % vec_len);
            uint32_t remaining = cur_len;
            uint32_t dst_offset = 0;
            uint32_t src_offset = vec_offset;
            while (remaining > 0) {
                uint32_t chunk = (vec_len == 0) ? 0 : (vec_len - src_offset);
                if (chunk > remaining) {
                    chunk = remaining;
                }
                if (chunk > 0) {
                    DataCopy(weight_local[dst_offset], weightGm[src_offset], chunk);
                }
                remaining -= chunk;
                dst_offset += chunk;
                src_offset = 0;
                if (vec_len == 0) {
                    break;
                }
            }
        }
        inQueueWeight.EnQue(weight_local);
    }

    if (tiling.has_pos_weight) {
        LocalTensor<T> pos_w_local = inQueuePosWeight.AllocTensor<T>();
        if (tiling.bcast_mode_pos == 0) {
            DataCopy(pos_w_local, posWeightGm[index * tiling.tileLength], cur_len);
        } else if (tiling.bcast_mode_pos == 1) {
            Duplicate(pos_w_local, posWeightGm.GetValue(0), cur_len);
        } else {
            uint32_t vec_len = tiling.bcast_vec_len_pos;
            uint32_t tile_start = coreOffset + static_cast<uint32_t>(index) * tiling.tileLength;
            uint32_t vec_offset = (vec_len == 0) ? 0 : (tile_start % vec_len);
            uint32_t remaining = cur_len;
            uint32_t dst_offset = 0;
            uint32_t src_offset = vec_offset;
            while (remaining > 0) {
                uint32_t chunk = (vec_len == 0) ? 0 : (vec_len - src_offset);
                if (chunk > remaining) {
                    chunk = remaining;
                }
                if (chunk > 0) {
                    DataCopy(pos_w_local[dst_offset], posWeightGm[src_offset], chunk);
                }
                remaining -= chunk;
                dst_offset += chunk;
                src_offset = 0;
                if (vec_len == 0) {
                    break;
                }
            }
        }
        inQueuePosWeight.EnQue(pos_w_local);
    }
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Compute(int32_t index, uint32_t cur_len)
{
    (void)index;
    LocalTensor<T> x_local = inQueuePredict.DeQue<T>();
    LocalTensor<T> z_local = inQueueTarget.DeQue<T>();
    LocalTensor<T> dout_local = inQueueDout.DeQue<T>();

    LocalTensor<float> calc_fp32 = calcBuf.Get<float>();
    LocalTensor<float> x_fp32 = calc_fp32;
    LocalTensor<float> z_fp32 = calc_fp32[tiling.tileLength];
    LocalTensor<float> tmp_fp32 = calc_fp32[2 * tiling.tileLength];
    LocalTensor<float> tmp2_fp32 = calc_fp32[3 * tiling.tileLength];
    LocalTensor<float> tmp3_fp32 = calc_fp32[4 * tiling.tileLength];
    LocalTensor<float> tmp4_fp32 = calc_fp32[5 * tiling.tileLength];

    if constexpr (std::is_same<T, float>::value) {
        DataCopy(x_fp32, x_local, cur_len);
        DataCopy(z_fp32, z_local, cur_len);
    } else {
        Cast(x_fp32, x_local, RoundMode::CAST_NONE, cur_len);
        Cast(z_fp32, z_local, RoundMode::CAST_NONE, cur_len);
    }

    Muls(tmp_fp32, x_fp32, -1.0f, cur_len);
    Exp(tmp_fp32, tmp_fp32, cur_len);
    Adds(tmp_fp32, tmp_fp32, 1.0f, cur_len);
    Muls(tmp3_fp32, tmp_fp32, 0.0f, cur_len);
    Adds(tmp3_fp32, tmp3_fp32, 1.0f, cur_len);
    Div(x_fp32, tmp3_fp32, tmp_fp32, cur_len);

    if (tiling.has_pos_weight) {
        LocalTensor<T> pos_w_local = inQueuePosWeight.DeQue<T>();
        LocalTensor<float> pos_w_vec_fp32 = tmp2_fp32;
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(pos_w_vec_fp32, pos_w_local, cur_len);
        } else {
            Cast(pos_w_vec_fp32, pos_w_local, RoundMode::CAST_NONE, cur_len);
        }

        Mul(tmp_fp32, pos_w_vec_fp32, z_fp32, cur_len);
        Sub(z_fp32, tmp_fp32, z_fp32, cur_len);
        Adds(z_fp32, z_fp32, 1.0f, cur_len);
        Mul(x_fp32, z_fp32, x_fp32, cur_len);
        Sub(x_fp32, x_fp32, tmp_fp32, cur_len);

        inQueuePosWeight.FreeTensor(pos_w_local);
    } else {
        Sub(x_fp32, x_fp32, z_fp32, cur_len);
    }

    if constexpr (std::is_same<T, float>::value) {
        DataCopy(z_fp32, dout_local, cur_len);
    } else {
        Cast(z_fp32, dout_local, RoundMode::CAST_NONE, cur_len);
    }
    Mul(x_fp32, x_fp32, z_fp32, cur_len);

    if (tiling.has_weight) {
        LocalTensor<T> w_local = inQueueWeight.DeQue<T>();
        LocalTensor<float> w_vec_fp32 = tmp2_fp32;
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(w_vec_fp32, w_local, cur_len);
        } else {
            Cast(w_vec_fp32, w_local, RoundMode::CAST_NONE, cur_len);
        }
        Mul(x_fp32, x_fp32, w_vec_fp32, cur_len);
        inQueueWeight.FreeTensor(w_local);
    }

    if (tiling.globalScale != 1.0f) {
        Muls(x_fp32, x_fp32, tiling.globalScale, cur_len);
    }

    LocalTensor<T> out_local = outQueueGrad.AllocTensor<T>();
    if constexpr (std::is_same<T, float>::value) {
        DataCopy(out_local, x_fp32, cur_len);
    } else {
        Cast(out_local, x_fp32, RoundMode::CAST_NONE, cur_len);
    }
    outQueueGrad.EnQue(out_local);

    inQueuePredict.FreeTensor(x_local);
    inQueueTarget.FreeTensor(z_local);
    inQueueDout.FreeTensor(dout_local);
    (void)tmp2_fp32;
    (void)tmp3_fp32;
    (void)tmp4_fp32;
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::CopyOut(int32_t index, uint32_t cur_len)
{
    LocalTensor<T> out_local = outQueueGrad.DeQue<T>();
    DataCopy(gradGm[index * tiling.tileLength], out_local, cur_len);
    outQueueGrad.FreeTensor(out_local);
}

extern "C" __global__ __aicore__ void sigmoid_cross_entropy_with_logits_grad_v2(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout,
    GM_ADDR weight, GM_ADDR pos_weight, GM_ADDR gradient,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tiling_data, tiling);

    if (tiling_data.dtype_enum == TILING_KEY_FLOAT) {
        KernelSigmoidCrossEntropyWithLogitsGradV2<float> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    } else if (tiling_data.dtype_enum == TILING_KEY_BFLOAT16) {
        KernelSigmoidCrossEntropyWithLogitsGradV2<bfloat16_t> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    } else {
        KernelSigmoidCrossEntropyWithLogitsGradV2<half> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    }
}
