/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file sync_batch_norm_backward_elemt.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/sync_batch_norm_backward_elemt_dag.h"
#include "atvoss/elewise/elewise_sch.h"
#include "atvoss/util/dfx.h"
#include "../inc/platform.h"

using namespace AscendC;


extern "C" __global__ __aicore__ void sync_batch_norm_backward_elemt(
    GM_ADDR grad_output, GM_ADDR save_input, GM_ADDR mean, GM_ADDR invstd, GM_ADDR weight, GM_ADDR mean_dy,
    GM_ADDR mean_dy_xmu, GM_ADDR grad_input, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        ElementwiseSch<0UL, SyncBatchNormBackwardElemtDag<DTYPE_GRAD_OUTPUT, DTYPE_MEAN>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(grad_output, save_input, mean, invstd, weight, mean_dy, mean_dy_xmu, grad_input);
        sch.Process();
    }
}