#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/sigmoid_cross_entropy_with_logits_grad_v2_tiling_data.h"

namespace optiling {

const uint32_t SMALL_SHAPE_THRESHOLD = 128 * 1024;
const uint32_t LARGE_SHAPE_THRESHOLD = 1024 * 1020;
struct SigmoidCrossEntropyWithLogitsGradV2CompileInfo {};

static uint32_t GetMaxAivCoreNum(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return 8;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t core_num = static_cast<uint32_t>(platform.GetCoreNumAiv());
    return (core_num == 0) ? 8 : core_num;
}

static uint32_t SelectAlignedBlockDimForSmallShape(uint32_t total_length, uint32_t preferred_block_dim, uint32_t max_core_num)
{
    if (preferred_block_dim == 0) {
        preferred_block_dim = 1;
    }
    if (preferred_block_dim > max_core_num) {
        preferred_block_dim = max_core_num;
    }

    uint32_t best_block_dim = 0;
    uint32_t best_distance = 0xFFFFFFFF;
    for (uint32_t candidate = 1; candidate <= max_core_num; ++candidate) {
        uint32_t data_per_core = (total_length + candidate - 1) / candidate;
        if ((data_per_core % 16) != 0) {
            continue;
        }
        uint32_t distance = (candidate > preferred_block_dim) ? (candidate - preferred_block_dim)
                                                               : (preferred_block_dim - candidate);
        if (best_block_dim == 0 || distance < best_distance || (distance == best_distance && candidate > best_block_dim)) {
            best_block_dim = candidate;
            best_distance = distance;
        }
    }

    if (best_block_dim == 0 || best_distance > 2) {
        return preferred_block_dim;
    }
    return best_block_dim;
}

static uint32_t SelectBlockDim(uint32_t total_length, uint32_t max_core_num, ge::DataType input_dtype)
{
    uint32_t block_dim = 1;
    if (total_length >= LARGE_SHAPE_THRESHOLD) {
        if (total_length <= 2 * 1024 * 1024) {
            block_dim = 32;
        } else {
            block_dim = max_core_num;
        }

        if (input_dtype == ge::DT_FLOAT && total_length >= LARGE_SHAPE_THRESHOLD) {
            block_dim = max_core_num;
        }
        if (input_dtype != ge::DT_FLOAT && total_length >= LARGE_SHAPE_THRESHOLD) {
            block_dim = max_core_num;
        }
    } else {
        if (total_length <= 8192) {
            block_dim = 4;
        } else if (total_length <= 32768) {
            block_dim = (input_dtype == ge::DT_FLOAT) ? 8 : 4;
        } else if (total_length <= 131072) {
            block_dim = 8;
        } else if (total_length <= 524288) {
            block_dim = 12;
        } else {
            block_dim = 16;
        }

        if (total_length <= SMALL_SHAPE_THRESHOLD) {
            block_dim = SelectAlignedBlockDimForSmallShape(total_length, block_dim, max_core_num);
        }
    }

    if (block_dim > max_core_num) {
        block_dim = max_core_num;
    }
    return (block_dim == 0) ? 1 : block_dim;
}

static uint32_t SelectTileLength(uint32_t total_length, uint32_t block_dim, ge::DataType input_dtype)
{
    uint32_t data_per_core = (total_length + block_dim - 1) / block_dim;
    if (data_per_core == 0) {
        return 128;
    }

    uint32_t max_tile_length = (input_dtype == ge::DT_FLOAT) ? 2048 : 4096;

    if (total_length <= SMALL_SHAPE_THRESHOLD) {
        uint32_t tile_length = data_per_core;
        if (tile_length > max_tile_length) {
            tile_length = max_tile_length;
        }
        if (tile_length < 128) {
            tile_length = 128;
        }

        if (tile_length < data_per_core) {
            tile_length = data_per_core;
            if (tile_length > max_tile_length) {
                tile_length = max_tile_length;
            }
        }

        if (input_dtype == ge::DT_FLOAT && total_length <= 32768 && tile_length > 1024) {
            tile_length = 1024;
        }
        if (input_dtype != ge::DT_FLOAT && total_length <= 8192 && tile_length > 1024) {
            tile_length = 1024;
        }

        if (tile_length > data_per_core) {
            tile_length = data_per_core;
        }

        tile_length = (tile_length / 16) * 16;
        if (tile_length == 0) {
            tile_length = 16;
        }
        if (tile_length > data_per_core) {
            tile_length = data_per_core;
        }
        return tile_length;
    }

    uint32_t tile_length = (input_dtype == ge::DT_FLOAT) ? 512 : 1024;
    if (total_length <= 8192) {
        tile_length = 128;
    } else if (data_per_core >= 8192) {
        tile_length *= 2;
    }
    if (data_per_core >= 16384) {
        tile_length *= 2;
    }

    if (tile_length > data_per_core) {
        tile_length = data_per_core;
    }
    if (tile_length < 128) {
        tile_length = 128;
    }

    tile_length = (tile_length / 16) * 16;
    if (tile_length == 0) {
        tile_length = 16;
    }
    if (tile_length > max_tile_length) {
        tile_length = max_tile_length;
    }
    return tile_length;
}

static bool IsSameShape(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

static bool IsScalarShape(const gert::Shape& shape)
{
    return shape.GetShapeSize() == 1;
}

static ge::graphStatus TilingParseForSigmoidCrossEntropyWithLogitsGradV2([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SigmoidCrossEntropyWithLogitsGradV2TilingFunc(gert::TilingContext* context)
{
    SigmoidCrossEntropyWithLogitsGradV2TilingData tiling;

    const gert::StorageShape* predict_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, predict_shape);
    const gert::StorageShape* target_shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, target_shape);
    const gert::StorageShape* dout_shape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, dout_shape);

    const gert::Shape& predict_origin_shape = predict_shape->GetOriginShape();
    const gert::Shape& target_origin_shape = target_shape->GetOriginShape();
    const gert::Shape& dout_origin_shape = dout_shape->GetOriginShape();

    OP_CHECK_IF(!IsSameShape(predict_origin_shape, target_origin_shape),
                OP_LOGE(context, "predict and target must have same shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsSameShape(predict_origin_shape, dout_origin_shape),
                OP_LOGE(context, "predict and dout must have same shape"), return ge::GRAPH_FAILED);

    uint32_t total_length = predict_origin_shape.GetShapeSize();
    uint32_t last_dim = predict_origin_shape.GetDimNum() > 0
        ? static_cast<uint32_t>(predict_origin_shape.GetDim(predict_origin_shape.GetDimNum() - 1))
        : total_length;

    auto input_dtype = context->GetInputDesc(0)->GetDataType();
    uint32_t max_core_num = GetMaxAivCoreNum(context);
    uint32_t block_dim = SelectBlockDim(total_length, max_core_num, input_dtype);
    uint32_t tile_length = SelectTileLength(total_length, block_dim, input_dtype);
    uint32_t data_per_core = (total_length + block_dim - 1) / block_dim;
    uint32_t tile_num = (data_per_core + tile_length - 1) / tile_length;

    context->SetBlockDim(block_dim);

    tiling.set_totalLength(total_length);
    tiling.set_tileNum(tile_num);
    tiling.set_tileLength(tile_length);

    float global_scale = 1.0f;
    bool is_mean = true;
    const char* reduction_str = context->GetAttrs()->GetAttrPointer<char>(0);
    if (reduction_str != nullptr) {
        std::string reduction(reduction_str);
        if (reduction == "none" || reduction == "sum") {
            is_mean = false;
        }
    }
    if (is_mean && total_length > 0) {
        global_scale = 1.0f / static_cast<float>(total_length);
    }
    tiling.set_globalScale(global_scale);

    const gert::StorageShape* weight_shape = context->GetOptionalInputShape(3);
    if (weight_shape != nullptr) {
        const gert::Shape& weight_origin_shape = weight_shape->GetOriginShape();
        if (IsSameShape(weight_origin_shape, predict_origin_shape)) {
            tiling.set_bcast_mode_weight(0);
            tiling.set_bcast_vec_len_weight(total_length);
        } else if (IsScalarShape(weight_origin_shape)) {
            tiling.set_bcast_mode_weight(1);
            tiling.set_bcast_vec_len_weight(1);
        } else if (weight_origin_shape.GetDimNum() == 1 && static_cast<uint32_t>(weight_origin_shape.GetDim(0)) == last_dim) {
            tiling.set_bcast_mode_weight(2);
            tiling.set_bcast_vec_len_weight(last_dim);
        } else {
            OP_LOGE(context, "weight shape is not supported");
            return ge::GRAPH_FAILED;
        }
        tiling.set_has_weight(1);
    } else {
        tiling.set_has_weight(0);
        tiling.set_bcast_mode_weight(0);
        tiling.set_bcast_vec_len_weight(0);
    }

    const gert::StorageShape* pos_weight_shape = context->GetOptionalInputShape(4);
    if (pos_weight_shape != nullptr) {
        const gert::Shape& pos_weight_origin_shape = pos_weight_shape->GetOriginShape();
        if (IsSameShape(pos_weight_origin_shape, predict_origin_shape)) {
            tiling.set_bcast_mode_pos(0);
            tiling.set_bcast_vec_len_pos(total_length);
        } else if (IsScalarShape(pos_weight_origin_shape)) {
            tiling.set_bcast_mode_pos(1);
            tiling.set_bcast_vec_len_pos(1);
        } else if (pos_weight_origin_shape.GetDimNum() == 1 && static_cast<uint32_t>(pos_weight_origin_shape.GetDim(0)) == last_dim) {
            tiling.set_bcast_mode_pos(2);
            tiling.set_bcast_vec_len_pos(last_dim);
        } else {
            OP_LOGE(context, "pos_weight shape is not supported");
            return ge::GRAPH_FAILED;
        }
        tiling.set_has_pos_weight(1);
    } else {
        tiling.set_has_pos_weight(0);
        tiling.set_bcast_mode_pos(0);
        tiling.set_bcast_vec_len_pos(0);
    }

    if (input_dtype == ge::DT_FLOAT) {
        tiling.set_dtype_enum(1);
    } else if (input_dtype == ge::DT_BF16) {
        tiling.set_dtype_enum(2);
    } else {
        tiling.set_dtype_enum(0);
    }

    OP_LOGI(context,
        "SigmoidGradV2 tiling: total=%u maxCore=%u block=%u tileNum=%u tileLen=%u scale=%f "
        "has_weight=%u has_pos_weight=%u bcast_mode_weight=%u bcast_vec_len_weight=%u "
        "bcast_mode_pos=%u bcast_vec_len_pos=%u dtype=%u",
        total_length, max_core_num, block_dim, tile_num, tile_length, global_scale,
        tiling.get_has_weight(), tiling.get_has_pos_weight(),
        tiling.get_bcast_mode_weight(), tiling.get_bcast_vec_len_weight(),
        tiling.get_bcast_mode_pos(), tiling.get_bcast_vec_len_pos(), tiling.get_dtype_enum());

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* current_workspace = context->GetWorkspaceSizes(1);
    current_workspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogitsGradV2)
    .Tiling(SigmoidCrossEntropyWithLogitsGradV2TilingFunc)
    .TilingParse<SigmoidCrossEntropyWithLogitsGradV2CompileInfo>(TilingParseForSigmoidCrossEntropyWithLogitsGradV2);

} // namespace optiling
