/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

/*!
 * \file fixpipe_addinputstrategy.h
 * \brief fixpipe add input strategy
 */

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_ADDINPUTSTRATEGY_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_ADDINPUTSTRATEGY_H_

#include <map>
#include <queue>
#include <string>
#include <unordered_set>
#include <vector>

#include "fixpipe_common.h"

namespace ops {
using std::queue;
using std::set;
using std::unordered_set;
class FixPipeAddInputBase {
 public:
  FixPipeAddInputBase(){};
  virtual Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                             const FixPipeFunctionParamPtr &functpara, std::vector<ge::GNodePtr> &new_nodes) const {
    (void)graph;
    (void)match_pass;
    (void)functpara;
    (void)new_nodes;
    return SUCCESS;
  }
  template <typename T>
  Status UpdateSalarInput(ge::TensorDescPtr tensor_desc, T value, ge::TensorPtr tensornode,
                          const ge::DataType &data_type) const;
  template <typename T>
  Status CreateAndUpdateSalarInput(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara, T value,
                                   const ge::DataType &data_type, std::vector<ge::GNodePtr> &new_nodes) const;
  Status CreateScalarInputNode(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara,
                                const ge::GNodePtr &first_node, const int64_t input_strategy) const;
  void SetClipValue6(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara,
                     ge::DataType dst_datatype, std::vector<ge::GNodePtr> &new_nodes) const;
  Status CloneVectorInput(ge::Graph &graph,
                          const FixPipeNodeInfo &tofuzednode,
                          const FixPipeFunctionParamPtr &functpara,
                          std::vector<ge::GNodePtr> &new_nodes) const;
  Status CreateAndUpdateVectorMulsInput(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara,
                                        const FixPipeNodeInfo &postfuzednode, const FixPipeNodeInfo &tofuzednode,
                                        std::vector<ge::GNodePtr> &new_nodes) const;
  Status CreateNewDataNodeDirect(ge::Graph &graph, ge::TensorDescPtr tensor_desc, ge::TensorPtr tensornode,
                                 const FixPipeFunctionParamPtr &functpara) const;
  ge::GNode CreateNewDataNodeOnly(ge::Graph &graph, ge::TensorDescPtr tensor_desc,
                                    ge::TensorPtr tensornode, const std::string &op_name) const;
  ge::GNodePtr GetQuantScaleOffset(const FixPipePassInfo &match_pass,
                                  const uint32_t &index,
                                  float &scale, float &offset) const;
  Status CreateAndRelinkCastNode(ge::Graph &graph,
                                 const ge::GNodePtr &inputnode,
                                 const ge::GNodePtr &outputnode,
                                 const int &input_index,
                                 std::vector<ge::GNodePtr> &new_nodes) const;
  template <typename T>
  Status CreateAndUpdateVectorMulScalarInput(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara,
                                             const FixPipeNodeInfo &prefuzednode, const T &value,
                                             std::vector<ge::GNodePtr> &new_nodes) const;
  static bool IsScalar(const ge::Shape &origin_shape);

  static ge::OpDescPtr CreateQuantScaleOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                              const ge::OpDescPtr &post_op_desc, const ge::OpDescPtr &input2_op_desc);
  ge::OpDescPtr CreateVectorMulsOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                       const ge::OpDescPtr &post_op_desc) const;
  static ge::OpDescPtr CreateVectorMulScalarOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                                   const ge::OpDescPtr &post_op_desc, const ge::DataType &data_type);
  Status DoWithClipReluInputWithSingleRelu6(ge::Graph &graph, const FixPipePassInfo &match_pass,
                                           const FixPipeFunctionParamPtr &functpara,
                                           std::vector<ge::GNodePtr> &new_nodes) const;
  static void GetShapeAfterExpandDims(const ge::TensorDescPtr &tensor_desc, ge::Shape &shape);
  static bool CanShapeBroadcast(const ge::Shape &shape1, const ge::Shape &shape2);
  static bool CanBroadcast(const ge::TensorDescPtr &tensor_desc1,
                           const ge::TensorDescPtr &tensor_desc2);
  static ge::Shape GetBroadcastShape(const ge::Shape &shape1, const ge::Shape &shape2);
  static uint32_t IsSameShape(const ge::TensorDescPtr &tensor_desc1, const ge::TensorDescPtr &tensor_desc2);
  Status UpdateVectorMulsOutputTensorDesc(const ge::TensorDescPtr &prenode_inputdesc,
                                          const ge::TensorDescPtr &postnode_inputdesc,
                                          ge::TensorDesc &out_tensor_desc) const;
  virtual ~FixPipeAddInputBase() {}
};

using FixPipeAddInputPtr = std::shared_ptr<FixPipeAddInputBase>;

class FixPipeAddInputStrategy21 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy22 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy23 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy24 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy25 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
  static void UpdatePostNodeShape(const ge::GNodePtr &pre_node, const ge::GNodePtr &post_node);
  static void UpdateQuantScaleNodeShape(const ge::GNodePtr &quant_scale_node);
};

class AddInputStrategyDequntLut : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy31 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy32 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy33 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy34 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy35 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy36 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy37 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy38 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy41 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy42 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy43 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy44 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy51 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy52 : public FixPipeAddInputBase {
public:
    Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                      const FixPipeFunctionParamPtr &functpara,
                      std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy61 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy62 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy63 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy64 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy71 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy72 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy81 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy91 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategyDefault : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNodePtr> &new_nodes) const override;
};
}  // namespace ops
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_ADDINPUTSTRATEGY_H_
