# PReluGradUpdate

## 功能说明
计算prelu反向传播，计算公式为：
$$
dx =
\begin{cases}
grads, & features > 0 \\
weight \times grads, & features \le 0
\end{cases}
$$

$$
update =
\begin{cases}
0, & features > 0 \\
features \times grads, & features \le 0
\end{cases}
$$




## 参数说明

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| grads | 输入 | float16 / float32 / bfloat16 | ND | all | PReLU 反向传播输入梯度 |
| features | 输入 | float16 / float32 / bfloat16 | ND | all | PReLU 前向输入特征 |
| weights | 输入 | float16 / float32 / bfloat16 | ND | all| PReLU 负半轴斜率参数 |
| dx | 输出 | float16 / float32 / bfloat16 | ND | 同输入| `features` 的梯度 |
| update | 输出 | float16 / float32 / bfloat16 | ND | 同输入 | `weight` 梯度的逐元素中间结果 |

## 调用说明
| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_p_relu_grad_update.cpp](./examples/test_aclnn_p_relu_grad_update.cpp) | 通过[aclnnPreluBackward](./docs/aclnnPreluBackward.md)接口方式调用PReluGradUpdate算子。 |



## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| ykgmow | 个人开发者 | PReluGradUpdate | 2026/03/30 | PReluGradUpdate算子适配开源仓 |
