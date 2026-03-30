# PReluGradUpdate

## 算子功能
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




## 算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| grads | 输入 | float16 / float32 / bfloat16 | ND | all | PReLU 反向传播输入梯度 |
| features | 输入 | float16 / float32 / bfloat16 | ND | all | PReLU 前向输入特征 |
| weights | 输入 | float16 / float32 / bfloat16 | ND | all| PReLU 负半轴斜率参数 |
| dx | 输出 | float16 / float32 / bfloat16 | ND | 同输入| `features` 的梯度 |
| update | 输出 | float16 / float32 / bfloat16 | ND | 同输入 | `weight` 梯度的逐元素中间结果 |

相关约束如下：

* 三个输入的shape需保持一致（开发任务中提及：暂无需支持 int64、double 数据类型，暂无需支持广播操作）


### 使能方式

| 上层框架 | 涉及的框架勾选 |
| --- | --- |
| TF 训练/推理 |  |
| Pytorch 训练/推理 |  |
| ATC 推理 |   |
| Aclnn 直调 | √  |
| OPAT 调优 |  |
| SGAT 子图切分 |  |

### 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
|Atlas A2 训练系列产品 | √ |


### 3.4 算子约束限制

不支持广播

