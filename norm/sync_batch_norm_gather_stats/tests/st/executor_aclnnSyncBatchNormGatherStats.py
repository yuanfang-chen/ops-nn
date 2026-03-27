import logging
import torch
import copy
import ctypes
import torch_npu
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
import numpy as np
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
import torch.nn as nn

@register("function_batchnormgatherstats")
class batchnormgatherstats(BaseApi):

    def init_by_input_data(self, input_data: InputDataset):
        if self.device == "pyaclnn":
            del input_data.kwargs['input']
 
 
    def __call__(self, input_data: InputDataset, with_output: bool = False):
 
        input_tensor = input_data.kwargs["input"]
        total_sum = input_data.kwargs["totalSum"]
        totalSquareSum = input_data.kwargs["totalSquareSum"]
        count = input_data.kwargs["sampleCount"]
        mean = input_data.kwargs["mean"]
        var = input_data.kwargs["variance"]
        momentum = input_data.kwargs["momentum"]
        eps = input_data.kwargs["eps"]

        if self.device == "gpu":
            device = f"cuda:{self.device_id}"
        elif self.device == "npu":
            device = f"{self.device}:{self.device_id}"
            if self.device_id == 0:
                torch.npu.set_compile_mode(jit_compile=False)
            elif self.device_id == 1:
                torch.npu.set_compile_mode(jit_compile=True)
        else:
            device = "cpu"
        
        if self.device == "npu":
            output = torch_npu.batch_norm_gather_stats_update(input_tensor, total_sum, totalSquareSum, mean, var, momentum, eps, count)

        def expect_cpu_out(cpu_sum, cpu_square_sum, cpu_running_mean, cpu_running_var,
                       momentum, eps, cpu_counts):
            count_sum = torch.sum(cpu_counts)
            cpu_sum = torch.sum(cpu_sum, dim=[0])
            cpu_square_sum = torch.sum(cpu_square_sum, dim=[0])
            try:
                cpu_mean = cpu_sum / count_sum
                cpu_square_mean = cpu_square_sum / count_sum
            except ZeroDivisionError:
                print("count_sum is 0, raise ZeroDivisionError.")
            cpu_var = cpu_square_mean - cpu_mean * cpu_mean

            if cpu_var.dtype != torch.float32:
                try:
                    cpu_invstd = 1 / torch.sqrt(cpu_var.float() + eps)
                except ZeroDivisionError:
                    print("cpu_var + eps is 0, raise ZeroDivisionError.")
                cpu_invstd = cpu_invstd.half()
            else:
                try:
                    cpu_invstd = 1 / torch.sqrt(cpu_var + eps)
                except ZeroDivisionError:
                    print("cpu_var + eps is 0, raise ZeroDivisionError.")

            cpu_running_mean = momentum * cpu_mean + (1 - momentum) * cpu_running_mean
            cpu_running_var = momentum * cpu_var + (1 - momentum) * cpu_running_var

            # pylint:disable=too-many-return-values
            return cpu_mean, cpu_invstd, cpu_running_mean, cpu_running_var

        if self.device == "cpu":
            output = expect_cpu_out(total_sum, totalSquareSum,mean, var,momentum, eps, count)



        return output[0], output[1]


@register("function_batchnormgatherstats_pgacl")
class batchnormgatherstats_pgacl(AclnnBaseApi):

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        
        from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr
        mean = input_data.kwargs["mean"]
        if mean.shape == torch.Size([]):
            input_args[3] = TensorPtr()
        variance = input_data.kwargs["variance"]
        if variance.shape == torch.Size([]):
            input_args[4] = TensorPtr()

        return input_args, output_packages
