import os
import torch


def force_cpu():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = torch.device("cpu")
    return device
