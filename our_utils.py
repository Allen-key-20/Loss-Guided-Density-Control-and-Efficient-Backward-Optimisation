import torch
import torch.nn.functional as F
import os
import csv
from utils.image_utils import psnr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import subprocess
import re
from datetime import datetime
# from backports.zoneinfo import ZoneInfo
from zoneinfo import ZoneInfo
# import onnxruntime as ort
import torchvision
from PIL import Image
import time
import math
import GPUtil


def recording(image, gt_image, args, iteration, gaussians, init_mem_use=700, it=100):
    path = os.path.abspath(args.model_path)
    path = os.path.join(path, 'csv')
    #
    # if iteration % it == 0:
    #     # result = subprocess.check_output(["nvidia-smi"], universal_newlines=True)
    #     # memory_usage_pattern = r"(\d+)MiB /"
    #     # memory_usage = re.findall(memory_usage_pattern, result)
    #     # used_memory = int(memory_usage[0]) - init_mem_use
    #
    #     gpu = GPUtil.getGPUs()[0]
    #     used_memory = gpu.memoryUsed - init_mem_use
    #
    #     #print(used_memory)
    #     with open(rf'{path}/memory_used.csv', 'a', newline='') as file:
    #         writer = csv.writer(file)
    #         writer.writerow([used_memory])

    with open(rf'{path}/psnr.csv', 'a', newline='') as file:
        writer = csv.writer(file)
        psnr_value = psnr(image, gt_image).mean().flatten()
        writer.writerow(psnr_value.tolist())

    point_num = gaussians.get_xyz.shape[0]
    with open(rf'{path}/points_num.csv', 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([point_num])

    return psnr_value.item()

def psnr_plt(model,outputdir,it):
    try:
        ogs = rf"../vanilla/{model}/psnr.csv"
        # ogs = rf"{outputdir}/vanilla/{model}/psnr.csv"
        data_o = pd.read_csv(ogs, header=None)
        data_o = np.array(data_o)
        n = len(data_o) // it
        data_o = data_o[:n * it]
        averages_o = data_o.reshape(-1, it).mean(axis=1)
        plt.plot(averages_o, label='vanilla GS')
    except:
        print("原版高斯psnr不存在")

    ngs = rf"{outputdir}/{model}/csv/psnr.csv"
    data_n = pd.read_csv(ngs, header=None)
    data_n = np.array(data_n)
    n = len(data_n) // it
    data_n = data_n[:n * it]
    averages_n = data_n.reshape(-1, it).mean(axis=1)
    plt.plot(averages_n, label='ours')

    plt.title(f'dataset : {model}')
    plt.xlabel(f'every {it} iterations')
    plt.ylabel('PSNR')
    plt.legend(loc='lower right')

    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    # mdhm = now.strftime("%m%d-%H%M")  # 月日时分
    mdhm = now.strftime("%H%M")  # 月日时分
    root, ext = os.path.splitext(ngs)  # 分离扩展名
    os.rename(ngs, f"{root}_{mdhm}{ext}")

    savepath = rf"{outputdir}/{model}/{mdhm}_psnr.png"
    plt.savefig(savepath)
    plt.close()

def point_num_plt(model,outputdir,it):
    try:
        ogs = rf"../vanilla/{model}/points_num.csv"
        # ogs = rf"{outputdir}/vanilla/{model}/points_num.csv"
        data_o = pd.read_csv(ogs, header=None)
        data_o = np.array(data_o)
        averages_o = data_o.reshape(-1, it).mean(axis=1)
        plt.plot(averages_o, label='vanilla GS')
    except:
        print("原版高斯points_num不存在")

    ngs = rf"{outputdir}/{model}/csv/points_num.csv"
    data_n = pd.read_csv(ngs, header=None)
    data_n = np.array(data_n)
    averages_n = data_n.reshape(-1, it).mean(axis=1)
    plt.plot(averages_n, label='ours')

    plt.title(f'dataset : {model}')
    plt.xlabel(f'every {it} iterations')
    plt.ylabel('points_num')
    plt.legend(loc='lower right')

    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    # mdhm = now.strftime("%m%d_%H%M")  # 月日时分
    mdhm = now.strftime("%H%M")  # 月日时分
    root, ext = os.path.splitext(ngs)  # 分离扩展名
    os.rename(ngs, f"{root}_{mdhm}{ext}")

    savepath = rf"{outputdir}/{model}/{mdhm}_point.png"
    plt.savefig(savepath)
    plt.close()

def metric_compare(model,outputdir,it):
    try:
        ogs = rf"../vanilla/{model}/metric.txt"
        # ogs = rf"{outputdir}/vanilla/{model}/metric.txt"
        with open(ogs, 'r') as file_0:
           lines_0 = file_0.read()
    except:
        lines_0 = ""
        # print("原版高斯metric不存在")

    ngs = rf"{outputdir}/{model}_metric.txt"
    with open(ngs, 'r+') as file:
        lines = file.read()
        file.seek(0)
        file.write(lines_0 + lines)

def memory_plt(model, outputdir, it):
    try:
        ogs = rf"../vanilla/{model}/memory_used.csv"
        # ogs = rf"{outputdir}/vanilla/{model}/memory_used.csv"
        data_o = pd.read_csv(ogs, header=None)
        data_o = np.array(data_o)
        max_o = np.max(data_o)
        plt.plot(data_o, label='vanilla GS')
    except:
        max_o = 0
        # print("原版高斯memory_used不存在")

    ngs = rf"{outputdir}/{model}/csv/memory_used.csv"
    data_n = pd.read_csv(ngs, header=None)
    data_n = np.array(data_n)
    max_n_0 = np.max(data_n[0:150])
    max_n_1 = np.max(data_n[150:])
    plt.plot(data_n, label='ours')

    plt.title(f'dataset : {model}')
    #plt.xlabel(f'every {it} iterations')
    plt.ylabel('memory_used')
    plt.legend(loc='lower right')

    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    # mdhm = now.strftime("%m%d_%H%M")  # 月日时分
    mdhm = now.strftime("%H%M")  # 月日时分
    root, ext = os.path.splitext(ngs)  # 分离扩展名
    os.rename(ngs, f"{root}_{mdhm}{ext}")

    savepath = rf"{outputdir}/{model}/{mdhm}_memory.png"
    plt.savefig(savepath)
    plt.close()

    with open(rf'{outputdir}/{model}/0_metric.txt', 'a') as file:
        # file.write(f"原版现存峰值占用：{max_o}\n")
        file.write(f"{max_n_0}\n")
        file.write(f"{max_n_1}\n")
        file.flush()

def plt_compare(model, outputdir, it=100):
    try:
        len_txt = rf"./{outputdir}/{model}/train_len.txt"
        psnr_it = int(open(len_txt).read())
    except:
        psnr_it = it

    # metric_compare(model, outputdir, psnr_it)
    # psnr_plt(model, outputdir, psnr_it)
    # point_num_plt(model, outputdir, it)
    memory_plt(model, outputdir, it)
