#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
import time
from utils.loss_utils import l1_loss
from fused_ssim import fused_ssim
import csv
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, args):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    parent_dir = os.path.dirname(model_path)
    method_folder = os.path.join(parent_dir, "FPS", args.method)
    method_forward_folder = os.path.join(method_folder, "forward")
    method_backward_folder = os.path.join(method_folder, "backward")
    os.makedirs(method_folder, exist_ok=True)
    os.makedirs(method_forward_folder, exist_ok=True)
    os.makedirs(method_backward_folder, exist_ok=True)
    model_name = os.path.basename(model_path)

    view_length = len(views)
    round = 100
    total_it = round * view_length

    #先循环一轮热热身,后面100轮记录时间
    for idx, view in enumerate(views):
        rendering = render(view, gaussians, pipeline, background, args.mult)["render"]
        gt = view.original_image[:, :, 0:3]
        Ll1 = l1_loss(rendering, gt)
        ssim_value = fused_ssim(rendering.unsqueeze(0), gt.unsqueeze(0))
        loss = (1.0 - 0.2) * Ll1 + 0.2 * (1.0 - ssim_value)
        loss.backward()

    fw_total_time = 0.0
    bw_total_time = 0.0
    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    for i in tqdm(range(round), desc="run 100"):
        for idx, view in enumerate(views):
            torch.cuda.synchronize()
            fw_start_time = time.time()
            rendering_pkg = render(view, gaussians, pipeline, background, args.mult)
            torch.cuda.synchronize()
            fw_end_time = time.time()

            fw_temp_time = fw_end_time - fw_start_time
            fw_total_time += fw_temp_time
            with open(rf'{method_forward_folder}/{model_name}_forward_every_it_time.csv', 'a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([fw_temp_time])

            gt = view.original_image[:, :, 0:3]
            rendering = rendering_pkg["render"]
            Ll1 = l1_loss(rendering, gt)
            ssim_value = fused_ssim(rendering.unsqueeze(0), gt.unsqueeze(0))
            loss = (1.0 - 0.2) * Ll1 + 0.2 * (1.0 - ssim_value)

            torch.cuda.synchronize()
            bw_start_time = time.time()
            loss.backward()
            torch.cuda.synchronize()
            bw_end_time = time.time()

            bw_temp_time = bw_end_time - bw_start_time
            bw_total_time += bw_temp_time
            with open(rf'{method_backward_folder}/{model_name}_backward_every_it_time.csv', 'a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([bw_temp_time])

    fps = total_it / (fw_total_time)
    with open(rf"{method_folder}/{model_name}_time.txt", "a", encoding="UTF-8") as rec:
        rec.write(f"{model_name}\n")
        rec.write(f"{fps}\n")
        rec.write(f"{fw_total_time}\n")
        rec.write(f"{bw_total_time}\n")
        rec.write(f"\n")
def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, args):

    gaussians = GaussianModel(dataset.sh_degree, optimizer_type="default")
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    if not skip_train:
         render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, args)

    if not skip_test:
         render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, args)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--mult", type=float, default=0.5)
    parser.add_argument("--method", default="")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args)