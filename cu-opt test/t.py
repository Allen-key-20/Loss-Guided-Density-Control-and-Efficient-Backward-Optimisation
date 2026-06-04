import torch
from torch import nn
from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer
from fused_ssim import fused_ssim as fast_ssim
import numpy as np
from time import time

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

torch.cuda.synchronize()
start_time = time()

means2D = torch.zeros((1, 4), dtype=torch.float, requires_grad=True, device="cuda")
importance_score = torch.zeros(1, dtype=torch.float, requires_grad=True, device="cuda")

background = torch.tensor([0, 0, 0], dtype=torch.float, device="cuda")
world_view_transform = torch.tensor([[-0.1919,  0.7245, -0.6621,  0.0000],
    [-0.8535,  0.2099,  0.4770,  0.0000],
    [ 0.4845,  0.6566,  0.5781,  0.0000],
    [ 0.3180, -4.1539,  3.5731,  1.0000]], dtype=torch.float, device="cuda")
full_proj_transform = torch.tensor([[-0.2938,  1.4823, -0.6621, -0.6621],
    [-1.3069,  0.4294,  0.4770,  0.4770],
    [ 0.7419,  1.3434,  0.5781,  0.5781],
    [ 0.4869, -8.4991,  3.5635,  3.5731]], dtype=torch.float, device="cuda")
camera_center = torch.tensor([ 5.4360, -0.5611,  0.5078], dtype=torch.float, device="cuda")

raster_settings = GaussianRasterizationSettings(
    image_height=571,
    image_width=762,
    tanfovx=0.6530717652291719,
    tanfovy=0.4887479889705927,
    bg=background,
    scale_modifier=1.0,
    viewmatrix=world_view_transform,
    projmatrix=full_proj_transform,
    sh_degree=3,
    campos=camera_center,
    mult=0.5,
    prefiltered=False,
    debug=False,
    get_imp=True,
    densify=True,
    loss_threshold=0.4
)

rasterizer = GaussianRasterizer(raster_settings=raster_settings)

means3D = torch.from_numpy(np.load("xyz.npy")).cuda().repeat(10,1)
dc = torch.from_numpy(np.load("features_dc.npy")).cuda().repeat(10,1,1)
shs = torch.from_numpy(np.load("features_rest.npy")).cuda().repeat(10,1,1)
opacity = torch.from_numpy(np.load("opacity.npy")).cuda().repeat(10,1)
scales = torch.from_numpy(np.load("scaling.npy")).cuda().repeat(10,1)
rotations = torch.from_numpy(np.load("rotation.npy")).cuda().repeat(10,1)
num = means3D.shape[0]

xyz = nn.Parameter(means3D.requires_grad_(True))
features_dc = nn.Parameter(dc.contiguous().requires_grad_(True))
features_rest = nn.Parameter(shs.contiguous().requires_grad_(True))
scaling = nn.Parameter(scales.requires_grad_(True))
rotation = nn.Parameter(rotations.requires_grad_(True))
opacity = nn.Parameter(opacity.requires_grad_(True))

l = [
    {'params': [xyz], 'lr': 0.001, "name": "xyz"},
    {'params': [features_dc], 'lr': 0.001, "name": "f_dc"},
    {'params': [features_rest], 'lr': 0.001, "name": "f_rest"},
    {'params': [opacity], 'lr': 0.001, "name": "opacity"},
    {'params': [scaling], 'lr': 0.001, "name": "scaling"},
    {'params': [rotation], 'lr': 0.001, "name": "rotation"}
]
optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

image, radii = rasterizer(
    means3D=xyz,
    means2D=means2D,
    dc=features_dc,
    shs=features_rest,
    colors_precomp=None,
    opacities=torch.sigmoid(opacity),
    scales=torch.exp(scales),
    rotations=torch.nn.functional.normalize(rotations),
    cov3D_precomp=None,
    score = importance_score
)

# print(image.shape)

gt_image = torch.ones((3,571,762), dtype=torch.float, device="cuda")
# gt_image = torch.ones((571,762,3), dtype=torch.float, device="cuda")

Ll1 = l1_loss(image, gt_image)
loss = Ll1

# ssim_value = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
# loss = 0.8 * Ll1 + 0.2 * (1.0 - ssim_value)

# print(loss) #0.3375

loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none = True)

# print((radii>0).sum() / num) #0.7143
# print((radii>0).sum()) #53560
# print(num) #74983
# ncu --set full -o t python t.py

torch.cuda.synchronize()
end_time = time()
print(end_time - start_time)
#0.5658965110778809 571, 762, 3
 #0.5671026706695557 3, 571,762