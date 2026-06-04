import torch
import os
from PIL import Image
import torchvision.transforms.functional as tf
import numpy as np
import csv
from pathlib import Path

output = './outputfull'

def psnr(img1, img2):
    """
    计算PSNR (Peak Signal-to-Noise Ratio)
    假设图像像素范围在[0, 1]之间
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return torch.tensor(float('inf')).to(img1.device)
    max_pixel = 1.0  # 图像像素最大值（因为已归一化到[0,1]）
    psnr_value = 20 * torch.log10(max_pixel / torch.sqrt(mse))
    return psnr_value

# 获取所有图像文件名（假设都是.png或.jpg）
def get_image_files(path):
    return sorted([f for f in os.listdir(path) if f.endswith(('.png', '.jpg', '.jpeg'))])

def save_psnr_to_csv(scene, gt_name, psnr_value, output_dir="psnr_test"):
    """
    将PSNR值保存到对应的CSV文件中
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # CSV文件路径
    csv_path = os.path.join(output_dir, f"{scene}_psnr.csv")
    
    # 检查文件是否存在
    file_exists = os.path.isfile(csv_path)
    
    # 写入数据
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # if not file_exists:
        #     writer.writerow(['gt_name', 'psnr'])
        writer.writerow([gt_name, f"{psnr_value:.4f}"])

def compare(scene):
    # 路径设置
    gt_dir = f'{output}/{scene}/test/ours_30000/gt'
    render_dir = f'{output}/{scene}/test/ours_30000/renders'
    
    # 检查目录是否存在
    if not os.path.exists(gt_dir):
        print(f"警告：{gt_dir} 不存在，跳过 {scene}")
        return
    
    if not os.path.exists(render_dir):
        print(f"警告：{render_dir} 不存在，跳过 {scene}")
        return

    # 获取图像列表
    gt_images = get_image_files(gt_dir)
    
    if not gt_images:
        print(f"警告：{gt_dir} 中没有找到图像文件，跳过 {scene}")
        return

    best_psnr = -1
    best_render_name = None
    
    # 存储所有PSNR值用于统计
    psnr_values = []

    for gt_name in gt_images:
        gt_path = os.path.join(gt_dir, gt_name)
        render_path = os.path.join(render_dir, gt_name)
        
        # 检查渲染图像是否存在
        if not os.path.exists(render_path):
            print(f"警告：{render_path} 不存在，跳过 {gt_name}")
            continue

        # 读取并转换图像
        gt_img = tf.to_tensor(Image.open(gt_path)).unsqueeze(0)[:, :3, :, :].cuda()
        render_img = tf.to_tensor(Image.open(render_path)).unsqueeze(0)[:, :3, :, :].cuda()

        # 计算PSNR
        value = psnr(gt_img, render_img)
        psnr_value = value.item()
        psnr_values.append(psnr_value)
        
        # 保存到CSV文件
        save_psnr_to_csv(scene, gt_name, psnr_value)
        
        # 打印信息
        # print(f'{scene:10}\t {gt_name:30} \t {psnr_value:.4f} dB')
        
        # 更新最佳PSNR
        if psnr_value > best_psnr:
            best_psnr = psnr_value
            best_render_name = gt_name
    
    # 输出统计信息
    # if psnr_values:
    #     avg_psnr = np.mean(psnr_values)
    #     print(f"{scene:10}\t Best: {best_render_name:30} \t {best_psnr:.4f} dB")
    #     print(f"{scene:10}\t Average PSNR: \t\t {avg_psnr:.4f} dB")
    #     print(f"{scene:10}\t Std PSNR: \t\t {np.std(psnr_values):.4f} dB")
    #     print("-" * 80)

# 主程序
def main():
    # 创建结果目录
    os.makedirs("psnr_test", exist_ok=True)
    
    # 遍历所有场景
    for scene in os.listdir(output):
        scene_path = os.path.join(output, scene)
        
        # 只处理文件夹
        if os.path.isdir(scene_path):
            print(f"\n处理场景: {scene}")
            compare(scene)
    
    print("\n" + "="*80)
    print("所有场景处理完成！结果保存在 psnr_test/ 目录下")
    print("="*80)

if __name__ == "__main__":
    main()
