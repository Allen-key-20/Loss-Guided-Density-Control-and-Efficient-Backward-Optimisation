import os
from pathlib import Path

def get_file_size_mb(file_path):
    """获取文件大小（MB）"""
    size_bytes = os.path.getsize(file_path)
    size_mb = size_bytes / (1024 * 1024)
    return size_mb

def main():
    # 当前目录下的output文件夹
    output_dir = Path.cwd() / "outputfull"
    
    if not output_dir.exists():
        print(f"错误：找不到 {output_dir} 文件夹")
        return
    
    if not output_dir.is_dir():
        print(f"错误：{output_dir} 不是一个文件夹")
        return
    
    # 存储结果
    results = []
    
    # 遍历output目录下的所有子文件夹
    for sub_dir in output_dir.iterdir():
        if not sub_dir.is_dir():
            continue
        
        # 构建ply文件路径
        ply_file_path = sub_dir / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        
        # 检查文件是否存在
        if ply_file_path.exists() and ply_file_path.is_file():
            size_mb = get_file_size_mb(ply_file_path)
            results.append((sub_dir.name, size_mb))
    
    # 输出结果
    if results:
        print(f"{'子文件夹名':<40} {'大小 (MB)':<15}")
        print("-" * 55)
        
        # 按文件大小排序（从大到小）
        # results.sort(key=lambda x: x[1], reverse=True)
        
        for folder_name, size_mb in results:
            print(f"{folder_name:<40} {size_mb:.2f} MB")
        
        # 打印统计信息
        print("-" * 55)
        total_size = sum(size for _, size in results)
        print(f"{'总计':<40} {total_size:.2f} MB")
        print(f"\n共找到 {len(results)} 个有效的point_cloud.ply文件")
    else:
        print("未找到任何符合条件的point_cloud.ply文件")

if __name__ == "__main__":
    main()
