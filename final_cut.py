import SimpleITK as sitk
import numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import binary_closing, generate_binary_structure


def process_ct_air_mask(input_path="new_segment.nii", output_path="processed_ct.nii"):
    """
    CT空气窗处理流程：
    1. 提取CT值 -1000 ~ -800 的空气区域
    2. 对空气区域做3D凸包运算生成掩码
    3. 闭包运算优化掩码
    4. 保留掩码内的原图，掩码外置-1000
    """
    # ===================== 1. 读取CT图像 =====================
    print("读取CT图像...")
    ct_image = sitk.ReadImage(input_path)
    ct_array = sitk.GetArrayFromImage(ct_image)  # 转为numpy数组 (Z, Y, X)

    # ===================== 2. 提取空气窗：-1000 ~ -800 =====================
    print("提取空气窗区域 (-1000 ~ -800)...")
    air_mask = np.logical_and(ct_array >= -1000, ct_array <= -800)

    # 过滤空掩码（防止无空气区域报错）
    if not np.any(air_mask):
        raise ValueError("图像中未检测到空气窗区域！")

    # ===================== 3. 3D凸包运算生成掩码 =====================
    print("计算3D凸包...")
    # 获取空气区域的所有体素坐标
    coords = np.argwhere(air_mask)

    # 计算凸包
    hull = ConvexHull(coords)
    convex_hull_mask = np.zeros_like(air_mask, dtype=bool)

    # 凸包网格内填充（3D凸包核心）
    from scipy.spatial import Delaunay
    tri = Delaunay(coords[hull.vertices])
    z, y, x = np.indices(air_mask.shape)
    points = np.column_stack((z.ravel(), y.ravel(), x.ravel()))
    inside = tri.find_simplex(points) >= 0
    convex_hull_mask = inside.reshape(air_mask.shape)

    # ===================== 4. 3D闭包运算优化掩码（填充孔洞） =====================
    print("3D闭包运算优化掩码...")
    # 3D结构元素（连通性更强）
    struct = generate_binary_structure(3, 1)
    # 闭包：先膨胀后腐蚀，填充小空洞
    closed_mask = binary_closing(convex_hull_mask, structure=struct, iterations=2)

    # ===================== 5. 应用掩码：保留内部，外部置-1000 =====================
    print("应用掩码处理图像...")
    processed_array = ct_array.copy()
    # 掩码外部全部置为空气值 -1000
    processed_array[~closed_mask] = -1000

    # ===================== 6. 保存结果 =====================
    print("保存处理后的图像...")
    processed_image = sitk.GetImageFromArray(processed_array)
    processed_image.CopyInformation(ct_image)  # 保留原始图像信息（坐标、间距等）
    sitk.WriteImage(processed_image, output_path)

    # 可选：保存中间结果（掩码）
    sitk.WriteImage(sitk.GetImageFromArray(closed_mask.astype(np.uint8)), "convex_hull_mask.nii")

    print(f"处理完成！\n结果保存至: {output_path}\n凸包掩码保存至: convex_hull_mask.nii")
    return processed_image


# 运行主函数
if __name__ == "__main__":
    process_ct_air_mask()