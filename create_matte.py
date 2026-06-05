import numpy as np
import nibabel as nib
from scipy.spatial import ConvexHull
from skimage.draw import polygon
from scipy.ndimage import binary_fill_holes, binary_erosion


def nii_3d_concave_hull_with_shrink(
        input_nii_path,
        output_nii_path,
        shrink_pixels=3  # 向内缩小多少个体素（可调整）
):
    """
    骨骼3D凹包 + 向内缩小（内轮廓提取）
    适配：骨骼值=1，背景=0
    """
    print("=" * 50)
    print("📥 读取NII图像...")

    # 读取数据
    img = nib.load(input_nii_path)
    data = img.get_fdata()
    affine = img.affine
    header = img.header

    # 打印图像信息
    print("\n📊 图像数值统计：")
    print(f"最小值: {np.min(data):.0f}")
    print(f"最大值: {np.max(data):.0f}")
    print(f"骨骼体素总数（值=1）: {np.sum(data == 1)}")
    print("=" * 50)

    # 提取骨骼区域
    points = np.argwhere(data == 1)
    if len(points) == 0:
        raise ValueError("未找到骨骼区域！")

    # 创建空掩码
    hull_mask = np.zeros_like(data, dtype=bool)

    # ======================
    # 1. 生成骨骼凹包（外层）
    # ======================
    print("\n🔍 生成骨骼凹包...")
    z_slices = np.unique(points[:, 0])
    for z in z_slices:
        slice_points = points[points[:, 0] == z][:, 1:]
        if len(slice_points) < 3:
            continue
        try:
            hull = ConvexHull(slice_points)
            y_poly = slice_points[hull.vertices, 0]
            x_poly = slice_points[hull.vertices, 1]
            rr, cc = polygon(y_poly, x_poly, shape=data.shape[1:])
            hull_mask[z, rr, cc] = True
        except:
            continue

    # 填充孔洞
    hull_mask = binary_fill_holes(hull_mask)

    # ======================
    # 2. 【核心】向内缩小轮廓
    # ======================
    print(f"\n✂️ 向内缩小 {shrink_pixels} 个体素...")
    # 3D 腐蚀 = 轮廓均匀缩小
    hull_mask_shrunk = binary_erosion(
        hull_mask,
        iterations=shrink_pixels  # 缩小次数（越大缩得越多）
    )

    # ======================
    # 3. 保存缩小后的内轮廓
    # ======================
    print("\n💾 保存内轮廓 NII...")
    result_img = nib.Nifti1Image(
        hull_mask_shrunk.astype(np.uint8),
        affine,
        header
    )
    nib.save(result_img, output_nii_path)

    print(f"\n✅ 全部完成！")
    print(f"📁 输出：骨骼内轮廓 → {output_nii_path}")
    return hull_mask_shrunk


# ------------------- 运行 -------------------
if __name__ == "__main__":
    INPUT_FILE = "bone_mask.nii"  # 你的骨骼文件（值=1）
    OUTPUT_FILE = "matte.nii"  # 输出向内缩小后的轮廓

    # 向内缩小 3 个体素（可自己调整）
    nii_3d_concave_hull_with_shrink(
        input_nii_path=INPUT_FILE,
        output_nii_path=OUTPUT_FILE,
        shrink_pixels=5
    )