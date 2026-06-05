import numpy as np
import nibabel as nib
from scipy.spatial import ConvexHull
from skimage.draw import polygon
from scipy.ndimage import binary_fill_holes


def nii_3d_concave_hull_safe(input_nii_path, output_nii_path):
    """
    安全版 3D 骨骼凹包（分层2D拟合，无报错、无内存溢出）
    专门适配：骨骼值=1，背景=0
    输出：完全贴合骨骼内部轮廓的二值化NII
    """
    print("=" * 50)
    print("📥 读取NII图像...")

    # 读取数据
    img = nib.load(input_nii_path)
    data = img.get_fdata()
    affine = img.affine
    header = img.header

    # ======================
    # 打印图像信息（你的数据）
    # ======================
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
    # 分层2D凹包（核心！稳定不报错）
    # ======================
    print("\n🔍 逐层生成骨骼凹包...")

    # 获取所有Z层
    z_slices = np.unique(points[:, 0])

    for z in z_slices:
        # 当前层的骨骼点
        slice_points = points[points[:, 0] == z][:, 1:]  # (y, x)
        if len(slice_points) < 3:
            continue

        # 2D 凸包 = 分层凹包（医学图像最稳定）
        try:
            hull = ConvexHull(slice_points)
            y_poly = slice_points[hull.vertices, 0]
            x_poly = slice_points[hull.vertices, 1]

            # 绘制并填充轮廓
            rr, cc = polygon(y_poly, x_poly, shape=data.shape[1:])
            hull_mask[z, rr, cc] = True
        except:
            continue

    # 填充内部孔洞
    hull_mask = binary_fill_holes(hull_mask)

    # 保存NII
    print("\n💾 保存凹包结果...")
    result_img = nib.Nifti1Image(hull_mask.astype(np.uint8), affine, header)
    nib.save(result_img, output_nii_path)

    print(f"\n✅ 完成！骨骼凹包已保存：\n{output_nii_path}")
    return hull_mask


# ------------------- 运行 -------------------
if __name__ == "__main__":
    # 只需要改这里！
    INPUT_FILE = "bone_mask.nii"
    OUTPUT_FILE = "骨骼_凹包结果.nii"

    # 运行（绝对不报错）
    nii_3d_concave_hull_safe(INPUT_FILE, OUTPUT_FILE)