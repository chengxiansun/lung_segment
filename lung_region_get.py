import numpy as np
import nibabel as nib
from scipy.spatial import ConvexHull
from skimage.draw import polygon
from scipy.ndimage import binary_dilation, gaussian_filter


def full_bone_segmentation_with_mask(
    input_image_nii,       # 原始CT/图像
    input_mask_nii,        # 你的骨骼掩码
    output_final_image,    # 输出：掩码外全置0的图像
    expand_pixels=2,
    smooth_sigma=1.2
):
    """
    完整流程：
    1. 从骨骼掩码生成 扩展+光滑+实心填充 的3D外壳
    2. 原始图像中，外壳【外部】全部置为 0
    3. 只保留外壳【内部】的原始图像值
    4. 保存最终分割图像
    """
    print("=" * 60)
    print("📥 读取原始图像 & 骨骼掩码...")

    # ---------------------
    # 1. 读取原始图像（要被分割的图）
    # ---------------------
    img_original = nib.load(input_image_nii)
    original_data = img_original.get_fdata()
    affine = img_original.affine
    header = img_original.header

    # ---------------------
    # 2. 读取输入掩码
    # ---------------------
    mask_img = nib.load(input_mask_nii)
    mask_data = mask_img.get_fdata()
    points = np.argwhere(mask_data == 1)
    if len(points) == 0:
        raise ValueError("掩码为空！")

    z_max, y_max, x_max = original_data.shape

    # ---------------------
    # 3. 生成凸包 + 扩展 + 光滑
    # ---------------------
    print("\n🔍 生成光滑外扩轮廓...")
    hull_mask = np.zeros_like(mask_data, dtype=np.uint8)
    z_slices = np.unique(points[:, 0])

    for z in z_slices:
        slice_points = points[points[:, 0] == z][:, 1:]
        if len(slice_points) < 3:
            continue
        try:
            hull = ConvexHull(slice_points)
            y_poly = slice_points[hull.vertices, 0]
            x_poly = slice_points[hull.vertices, 1]
            rr, cc = polygon(y_poly, x_poly, shape=mask_data.shape[1:])
            hull_mask[z, rr, cc] = 1
        except:
            continue

    # 膨胀扩展
    if expand_pixels > 0:
        hull_mask = binary_dilation(hull_mask, iterations=expand_pixels).astype(np.uint8)

    # 光滑
    if smooth_sigma > 0:
        smooth_arr = gaussian_filter(hull_mask.astype(np.float32), sigma=smooth_sigma)
        hull_mask = (smooth_arr > 0.5).astype(np.uint8)

    # ---------------------
    # 4. 计算所有1的中心 → 3D区域生长填充实心
    # ---------------------
    print("\n🎯 生成实心填充掩码...")
    ones_coords = np.argwhere(hull_mask == 1)
    cz, cy, cx = np.round(np.mean(ones_coords, axis=0)).astype(int)

    final_mask = hull_mask.copy()
    neighbors = [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
    stack = [(cz, cy, cx)]

    while stack:
        z, y, x = stack.pop()
        if 0<=z<z_max and 0<=y<y_max and 0<=x<x_max and final_mask[z,y,x]==0:
            final_mask[z,y,x] = 1
            for dz, dy, dx in neighbors:
                stack.append((z+dz, y+dy, x+dx))

    # ======================
    # ✅ 核心分割：掩码外部全部置 0
    # ======================
    print("\n✂️ 原始图像分割 —— 掩码外区域强制置0...")
    result_image = original_data.copy()
    result_image[final_mask == 0] = 0  # 这一行就是你要的功能！

    # ---------------------
    # 保存结果
    # ---------------------
    final_img = nib.Nifti1Image(result_image, affine, header)
    nib.save(final_img, output_final_image)

    print("\n✅ 全部完成！")
    print(f"📂 输出分割后图像：{output_final_image}")
    print("=" * 60)

    return result_image, final_mask


# ------------------- 运行 -------------------
if __name__ == "__main__":
    # 你只需要改这 3 个路径！
    INPUT_ORIGINAL = "demo_data_1.nii.gz"       # 你的原图（CT/MRI）
    INPUT_BONE_MASK = "bone_mask.nii"    # 你的骨骼掩码
    OUTPUT_SEG_IMAGE = "new_segment.nii"

    # 参数
    EXPAND = 2
    SMOOTH = 1.2

    # 执行
    full_bone_segmentation_with_mask(
        input_image_nii=INPUT_ORIGINAL,
        input_mask_nii=INPUT_BONE_MASK,
        output_final_image=OUTPUT_SEG_IMAGE,
        expand_pixels=EXPAND,
        smooth_sigma=SMOOTH
    )