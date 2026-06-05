import numpy as np
import nibabel as nib
import json
from scipy.ndimage import binary_dilation


# -------------------------- 工具函数 --------------------------
def load_json(json_path):
    """读取圆柱参数JSON"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def is_inside_cylinder(p, p1, p2, radius):
    """
    判断体素点p是否在圆柱内（直接使用体素坐标）
    p, p1, p2: (z, y, x) 体素坐标
    """
    p = np.asarray(p, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    p2 = np.asarray(p2, dtype=np.float32)

    # 圆柱轴线方向向量
    axis = p2 - p1
    axis_len = np.linalg.norm(axis)
    if axis_len < 1e-6:
        return False  # 两点重合，无效圆柱

    # 点到轴线的投影长度
    ap = p - p1
    proj_len = np.dot(ap, axis) / axis_len

    # 超出圆柱高度范围
    if proj_len < 0 or proj_len > axis_len:
        return False

    # 计算点到轴线的垂直距离
    dist = np.linalg.norm(ap - proj_len * (axis / axis_len))
    return dist <= radius + 0.5  # +0.5保证体素级别的精确匹配


# -------------------------- 核心区域生长 --------------------------
def region_growing_single_seed(mask, seed_voxel, cylinder_params):
    """
    单个种子点区域生长（完全满足你的约束）
    规则：
    1. 从新旧中心点均值开始生长
    2. 必须在圆柱内部
    3. 不能超出体素边界
    4. 原mask必须为1，遇到0立即停止
    5. 3D 26连通域生长
    """
    old_center = cylinder_params["old_center"]
    new_center = cylinder_params["new_center"]
    radius = cylinder_params["radius"]

    z_max, y_max, x_max = mask.shape
    grown = np.zeros_like(mask, dtype=bool)

    # 检查种子点是否有效
    z0, y0, x0 = seed_voxel
    if not (0 <= z0 < z_max and 0 <= y0 < y_max and 0 <= x0 < x_max):
        print("❌ 种子点超出体素边界")
        return grown
    if mask[z0, y0, x0] == 0:
        print("❌ 种子点位于mask=0区域")
        return grown

    # 初始化种子点
    grown[z0, y0, x0] = True
    struct_3d = np.ones((3, 3, 3), dtype=bool)  # 26连通结构元素
    max_iterations = 1000  # 防止极端情况无限循环

    for i in range(max_iterations):
        # 第一步：3D膨胀
        dilated = binary_dilation(grown, structure=struct_3d)

        # 第二步：只保留mask=1的区域（遇到0停止）
        dilated &= (mask == 1)

        # 第三步：圆柱约束 - 移除所有在圆柱外的点
        z_coords, y_coords, x_coords = np.where(dilated)
        for z, y, x in zip(z_coords, y_coords, x_coords):
            if not is_inside_cylinder((z, y, x), old_center, new_center, radius):
                dilated[z, y, x] = False

        # 收敛判断：没有新的点加入则停止
        if np.array_equal(dilated, grown):
            print(f"✅ 区域生长收敛，迭代次数：{i + 1}")
            break

        grown = dilated

    return grown


# -------------------------- 主函数 --------------------------
def main():
    # ======== 路径配置（直接使用即可） ========
    nii_path = "data/output/pig_lung_01_final_mask.nii.gz"
    json_path = "branches_history.json"
    save_path = "data/output/pig_lung_01_grown_result.nii.gz"

    # 读取数据
    print("正在读取NIfTI掩码...")
    img = nib.load(nii_path)
    mask = img.get_fdata().astype(np.uint8)
    affine = img.affine  # 仅用于保存时保持原空间信息

    print("正在读取圆柱参数...")
    branches = load_json(json_path)
    print(f"共读取到 {len(branches)} 个圆柱参数")

    # 初始化最终结果
    final_result = np.zeros_like(mask, dtype=np.uint8)

    # 逐个处理每个圆柱
    for idx, params in enumerate(branches):
        print(f"\n========== 处理第 {idx + 1}/{len(branches)} 个圆柱 ==========")

        # ✅ 种子点 = old_center和new_center的均值（直接体素坐标）
        old_center = params["old_center"]
        new_center = params["new_center"]
        seed_voxel = np.round(np.mean([old_center, new_center], axis=0)).astype(int)
        print(f"种子点（体素z,y,x）: {seed_voxel}")

        # 执行区域生长
        grown_mask = region_growing_single_seed(mask, seed_voxel, params)

        # 统计生长结果
        grown_voxels = np.sum(grown_mask)
        print(f"生长完成，共包含 {grown_voxels} 个体素")

        # 合并到最终结果
        final_result = np.logical_or(final_result, grown_mask).astype(np.uint8)

    # 保存结果
    print(f"\n正在保存结果到：{save_path}")
    out_img = nib.Nifti1Image(final_result, affine)
    nib.save(out_img, save_path)

    # 统计最终结果
    total_voxels = np.sum(final_result)
    print(f"\n🎉 全部处理完成！")
    print(f"最终结果包含 {total_voxels} 个体素")


if __name__ == "__main__":
    main()