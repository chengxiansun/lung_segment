import numpy as np
import nibabel as nib
from collections import deque
import time

def get_line_constraints(p1, p2, along_extent, perp_extent):
    """
    计算线段约束：统一支持主干/分支不同范围
    """
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    if line_len < 1e-6:
        line_unit = np.array([1, 0, 0], dtype=np.float32)
    else:
        line_unit = line_vec / line_len

    center = (p1 + p2) / 2.0
    return center, line_unit, along_extent, perp_extent


def is_inside_constrained_space(point, center, line_unit, along_ext, perp_ext):
    """判断点是否在约束范围内（核心空间约束）"""
    pt = np.array(point, dtype=np.float32)
    vec = pt - center

    along_dist = np.dot(vec, line_unit)  # 沿线段投影距离
    perp_vec = vec - along_dist * line_unit  # 垂直分量
    perp_dist = np.linalg.norm(perp_vec)  # 垂直距离

    return abs(along_dist) <= along_ext and perp_dist <= perp_ext


def constrained_region_growing(volume, p1, p2, along_ext, perp_ext, threshold=-800):
    """带自定义约束的区域生长（支持主干/分支）"""
    x_dim, y_dim, z_dim = volume.shape
    seg = np.zeros_like(volume, dtype=np.uint8)
    queue = deque()

    center, line_unit, along_ext, perp_ext = get_line_constraints(p1, p2, along_ext, perp_ext)

    # 种子点初始化
    for seed in [p1, p2]:
        x, y, z = seed
        if 0 <= x < x_dim and 0 <= y < y_dim and 0 <= z < z_dim:
            if volume[x, y, z] < threshold and is_inside_constrained_space(seed, center, line_unit, along_ext,
                                                                           perp_ext):
                seg[x, y, z] = 1
                queue.append(seed)

    # 26邻域生长
    neighbors = [
        (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),
        (-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0),
        (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1),
        (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1),
        (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
        (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1)
    ]

    while queue:
        x, y, z = queue.popleft()
        for dx, dy, dz in neighbors:
            nx, ny, nz = x + dx, y + dy, z + dz

            if not (0 <= nx < x_dim and 0 <= ny < y_dim and 0 <= nz < z_dim):
                continue
            if seg[nx, ny, nz] == 1:
                continue
            if volume[nx, ny, nz] >= threshold:
                continue
            if not is_inside_constrained_space((nx, ny, nz), center, line_unit, along_ext, perp_ext):
                continue

            seg[nx, ny, nz] = 1
            queue.append((nx, ny, nz))

    return seg


if __name__ == "__main__":

    # ===================== 1. 加载CT数据 =====================
    nii_path = "ct_output.nii"
    nii_img = nib.load(nii_path)
    ct_volume = nii_img.get_fdata()

    # ===================== 2. 主干线段（原有，±60 / ±30） =====================
    # trunk_lines = [
    #
    #     [(271, 227, 402), (268, 227, 367)],
    #     [(271, 245, 352), (259, 245, 314)],
    #     [(256, 259, 300), (222, 259, 255)],
    #     [(268, 259, 295), (278, 259, 276)],
    #     [(286, 265, 266), (295, 265, 260)]
    #
    # ]
    trunk_lines = [

        [(351, 388, 252), (323, 388, 245)],
        [(290, 388, 251), (264, 388, 243)],
        [(208, 388, 313), (239, 388, 276)],
        [(247, 388, 237), (200, 388, 207)],
        [(239, 388, 217), (246, 388, 190)],
        [(149, 388, 347), (181, 388, 327)]

    ]

    # ===================== 3. 分支线段（你要新增的！±25 / ±10） =====================
    # 把你的分支线段 按格式 填在这里！
    # branch_lines = [
    #     # 示例格式：[(X1,Y1,Z1), (X2,Y2,Z2)],
    #     [(334, 265, 260), (324, 265, 250)],
    #     [(214, 265, 237), (202, 265, 220)],
    #     [(205, 265, 280), (210, 265, 278)],
    #     [(307, 267, 241), (325, 267, 213)]
    #
    # ]
    branch_lines = [

        [(155, 388, 195), (181, 388, 200)],
        [(128, 388, 183), (78, 388, 140)],
        [(70, 388, 171), (81, 388, 176)],
        [(106, 388, 184), (118, 388, 183)],
        [(195, 388, 323), (214, 388, 327)],
        # ,
        [(238, 388, 344), (256, 388, 348)]

    ]
    # branch3_lines = [
    #     [(196, 267, 211), (190, 267, 204)],
    #     [(189, 268, 203), (183, 268, 199)],
    #     [(335, 267, 193), (344, 267, 180)],
    #     [(358, 267, 149), (352, 267, 163)],
    #     [(182, 271, 195), (173, 271, 184)]
    #
    # ]
    branch3_lines = [
        [(242, 388, 374), (233, 388, 362)],
        [(89, 388, 397), (115, 388, 372)]
    ]
    # ===================== 4. 开始生长 =====================
    print("=" * 60)
    print("开始 主干+分支 约束区域生长")
    print("主干：沿±60，垂直±30")
    print("分支：沿±25，垂直±10")
    print("=" * 60)

    final_mask = np.zeros_like(ct_volume, dtype=np.uint8)
    t1=time.time()

    # 生长主干
   # print("\n📦 处理主干线段...")

    for i, (p1, p2) in enumerate(trunk_lines):
        #print(f"  主干 {i + 1}/{len(trunk_lines)}")
        mask = constrained_region_growing(ct_volume, p1, p2, along_ext=50, perp_ext=20)
        final_mask = np.logical_or(final_mask, mask).astype(np.uint8)

    # 生长分支
    if len(branch_lines) > 0:
        #print("\n🌿 处理分支线段...")
        for i, (p1, p2) in enumerate(branch_lines):
           # print(f"  分支 {i + 1}/{len(branch_lines)}")
            mask = constrained_region_growing(ct_volume, p1, p2, along_ext=30, perp_ext=10)
            final_mask = np.logical_or(final_mask, mask).astype(np.uint8)

    if len(branch3_lines) > 0:
       # print("\n🌿 处理分支线段...")
        for i, (p1, p2) in enumerate(branch3_lines):
            #print(f"  分支 {i + 1}/{len(branch3_lines)}")
            mask = constrained_region_growing(ct_volume, p1, p2, along_ext=12, perp_ext=8)
            final_mask = np.logical_or(final_mask, mask).astype(np.uint8)

    # ===================== 5. 保存结果 =====================

    result_nii = nib.Nifti1Image(final_mask, nii_img.affine, nii_img.header)
    nib.save(result_nii, "new_result1.nii")
    print("算法耗时：", time.time() - t1,"s")
    print("=" * 60)
    print("\n✅ 全部生长完成！")
    print(f"结果文件：new_result1.nii")
    print(f"总分割体素：{np.sum(final_mask)}")
