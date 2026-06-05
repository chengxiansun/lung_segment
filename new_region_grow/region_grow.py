import numpy as np
import nibabel as nib
from collections import deque
import time
from scipy.ndimage import sobel
from scipy.ndimage import laplace


def get_line_constraints(p1, p2, along_extent, perp_extent):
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
    pt = np.array(point, dtype=np.float32)
    vec = pt - center

    along_dist = np.dot(vec, line_unit)
    perp_vec = vec - along_dist * line_unit
    perp_dist = np.linalg.norm(perp_vec)

    return abs(along_dist) <= along_ext and perp_dist <= perp_ext


def constrained_region_growing(volume, p1, p2, along_ext, perp_ext, threshold=-800):
    x_dim, y_dim, z_dim = volume.shape
    seg = np.zeros_like(volume, dtype=np.uint8)
    queue = deque()

    center, line_unit, along_ext, perp_ext = get_line_constraints(p1, p2, along_ext, perp_ext)

    for seed in [p1, p2]:
        x, y, z = seed
        if 0 <= x < x_dim and 0 <= y < y_dim and 0 <= z < z_dim:
            if volume[x, y, z] < threshold and is_inside_constrained_space(seed, center, line_unit, along_ext,
                                                                           perp_ext):
                seg[x, y, z] = 1
                queue.append(seed)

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


def detect_hessian_seeds(mask, affine, hessian_threshold=2):
    """
    检测二阶导数突变点（使用拉普拉斯算子），并生成种子掩码保存为nii
    返回：种子点列表、种子掩码数组
    """
    # 计算拉普拉斯算子（反映二阶导数强度）
    # 我们只关注原始 mask 边缘附近的强度变化
    hessian_map = np.abs(laplace(mask.astype(float)))

    # 寻找二阶导数变化大的点
    # 逻辑：在 mask 为 1 的区域内，寻找二阶导数（曲率/突变）超过阈值的点
    edge_idx = np.where((mask == 1) & (hessian_map > hessian_threshold))
    seeds = list(zip(edge_idx[0], edge_idx[1], edge_idx[2]))

    # 生成种子掩码
    hessian_seed_mask = np.zeros_like(mask, dtype=np.uint8)
    hessian_seed_mask[edge_idx] = 1

    # 保存二阶导数种子点 NII
    hessian_nii = nib.Nifti1Image(hessian_seed_mask, affine)
    nib.save(hessian_nii, "hessian_seeds.nii")
    print(f"✅ 二阶导数突变点已保存为：hessian_seeds.nii，共 {len(seeds)} 个种子点")

    return seeds, hessian_seed_mask


def detect_gradient_seeds(mask, affine, gradient_threshold=5):
    """
    检测梯度突变点，并生成梯度种子掩码，保存为单独nii
    返回：种子点列表、梯度种子掩码数组
    """
    grad_x = np.abs(sobel(mask, axis=0))
    grad_y = np.abs(sobel(mask, axis=1))
    grad_z = np.abs(sobel(mask, axis=2))

    grad_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2 + grad_z ** 2)

    # 梯度跳跃点
    edge_idx = np.where((mask == 1) & (grad_magnitude > gradient_threshold))
    seeds = list(zip(edge_idx[0], edge_idx[1], edge_idx[2]))

    # 生成梯度种子掩码
    grad_seed_mask = np.zeros_like(mask, dtype=np.uint8)
    grad_seed_mask[edge_idx] = 1

    # 单独保存梯度跳跃点 NII
    grad_nii = nib.Nifti1Image(grad_seed_mask, affine)
    nib.save(grad_nii, "gradient_seeds.nii")
    print(f"✅ 梯度突变点已保存为：gradient_seeds.nii，共 {len(seeds)} 个种子点")

    return seeds, grad_seed_mask


def post_process_growing(volume, base_mask, affine, max_grow_count=100, grad_thresh=5, hessian_thresh=2, threshold=-800):
    x_dim, y_dim, z_dim = volume.shape
    grow_mask = base_mask.copy()

    # 检测梯度种子 + 自动保存nii
    # 将原来的梯度检测更换为二阶导数检测
    seeds, _ = detect_hessian_seeds(base_mask, affine, hessian_threshold=hessian_thresh)
    #seeds, _ = detect_gradient_seeds(base_mask, affine, gradient_threshold=grad_thresh)
    if not seeds:
        return grow_mask

    neighbors = [
        (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),
        (-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0),
        (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1),
        (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1),
        (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
        (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1)
    ]

    total_grown = 0

    for idx, seed in enumerate(seeds):
        x0, y0, z0 = seed
        # if grow_mask[x0, y0, z0] == 1:
        #     continue

        queue = deque()
        queue.append((x0, y0, z0))
        current_count = 1

        while queue and current_count < max_grow_count:
            x, y, z = queue.popleft()
            for dx, dy, dz in neighbors:
                nx, ny, nz = x + dx, y + dy, z + dz

                if not (0 <= nx < x_dim and 0 <= ny < y_dim and 0 <= nz < z_dim):
                    continue
                if grow_mask[nx, ny, nz] == 1:
                    continue
                if volume[nx, ny, nz] >= threshold:
                    continue
                if current_count >= max_grow_count:
                    break

                grow_mask[nx, ny, nz] = 1
                queue.append((nx, ny, nz))
                current_count += 1
                total_grown += 1

    print(f"✅ 后处理共新增体素：{total_grown}")
    return grow_mask


if __name__ == "__main__":
    nii_path = "ct_output.nii"
    nii_img = nib.load(nii_path)
    ct_volume = nii_img.get_fdata()
    affine = nii_img.affine

    trunk_lines = [
        [(351, 388, 252), (323, 388, 245)],
        [(290, 388, 251), (264, 388, 243)],
        [(208, 388, 313), (239, 388, 276)],
        [(247, 388, 237), (200, 388, 207)],
        [(239, 388, 217), (246, 388, 190)],
        [(149, 388, 347), (181, 388, 327)]
    ]

    branch_lines = [
        [(155, 388, 195), (181, 388, 200)],
        [(128, 388, 183), (78, 388, 140)],
        [(70, 388, 171), (81, 388, 176)],
        [(106, 388, 184), (118, 388, 183)],
        [(195, 388, 323), (214, 388, 327)],
        [(238, 388, 344), (256, 388, 348)]
    ]

    branch3_lines = [
        [(242, 388, 374), (233, 388, 362)],
        [(89, 388, 397), (115, 388, 372)]
    ]

    print("=" * 60)
    print("开始 主干+分支 约束区域生长")
    print("=" * 60)

    final_mask = np.zeros_like(ct_volume, dtype=np.uint8)
    t1 = time.time()

    for p1, p2 in trunk_lines:
        mask = constrained_region_growing(ct_volume, p1, p2, along_ext=50, perp_ext=20)
        final_mask = np.logical_or(final_mask, mask).astype(np.uint8)

    for p1, p2 in branch_lines:
        mask = constrained_region_growing(ct_volume, p1, p2, along_ext=30, perp_ext=10)
        final_mask = np.logical_or(final_mask, mask).astype(np.uint8)

    for p1, p2 in branch3_lines:
        mask = constrained_region_growing(ct_volume, p1, p2, along_ext=12, perp_ext=8)
        final_mask = np.logical_or(final_mask, mask).astype(np.uint8)

    print("\n" + "=" * 60)
    print("开始 后处理梯度检测 + 二次生长")
    print("=" * 60)
    # 梯度不连续，是否应该使用检测二阶导数，即Hession矩阵（待测试）
    # 传入affine，内部自动保存 gradient_seeds.nii
    final_mask = post_process_growing(ct_volume, final_mask, affine, max_grow_count=200, grad_thresh=10)

    # 保存最终分割结果
    result_nii = nib.Nifti1Image(final_mask, affine, nii_img.header)
    nib.save(result_nii, "result1.nii")

    print("\n" + "=" * 60)
    print("算法耗时：", time.time() - t1, "s")
    print("✅ 最终结果：result1.nii")
    print("✅ 梯度跳跃种子点：hessian_seeds.nii")
    print(f"总分割体素：{np.sum(final_mask)}")
    print("=" * 60)
