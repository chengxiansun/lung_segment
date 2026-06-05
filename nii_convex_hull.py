from pathlib import Path
from skimage.morphology import convex_hull_image
import nibabel as nib
import numpy as np
from nibabel.orientations import (
    apply_orientation,
    axcodes2ornt,
    inv_ornt_aff,
    io_orientation,
    ornt_transform,
)
from scipy.ndimage import binary_erosion, binary_fill_holes, label, generate_binary_structure, median_filter
from scipy.spatial import ConvexHull
from skimage.draw import polygon
from scipy import ndimage as ndi

DEFAULT_TARGET_AXCODES = ("R", "A", "S")

# 默认中值滤波核大小（3x3x3）
DEFAULT_MEDIAN_KERNEL_SIZE = 3


def reorient_to_axcodes(
        img: nib.Nifti1Image,
        target_axcodes: tuple[str, str, str] = DEFAULT_TARGET_AXCODES,
) -> nib.Nifti1Image:
    """将体数据重定向到目标轴向编码（默认 RAS）。"""
    target_ornt = axcodes2ornt(target_axcodes)
    current_ornt = io_orientation(img.affine)
    transform = ornt_transform(current_ornt, target_ornt)

    data = np.asanyarray(img.dataobj, dtype=np.float32)
    reoriented_data = apply_orientation(data, transform)
    new_affine = img.affine @ inv_ornt_aff(transform, img.shape)

    return nib.Nifti1Image(reoriented_data, new_affine, img.header.copy())


def build_hu_mask(
        data: np.ndarray,
        hu_low: float = -90.0,
        hu_high: float = 90.0,
) -> np.ndarray:
    """HU 在 [hu_low, hu_high] 内的二值掩膜。"""
    return (data >= hu_low) & (data <= hu_high)


def create_inner_mask_from_contour(
        contour_data: np.ndarray,
        original_ct_data: np.ndarray,
        hu_low: float = -1000.0,
        hu_high: float = -900.0
) -> np.ndarray:
    """
    从空心轮廓创建内部掩码，并结合CT值过滤

    Args:
        contour_data: 空心轮廓数据（值=1表示轮廓，0表示背景）
        original_ct_data: 原始CT数据
        hu_low: CT值下限
        hu_high: CT值上限

    Returns:
        np.ndarray: 最终掩码（值=1表示同时满足在轮廓内且CT值符合要求）
    """

    print(f"\n🧩 正在结合 CT 阈值范围 ({hu_low} 到 {hu_high}) 提取最终掩码...")

    # 1. 生成 CT 值的布尔掩码
    ct_mask = (original_ct_data >= hu_low) & (original_ct_data <= hu_high)

    # 2. 逻辑与：只有同时满足“在缩小后的凹包内”且“符合CT值”的体素才保留
    # hull_mask_shrunk 和 ct_mask 都是布尔类型
    final_mask = contour_data & ct_mask

    return final_mask


def process_nifti(
        input_path: Path,
        output_path: Path,
        hu_low: float = -10.0,
        hu_high: float = 85.0,
        target_axcodes: tuple[str, str, str] = DEFAULT_TARGET_AXCODES,
        median_kernel_size: int = DEFAULT_MEDIAN_KERNEL_SIZE,

) -> None:
    """完整流程：读取 -> 头进(RAS)重定向 -> HU 阈值 -> 凹包 -> 填充孔洞 -> 向内缩小 ->  中值滤波 ->保存。"""
    img = nib.load(str(input_path))
    reoriented = reorient_to_axcodes(img, target_axcodes)
    data = np.asanyarray(reoriented.dataobj, dtype=np.float32)

    hu_mask = build_hu_mask(data, hu_low, hu_high)

    # 如果 HU 掩膜为空，直接返回空结果
    if not np.any(hu_mask):
        print(f"警告: {input_path} 在 HU 范围 [{hu_low}, {hu_high}] 内没有体素")
        out_img = nib.Nifti1Image(np.zeros_like(data, dtype=np.uint8), reoriented.affine, reoriented.header)
        out_img.header.set_data_dtype(np.uint8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(out_img, str(output_path))
        return

    print("🔍 生成3D凸包...")
    # 注意：这里我们需要保存中间结果，以便后续处理
    temp_contour_path = output_path.parent / f"{output_path.stem}_temp_contour.nii.gz"
    hull_mask = nii_3d_concave_hull_(
        input_nii_path=input_path,
        output_nii_path=temp_contour_path
    )

    # 创建内部掩码并结合CT值过滤
    final_mask = create_inner_mask_from_contour(
        contour_data=hull_mask,
        original_ct_data=data,
        hu_low=-1000.0,
        hu_high=-800.0
    )

    # 应用中值滤波去除噪声
    if median_kernel_size > 0:
        print(f"🔧 应用 {median_kernel_size}x{median_kernel_size}x{median_kernel_size} 中值滤波...")
        final_mask = median_filter(final_mask.astype(np.uint8), size=median_kernel_size).astype(bool)
        # 再次检查滤波后是否还有体素
        if not np.any(final_mask):
            print(f"警告: {input_path} 中值滤波后没有剩余体素")
            out_img = nib.Nifti1Image(np.zeros_like(data, dtype=np.uint8), reoriented.affine, reoriented.header)
            out_img.header.set_data_dtype(np.uint8)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(out_img, str(output_path))
            return

    # 保存最终结果
    print(f"\n💾 保存最终结果到: {output_path}")
    out_img = nib.Nifti1Image(final_mask.astype(np.uint8), reoriented.affine, reoriented.header)
    out_img.header.set_data_dtype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(output_path))

    # # 可选：删除临时文件
    # if temp_contour_path.exists():
    #     temp_contour_path.unlink()
    #     print(f"🗑️  删除临时文件: {temp_contour_path}")

    print("\n🎉 整个处理流程完成！")


def nii_3d_concave_hull_(
        input_nii_path,
        output_nii_path,
        shrink_pixels=60  # 向内缩小多少个体素（可调整）
):
    """
    凹包 + 向内缩小（内轮廓提取）
    适配：目标值=1，背景=0
    """

    # 读取数据
    img = nib.load(input_nii_path)
    data = img.get_fdata()
    affine = img.affine
    header = img.header

    # 打印图像信息
    print("\n📊 图像数值统计：")
    print(f"最小值: {np.min(data):.0f}")
    print(f"最大值: {np.max(data):.0f}")
    print(f"目标体素总数（值=1）: {np.sum(data == 1)}")
    print("=" * 50)

    # 提取目标区域
    points = np.argwhere(data == 1)
    if len(points) == 0:
        raise ValueError("未找到目标区域！")

    # 创建空掩码
    hull_mask = np.zeros_like(data, dtype=bool)

    # ======================
    # 1. 生成目标凹包（外层）
    # ======================

    print("\n🔍 生成目标凹包并填充内部...")
    z_slices = np.unique(points[:, 0])
    for z in z_slices:
        slice_points = points[points[:, 0] == z][:, 1:]
        if len(slice_points) < 3: continue
        try:
            hull = ConvexHull(slice_points)
            rr, cc = polygon(slice_points[hull.vertices, 0], slice_points[hull.vertices, 1],
                             shape=data.shape[1:])
            hull_mask[z, rr, cc] = True
        except:
            continue

    # 关键：确保 3D 空间内的所有空腔都被填满
    hull_mask = binary_fill_holes(hull_mask)

    # ======================
    # 2. 向内缩小（腐蚀）
    # ======================
    print(f"\n✂️ 正在 XY 平面缩小 {shrink_pixels} 个体素 (Z轴保持不变)...")

    struct_2d = generate_binary_structure(2, 2)  # 2维，8邻域

    # 2. 增加一个维度，使其变成 (1, 3, 3)
    # np.newaxis 会在指定位置增加一个长度为 1 的轴
    struct_3d_flat = struct_2d[ np.newaxis,:, :]


    # # 创建一个 3x3x3 的结构元素
    # # 默认 generate_binary_structure(3, 2) 是一个 3D 十字架【（3，2）是26邻域，（3，1）是9邻域】
    # struct = generate_binary_structure(3, 2)
    #
    # # 【关键步骤】将 Z 轴方向（第一个维度）的连接点设为 0
    # # 这样腐蚀操作就只会沿着 X 和 Y 轴进行
    # struct[0, :, :] = 0
    # struct[2, :, :] = 0
    #
    #struct_xy_large = ndi.iterate_structure(struct, 4)
    struct_xy_large = ndi.iterate_structure(struct_3d_flat, 13)  # 迭代2次，大小变为5x5x5
    hull_mask_shrunk = ndi.binary_erosion(hull_mask, structure=struct_xy_large, iterations=5)
    # ======================
    # 3. 强制内部全部置为 1 并保存
    # ======================
    print("\n💾 正在将内部全部置为 1 并保存...")

    # 将布尔数组转换为 uint8，True 自动变为 1，False 变为 0
    final_data = hull_mask_shrunk.astype(np.uint8)

    final_data=fill_3d_convex_hull(final_data)

    result_img = nib.Nifti1Image(final_data, affine, header)
    nib.save(result_img, output_nii_path)

    print(f"✅ 处理完成！输出体素总数: {np.sum(final_data == 1)}")
    return final_data


def fill_3d_convex_hull(mask):
    """
    对3D二值掩码生成凸包并填充内部所有体素

    参数:
        mask: np.ndarray, 形状为(Z, Y, X)的二值掩码（0=背景，1=前景）

    返回:
        convex_hull_mask: np.ndarray, 填充后的凸包掩码
    """
    # 步骤1：提取所有前景体素的坐标
    z_coords, y_coords, x_coords = np.where(mask)
    points = np.column_stack((x_coords, y_coords, z_coords))  # 转换为(x,y,z)顺序（ConvexHull要求）

    # 异常处理：前景点太少无法生成凸包
    if len(points) < 4:
        print("⚠️  前景点少于4个，无法生成3D凸包，返回原掩码")
        return mask.copy()
    return convex_hull_image(mask)


def process_with_existing_contour(
        original_ct_path: Path,
        contour_path: Path,
        output_path: Path,
        hu_low: float = -1000.0,
        hu_high: float = -500.0,
        target_axcodes: tuple[str, str, str] = DEFAULT_TARGET_AXCODES
) -> None:
    """
    使用已存在的轮廓文件处理原始CT数据

    Args:
        original_ct_path: 原始CT文件路径
        contour_path: 已生成的空心轮廓文件路径
        output_path: 最终结果输出路径
        hu_low: CT值下限
        hu_high: CT值上限
        target_axcodes: 目标轴向编码
    """
    print("=" * 50)
    print("🔄 使用已存在的轮廓进行处理...")

    # 读取并重定向原始CT数据
    print("📥 读取原始CT数据...")
    original_img = nib.load(str(original_ct_path))
    reoriented_original = reorient_to_axcodes(original_img, target_axcodes)
    original_data = np.asanyarray(reoriented_original.dataobj, dtype=np.float32)

    # 读取并重定向轮廓数据
    print("📥 读取轮廓数据...")
    contour_img = nib.load(str(contour_path))
    reoriented_contour = reorient_to_axcodes(contour_img, target_axcodes)
    contour_data = reoriented_contour.get_fdata().astype(bool)

    # 确保两个数据形状一致
    if original_data.shape != contour_data.shape:
        raise ValueError(f"原始CT数据形状 {original_data.shape} 与轮廓数据形状 {contour_data.shape} 不匹配！")

    # 创建内部掩码并结合CT值过滤
    final_mask = create_inner_mask_from_contour(
        contour_data=contour_data,
        original_ct_data=original_data,
        hu_low=hu_low,
        hu_high=hu_high
    )

    # 保存最终结果
    print(f"\n💾 保存最终结果到: {output_path}")
    out_img = nib.Nifti1Image(final_mask.astype(np.uint8), reoriented_original.affine, reoriented_original.header)
    out_img.header.set_data_dtype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(output_path))

    print("\n🎉 处理完成！")
    print("=" * 50)


# ------------------- 运行 -------------------
if __name__ == "__main__":
    INPUT_FILE = "data/input/pig_lung_01.nii"  # 原始CT文件（支持.nii和.nii.gz）
    CONTOUR_FILE = "data/output/pig_lung_01_matte.nii"  # 已生成的空心轮廓文件
    OUTPUT_FILE = "data/output/pig_lung_01_final_mask.nii.gz"  # 最终结果输出文件

    # 选项1：完整流程（先生成轮廓，再处理内部）
    process_nifti(
        input_path=Path(INPUT_FILE),
        output_path=Path(OUTPUT_FILE),
        hu_low=-10.0,
        hu_high=90.0,
        median_kernel_size=5
    )

    # # 选项2：使用已存在的轮廓文件进行处理（推荐，如果已经生成过轮廓）
    # process_with_existing_contour(
    #     original_ct_path=Path(INPUT_FILE),
    #     contour_path=Path(CONTOUR_FILE),
    #     output_path=Path(OUTPUT_FILE),
    #     hu_low=-1000.0,
    #     hu_high=-800.0
    # )
