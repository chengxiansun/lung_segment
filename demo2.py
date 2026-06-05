import nibabel as nib
import numpy as np
import cv2
from scipy.ndimage import binary_fill_holes

# ===================== 1. 读取NII =====================
def load_nii(file_path):
    nii = nib.load(file_path)
    data = nii.get_fdata()
    affine = nii.affine
    return data, affine

# ===================== 2. 窗宽窗位 =====================
def window_transform(ct_data, ww, wl):
    min_val = wl - ww / 2
    max_val = wl + ww / 2
    img = np.clip(ct_data, min_val, max_val)
    img = (img - min_val) / (max_val - min_val) * 255
    return img.astype(np.uint8)

# ===================== 3. 空气掩码：-1000 ~ -800 + 大规模膨胀 =====================
def get_air_mask_large_dilate(ct_3d, dilate_size=13):
    depth = ct_3d.shape[0]
    air_mask = np.zeros_like(ct_3d, dtype=np.uint8)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))

    for z in range(depth):
        slice_ct = ct_3d[z]
        # 空气/支气管：-1000 ~ -800 HU
        mask = (slice_ct >= -1000) & (slice_ct <= -800)
        mask = mask.astype(np.uint8)

        # 去小噪点
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)

        # 大规模膨胀
        mask = cv2.dilate(mask, kernel_dilate, iterations=2)
        mask = binary_fill_holes(mask).astype(np.uint8)

        air_mask[z] = mask

    return air_mask

# ===================== 4. 骨骼掩码 + 腐蚀膨胀优化 =====================
def get_bone_mask_morph(ct_3d, erode_size=2, dilate_size=3):
    bone_img = window_transform(ct_3d, ww=1000, wl=250)
    _, mask = cv2.threshold(bone_img, 200, 255, cv2.THRESH_BINARY)

    for epoch in range(1):
        # 腐蚀：去掉细小噪点
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size+epoch, erode_size+epoch))
        mask = cv2.erode(mask, kernel_erode, iterations=1+epoch)

        # 膨胀：补回骨骼主体，让区域完整
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size+2*(epoch), dilate_size+2*(epoch)))
        mask = cv2.dilate(mask, kernel_dilate, iterations=1+epoch)

    return mask // 255  # 转为0-1掩码

# ===================== 5. 3D边缘提取 =====================
def extract_edges_3d(img_3d):
    edges = np.zeros_like(img_3d)
    for z in range(img_3d.shape[0]):
        edges[z] = cv2.Canny(img_3d[z], 150, 350)
    return edges

# ===================== 6. 保存NII =====================
def save_nii(data, affine, path):
    nib.save(nib.Nifti1Image(data.astype(np.uint8), affine), path)
    print("保存完成:", path)

# ===================== main =====================
if __name__ == "__main__":
    INPUT_PATH            = "demo_data_1.nii.gz"
    OUTPUT_EDGE_PATH       = "lung_edge.nii"
    OUTPUT_AIR_MASK_PATH   = "air_bronchus_mask.nii"
    OUTPUT_BONE_MASK_PATH  = "bone_mask.nii"

    data, affine = load_nii(INPUT_PATH)

    # 1. 空气掩码
    air_mask = get_air_mask_large_dilate(data, dilate_size=15)
    save_nii(air_mask, affine, OUTPUT_AIR_MASK_PATH)

    # 2. 骨骼掩码（已做腐蚀+膨胀）
    bone_mask = get_bone_mask_morph(data, erode_size=2, dilate_size=5)
    save_nii(bone_mask, affine, OUTPUT_BONE_MASK_PATH)

    # 3. 肺窗
    lung_img = window_transform(data, ww=1500, wl=-450)

    # 4. 保留肺内 + 去骨
    final_img = lung_img * air_mask
    final_img = final_img * (1 - bone_mask)
    final_img = final_img.astype(np.uint8)

    # 5. 边缘检测
    edge_img = extract_edges_3d(final_img)
    save_nii(edge_img, affine, OUTPUT_EDGE_PATH)