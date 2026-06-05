import nibabel as nib
import numpy as np
import cv2

# ===================== 1. 读取NII =====================
def load_nii(file_path):
    nii = nib.load(file_path)
    data = nii.get_fdata()
    affine = nii.affine
    return data, affine

# ===================== 2. 按你给的比例裁剪 =====================
def crop_ct(data):
    z_size, y_size, x_size = data.shape
    print(f"原始尺寸 (Z,Y,X): {data.shape}")

    z_start = int(z_size * 0.3)
    z_end   = int(z_size * 0.7)
    y_start = int(z_size * 0.37)
    y_end   = int(z_size * 0.55)
    x_start = int(z_size * 0.3)
    x_end   = int(z_size * 0.7)

    cropped_data = data[z_start:z_end, y_start:y_end, x_start:x_end]
    crop_params  = (z_start, z_end, y_start, y_end, x_start, x_end)

    print(f"裁剪后尺寸: {cropped_data.shape}")
    return cropped_data, crop_params

# ===================== 3. 窗宽窗位 =====================
def window_transform(ct_data, ww, wl):
    min_val = wl - ww / 2
    max_val = wl + ww / 2
    img = np.clip(ct_data, min_val, max_val)
    img = (img - min_val) / (max_val - min_val) * 255
    return img.astype(np.uint8)

# ===================== 4. 骨骼掩码 =====================
def get_bone_mask(bone_img):
    _, mask = cv2.threshold(bone_img, 200, 255, cv2.THRESH_BINARY)
    return mask

# ===================== 5. 直接3D边缘提取（无预处理） =====================
def extract_edges_3d(img):
    edges = np.zeros_like(img)
    for z in range(img.shape[0]):
        edges[z] = cv2.Canny(img[z], 170, 400)
    return edges

# ===================== 6. 填充回原始尺寸 =====================
def pad_back(processed, orig_shape, crop_params):
    zs, ze, ys, ye, xs, xe = crop_params
    out = np.zeros(orig_shape, dtype=processed.dtype)
    out[zs:ze, ys:ye, xs:xe] = processed
    return out

# ===================== 7. 保存NII =====================
def save_nii(data, affine, path):
    nib.save(nib.Nifti1Image(data, affine), path)
    print("保存完成:", path)

# ===================== main =====================
if __name__ == "__main__":
    INPUT_PATH  = "demo_data_1.nii.gz"
    OUTPUT_PATH = "lung_edge.nii"

    # 窗参数
    BONE_WW, BONE_WL = 1000, 250
    LUNG_WW, LUNG_WL = 1500, -450

    # 读取
    data, affine = load_nii(INPUT_PATH)
    orig_shape   = data.shape

    # 裁剪
    crop_data, cp = crop_ct(data)

    # 骨窗 + 掩码
    bone_img = window_transform(crop_data, BONE_WW, BONE_WL)
    bone_mask = get_bone_mask(bone_img)

    # 肺窗 + 去骨
    lung_img = window_transform(crop_data, LUNG_WW, LUNG_WL)
    lung_nobone = lung_img * (1 - bone_mask / 255)
    lung_nobone = lung_nobone.astype(np.uint8)

    # ========== 直接边缘检测，无任何平滑 ==========
    edge_img = extract_edges_3d(lung_nobone)

    # 填充回原始大小
    edge_full = pad_back(edge_img, orig_shape, cp)

    # 保存
    save_nii(edge_full, affine, OUTPUT_PATH)