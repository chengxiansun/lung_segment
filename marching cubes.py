import nibabel as nib
import numpy as np
from skimage.measure import marching_cubes
import os

# ===================== 配置 =====================
NII_FILE_PATH = "lung_edge.nii"
ISO_VALUE = 0.5
SAVE_NII_PATH = "lung_recon.nii"  # 输出NII


# ===================== 读取NII =====================
def load_nii_data(nii_path):
    nii = nib.load(nii_path)
    vol = nii.get_fdata()
    affine = nii.affine
    header = nii.header
    return vol, affine, header


vol, affine, header = load_nii_data(NII_FILE_PATH)
print(f"✅ 读取成功，体积形状: {vol.shape}")

# ===================== Marching Cubes =====================
verts, faces, _, _ = marching_cubes(vol, level=ISO_VALUE)


# ===================== ✅ 安全：网格直接画回体积（不占内存）=====================
def mesh_to_volume_safe(verts, shape):
    vol_recon = np.zeros(shape, dtype=np.uint8)

    # 直接把顶点坐标转成体素索引
    vx = np.clip(verts[:, 0].astype(int), 0, shape[0] - 1)
    vy = np.clip(verts[:, 1].astype(int), 0, shape[1] - 1)
    vz = np.clip(verts[:, 2].astype(int), 0, shape[2] - 1)

    # 标记表面
    vol_recon[vx, vy, vz] = 1

    return vol_recon


vol_nii = mesh_to_volume_safe(verts, vol.shape)

# ===================== 保存NII =====================
nib.save(nib.Nifti1Image(vol_nii, affine, header), SAVE_NII_PATH)
print(f"✅ NII 文件已保存：{SAVE_NII_PATH}")

# ===================== 可选：保存STL =====================
# import trimesh
# mesh = trimesh.Trimesh(vertices=verts, faces=faces)
# os.makedirs("trachea_results", exist_ok=True)
# mesh.export("trachea_results/MarchingCubes_最终模型.stl")
# print("🎉 STL 已保存")