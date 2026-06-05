import nibabel as nib
import numpy as np
import trimesh
from skimage.measure import marching_cubes
from scipy.interpolate import Rbf
import os

# ===================== 配置 =====================
NII_FILE_PATH = "lung_edge.nii"
ISO_VALUE = 0.5

# ===================== 读取NII =====================
def load_nii_data(nii_path, iso_value=0.5):
    nii = nib.load(nii_path)
    vol = nii.get_fdata()
    affine = nii.affine
    coords = np.where(vol > iso_value)
    points = np.array(coords).T
    points_phys = nib.affines.apply_affine(affine, points)
    return vol, affine, points_phys

vol, affine, points = load_nii_data(NII_FILE_PATH, ISO_VALUE)
print(f"✅ 气管点云数量：{len(points)}")

# ===================== 算法1：Marching Cubes（最稳定，必成）=====================
def recon_marching_cubes(vol, affine, iso=0.5):
    verts, faces, _, _ = marching_cubes(vol, level=iso)
    verts = nib.affines.apply_affine(affine, verts)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    mesh.visual.vertex_colors = [255, 0, 0, 255]  # 红色
    return mesh, "MarchingCubes_红"

mc_mesh, mc_name = recon_marching_cubes(vol, affine, ISO_VALUE)

# ===================== 算法2：RBF 隐式曲面（稳定可用）=====================
def recon_rbf(points, grid_size=28):
    x, y, z = points.T
    rbf = Rbf(x, y, z, np.zeros_like(x), smooth=0.3)

    xi = np.linspace(x.min(), x.max(), grid_size)
    yi = np.linspace(y.min(), y.max(), grid_size)
    zi = np.linspace(z.min(), z.max(), grid_size)
    X, Y, Z = np.meshgrid(xi, yi, zi)

    df = rbf(X, Y, Z)
    verts, faces, _, _ = marching_cubes(df, level=0.1)

    verts[:, 0] = np.interp(verts[:, 0], np.arange(grid_size), xi)
    verts[:, 1] = np.interp(verts[:, 1], np.arange(grid_size), yi)
    verts[:, 2] = np.interp(verts[:, 2], np.arange(grid_size), zi)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    mesh.visual.vertex_colors = [128, 0, 128, 255]  # 紫色
    return mesh, "RBF_紫"

rbf_mesh, rbf_name = recon_rbf(points)

# ===================== 合并、显示、导出 =====================
all_meshes = [mc_mesh, rbf_mesh]
all_names = [mc_name, rbf_name]

# 水平分开显示
offset = 60
for i, mesh in enumerate(all_meshes):
    mesh.vertices[:, 0] += i * offset

# 显示
combined = trimesh.util.concatenate(all_meshes)
combined.show()

# 导出STL
os.makedirs("trachea_results", exist_ok=True)
for mesh, name in zip(all_meshes, all_names):
    mesh.export(f"trachea_results/{name}.stl")

print("\n🎉 重建完成！STL 已保存到 trachea_results 文件夹")