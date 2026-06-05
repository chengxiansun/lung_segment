import nibabel as nib
import pyvista as pv
import numpy as np
from skimage import measure


def visualize_nifti(file_path):
    # 1. 加载 NIfTI 文件
    print(f"正在加载文件: {file_path}")
    img = nib.load(file_path)
    data = img.get_fdata()

    # 2. 预处理：根据需要调整阈值 (Threshold)
    # 肺部的典型 CT 值较低。如果是 CT 影像，通常 -500 左右是肺部边缘。
    # 这里我们取数据最大最小值的中间偏下部分作为默认演示阈值
    # 如果看到的是个大方块，请调大阈值；如果什么都看不到，请调小
    threshold = np.mean(data)

    print("正在提取 3D 表面 (Marching Cubes)...")
    # 使用 marching cubes 算法提取等值面
    verts, faces, normals, values = measure.marching_cubes(data, level=threshold)

    # 3. 转换为 PyVista 格式
    # faces 在 skimage 中是 [N, 3]，PyVista 需要 [N*4] 格式 (每个面片前加个3表示三角形)
    faces_pv = np.hstack(np.c_[np.full(len(faces), 3), faces])
    mesh = pv.PolyData(verts, faces_pv)

    # 4. 3D 可视化设置
    plotter = pv.Plotter(title="3D Lung Visualization")
    plotter.add_mesh(mesh, color="pink", show_edges=False, opacity=0.8, smooth_shading=True)

    # 添加坐标轴和网格
    plotter.add_axes()
    plotter.show_grid()

    print("窗口已开启，请在弹出的窗口中查看。")
    plotter.show()


if __name__ == "__main__":
    # 请确保文件路径正确
    #file_name = "data/output/pig_lung_01_final_mask.nii_temp_contour.nii.gz"
    #file_name ="data/output/pig_lung_01_final_mask.nii.gz"
    file_name = "data/input/pig_lung_02.nii"
    try:
        visualize_nifti(file_name)
    except FileNotFoundError:
        print(f"错误：未找到文件 {file_name}，请检查路径。")
