import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from skimage import measure

# ==============================================
# 元球公式
# ==============================================
def metaball(p, center, radius):
    dx = p[0] - center[0]
    dy = p[1] - center[1]
    dz = p[2] - center[2]
    r2 = dx*dx + dy*dy + dz*dz
    if r2 >= radius*radius:
        return 0.0
    return (1 - r2/(radius**2)) **2

def total_field(p, metaballs):
    total = 0.0
    for (c, r) in metaballs:
        total += metaball(p, c, r)
    return total

# ==============================================
# 创建气管（一串元球）
# ==============================================
metaballs = [
    ((20, 32, 32), 8),
    ((28, 32, 32), 8),
    ((36, 32, 32), 8),
    ((44, 32, 32), 8),
    ((52, 32, 32), 8)
]

# ==============================================
# 构建 3D 网格
# ==============================================
grid_size = 64
x = np.linspace(0, 64, grid_size)
y = np.linspace(0, 64, grid_size)
z = np.linspace(0, 64, grid_size)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

print("正在计算 3D 势场...")
field = np.zeros((grid_size, grid_size, grid_size))
for i in range(grid_size):
    for j in range(grid_size):
        for k in range(grid_size):
            field[i,j,k] = total_field((X[i,j,k], Y[i,j,k], Z[i,j,k]), metaballs)

# ==============================================
# 画 2D 切片热力图
# ==============================================
slice_z = grid_size//2
plt.figure(figsize=(8,8))
plt.imshow(field[:,:,slice_z].T, cmap='jet')
plt.title("Metaball 势场热力图（中间切片）")
plt.colorbar()
plt.show()

# ==============================================
# Marching Cubes 提取等值面
# ==============================================
iso_value = 0.35
verts, faces, normals, values = measure.marching_cubes(field, level=iso_value)

# ==============================================
# matplotlib 3D 显示（不需要 open3d）
# ==============================================
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')
ax.plot_trisurf(verts[:,0], verts[:,1], verts[:,2],
                triangles=faces,
                cmap=plt.cm.Spectral,
                linewidth=0.1,
                edgecolor='none')
ax.set_title("Metaball 气管 3D 模型")
plt.show()