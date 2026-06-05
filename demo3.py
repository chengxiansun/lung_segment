import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import gaussian_filter


# ====================== 1. 生成 3D 气道 ======================
def create_3d_airway(shape=(48, 48, 48)):
    Z, Y, X = shape
    z, y, x = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing='ij')

    cx = 24 + 6 * np.sin(z / 7.0)
    cy = 24 + 6 * np.cos(z / 9.0)
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    vol = np.exp(-(dist ** 2) / 10.0)
    vol = np.clip(vol, 0, 1)
    return vol


# ====================== 2. 简单 TDF（保证稳定）======================
def simple_tdf(vol, sigma=0.7):
    return gaussian_filter(vol, sigma=sigma)


# ====================== 3. 3D 中心线提取（绝对稳定）======================
def extract_3d_centerline(vol):
    Z, Y, X = vol.shape
    line = []
    for z in range(Z):
        slice_2d = vol[z]
        yp, xp = np.unravel_index(np.argmax(slice_2d), slice_2d.shape)
        line.append([xp, yp, z])  # X Y Z 顺序
    return np.array(line)


# ====================== 4. 3D 绘图（必出中心线）======================
if __name__ == "__main__":
    vol = create_3d_airway((48, 48, 48))
    tdf = simple_tdf(vol)
    line = extract_3d_centerline(tdf)

    fig = plt.figure(figsize=(14, 6))

    # ---------- 左图：原始气道（蓝色） ----------
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    coords = np.argwhere(vol > 0.2)
    ax1.scatter(coords[:, 2], coords[:, 1], coords[:, 0],
                c='blue', s=2, alpha=0.3)
    ax1.set_title("Original 3D Airway (Blue)")

    # ---------- 右图：蓝色气道 + 红色粗中心线 ----------
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.scatter(coords[:, 2], coords[:, 1], coords[:, 0],
                c='blue', s=2, alpha=0.3)

    # ✅ 红色中心线（加粗、醒目）
    ax2.plot(line[:, 0], line[:, 1], line[:, 2],
             color='red', linewidth=4, label='Centerline')

    ax2.set_title("Airway + Red Centerline")
    ax2.legend()

    plt.tight_layout()
    plt.show()