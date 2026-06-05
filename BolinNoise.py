import numpy as np
import matplotlib.pyplot as plt

# 1. 定义平滑过渡函数 (Fade Function)
def fade(t):
    return 6*t**5 - 15*t**4 + 10*t**3

# 2. 线性插值 (Lerp)
def lerp(a, b, x):
    return a + x * (b - a)

# 3. 计算梯度方向贡献
def gradient(h, x, y):
    vectors = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])
    g = vectors[h % 4]
    return g[:, :, 0] * x + g[:, :, 1] * y

# 4. 生成柏林噪声主函数
def perlin(x, y, seed=42):
    np.random.seed(seed)
    p = np.arange(256, dtype=int)
    np.random.shuffle(p)
    p = np.stack([p, p]).flatten()

    xi, yi = x.astype(int) % 255, y.astype(int) % 255
    xf, yf = x - x.astype(int), y - y.astype(int)

    u, v = fade(xf), fade(yf)

    n00 = gradient(p[p[xi] + yi], xf, yf)
    n01 = gradient(p[p[xi] + yi + 1], xf, yf - 1)
    n11 = gradient(p[p[xi + 1] + yi + 1], xf - 1, yf - 1)
    n10 = gradient(p[p[xi + 1] + yi], xf - 1, yf)

    return lerp(lerp(n00, n10, u), lerp(n01, n11, u), v)

# --- 准备绘图数据 ---
res = 200
x = np.linspace(0, 5, res)
y = np.linspace(0, 5, res)
X, Y = np.meshgrid(x, y)

# 生成两种噪声
white_noise = np.random.rand(res, res)
perlin_noise = perlin(X, Y)

# --- 展示对比结果 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(white_noise, cmap='gray')
axes[0].set_title("White Noise (Before Processing)")
axes[0].axis('off')

axes[1].imshow(perlin_noise, cmap='gray')
axes[1].set_title("Perlin Noise (After Processing)")
axes[1].axis('off')

plt.tight_layout()
plt.show()
