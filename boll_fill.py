import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.cluster import KMeans
import math

# ====================== 1. 二值化预处理 ======================
def preprocess_and_save_binary(image_path, save_path="binary_image.png"):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    cv2.imwrite(save_path, binary)
    print(f"✅ 二值化图像已保存：{save_path}")
    return img, binary

# ====================== 2. 初始中心 ======================
def get_fixed_center(binary_img):
    return (binary_img.shape[1] / 2, binary_img.shape[0] / 2)

# ====================== 工具：获取椭圆内所有像素 & 黑色点统计 ======================
def get_ellipse_pixels(center, a, b, angle_deg):
    cx, cy = center
    angle = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    pixels = []
    rx, ry = max(a, b), max(a, b)
    x_min, x_max = int(cx - rx), int(cx + rx)
    y_min, y_max = int(cy - ry), int(cy + ry)
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            dx = x - cx
            dy = y - cy
            x_rot = dx * cos_a + dy * sin_a
            y_rot = -dx * sin_a + dy * cos_a
            if (x_rot / a) ** 2 + (y_rot / b) ** 2 <= 1.0:
                pixels.append((x, y))
    return pixels

def count_black_in_ellipse(binary, center, a, b, angle):
    pixels = get_ellipse_pixels(center, a, b, angle)
    count = 0
    black_points = []
    h, w = binary.shape
    for x, y in pixels:
        if 0 <= x < w and 0 <= y < h:
            if binary[y, x] == 0:
                count += 1
                black_points.append((x, y))
    return count, black_points

# ====================== 工具：3聚类 + 距离合并 ======================
def cluster_and_merge(points, merge_dist=10, stop_dist=100):
    if len(points) < 3:
        return np.mean(points, axis=0) if points else None
    kmeans = KMeans(n_clusters=3, n_init=5, random_state=42)
    labels = kmeans.fit_predict(points)
    centers = kmeans.cluster_centers_
    counts = np.bincount(labels)
    while True:
        if len(centers) <= 1:
            break
        dists = []
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                d = np.linalg.norm(centers[i] - centers[j])
                dists.append((d, i, j))
        dists.sort()
        min_d, i, j = dists[0]
        if min_d > stop_dist:
            break
        if min_d < merge_dist:
            c = (counts[i] * centers[i] + counts[j] * centers[j]) / (counts[i] + counts[j])
            new_centers, new_counts = [], []
            for idx in range(len(centers)):
                if idx != i and idx != j:
                    new_centers.append(centers[idx])
                    new_counts.append(counts[idx])
            new_centers.append(c)
            new_counts.append(counts[i] + counts[j])
            centers = np.array(new_centers)
            counts = np.array(new_counts)
        else:
            break
    best_idx = np.argmax(counts)
    return centers[best_idx]

# ====================== 工具：3×3 区域黑点占比检测 ======================
def check_3x3_valid(binary, x, y):
    h, w = binary.shape
    total = 0
    black = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            nx = int(round(x + dx))
            ny = int(round(y + dy))
            if 0 <= nx < w and 0 <= ny < h:
                total += 1
                if binary[ny, nx] == 0:
                    black += 1
    if total == 0:
        return False
    ratio = black / total
    return ratio <= 0.5  # 黑点>50% → 淘汰

# ====================== 核心：单轮椭圆生长 ======================
def grow_ellipse_one_round(binary, init_center, step=0.5):
    cx, cy = init_center
    a, b = 2.0, 2.0
    angle = 0.0
    # 等比例扩张直到内部黑色>7
    while True:
        cnt, _ = count_black_in_ellipse(binary, (cx, cy), a, b, angle)
        if cnt > 7:
            break
        a += step
        b += step
        if a > 200:
            break
    a -= step
    b -= step
    cnt, black_pts = count_black_in_ellipse(binary, (cx, cy), a, b, angle)
    if not black_pts:
        return (cx, cy, a, b, angle)
    # 聚类确定短轴方向
    cluster_center = cluster_and_merge(black_pts)
    tx, ty = cluster_center
    dx = tx - cx
    dy = ty - cy
    short_angle = math.degrees(math.atan2(dy, dx))
    short_len = max(np.hypot(dx, dy), 2.0)
    # 长轴垂直于短轴扩张
    long_len = short_len
    while True:
        cnt, _ = count_black_in_ellipse(binary, (cx, cy), short_len, long_len, short_angle)
        if cnt > 7:
            long_len -= step
            break
        long_len += step
        if long_len > 300:
            break
    return (cx, cy, short_len, long_len, short_angle)

# ====================== 【你要的新逻辑】从椭圆生成4个交点候选点 ======================
def get_4_candidate_points(ellipse):
    cx, cy, short_r, long_r, theta = ellipse
    rad = np.deg2rad(theta)
    cos_t, sin_t = np.cos(rad), np.sin(rad)
    pts = []
    # 斜率 1 和 -1 的单位向量
    dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for dx, dy in dirs:
        # 椭圆局部坐标系 → 图像坐标系
        x = dx * long_r
        y = dy * short_r
        # 旋转
        rx = x * cos_t - y * sin_t + cx
        ry = x * sin_t + y * cos_t + cy
        pts.append((rx, ry))
    return pts

# ====================== 【迭代主逻辑】 ======================
def iterative_ellipse_expansion(binary, initial_center, max_rounds=3):
    all_ellipses = []
    # 第0轮：初始中心
    current_centers = [initial_center]

    for round_idx in range(max_rounds):
        new_centers = []
        print(f"\n======== 第 {round_idx+1} 轮迭代 ========")

        for center in current_centers:
            # 生长一个椭圆
            el = grow_ellipse_one_round(binary, center)
            all_ellipses.append(el)
            # 生成4个交点
            candidates = get_4_candidate_points(el)
            # 3×3 过滤有效点
            for (x, y) in candidates:
                if check_3x3_valid(binary, x, y):
                    new_centers.append((x, y))

        # 去重 + 上限
        new_centers = list(set([(round(p[0], 2), round(p[1], 2)) for p in new_centers]))
        current_centers = new_centers[:100]
        print(f"本轮生成椭圆：{len(all_ellipses)} 个 | 下一轮有效中心点：{len(current_centers)} 个")

        if not current_centers:
            print("⚠️ 无有效中心点，提前终止")
            break

    return all_ellipses

# ====================== 可视化 ======================
def visualize(original_img, ellipses):
    plt.figure(figsize=(10, 8))
    plt.imshow(original_img, cmap="gray")
    ax = plt.gca()
    colors = ["red", "blue", "green", "orange", "purple", "cyan"]
    for i, e in enumerate(ellipses):
        x, y, a, b, ang = e
        color = colors[i % len(colors)]
        el_patch = Ellipse((x, y), 2 * a, 2 * b, angle=ang,
                           edgecolor=color, lw=1.8, facecolor="none", alpha=0.7)
        ax.add_patch(el_patch)
    plt.scatter(ellipses[0][0], ellipses[0][1], color="yellow", s=120, marker="*", label="initial center")
    plt.legend()
    plt.title("Multi Ellipse Expansion")
    plt.axis("off")
    plt.show()

# ====================== 🚀 主程序 ======================
if __name__ == "__main__":
    image_path = "test.jpg"
    original_img, binary_img = preprocess_and_save_binary(image_path)
    initial_center = get_fixed_center(binary_img)
    # 迭代3轮，可自行修改
    ellipses = iterative_ellipse_expansion(binary_img, initial_center, max_rounds=3)
    visualize(original_img, ellipses)