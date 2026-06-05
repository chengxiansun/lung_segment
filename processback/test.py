import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize


class GradientDirDefectFitter:
    def __init__(self, image_path, max_iter=30, distance_threshold=10, angle_thresh=20):
        self.original_img = np.full((100, 100),255, dtype=np.uint8)
        cv2.rectangle(self.original_img, (5, 5), (50, 50), 0, -1)
        print(self.original_img)
        _, self.binary_img = cv2.threshold(self.original_img, 127, 255, cv2.THRESH_BINARY)
        self.max_iter = max_iter
        self.distance_threshold = distance_threshold
        self.angle_thresh = angle_thresh
        self.height, self.width = self.binary_img.shape
        self.fixed_img = self.binary_img.copy()
        self.defect_mask = None
        self.all_defect_centers = []
        self.segmented_centers = []

        # 梯度方向矩阵（用于输出）
        self.grad_direction_matrix = None

    def compute_gradient_direction(self, gray):
        """计算梯度方向（核心）"""
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        print("----x梯度-----")
        print(grad_x)
        print("----y梯度-----")
        print(grad_y)
        # --------------------------
        # 🔥 梯度方向矩阵（弧度）
        # --------------------------
        grad_dir = np.arctan2(grad_y, grad_x)

        # 保存到类变量，方便输出
        self.grad_direction_matrix = grad_dir

        return grad_dir, grad_x, grad_y

    def detect_defects_by_gradient_direction(self):
        gray = self.binary_img
        grad_dir, grad_x, grad_y = self.compute_gradient_direction(gray)

        dir_change = np.zeros_like(gray, dtype=np.float32)
        for y in range(1, self.height - 1):
            for x in range(1, self.width - 1):
                center = grad_dir[y, x]
                neighbors = grad_dir[y - 1:y + 2, x - 1:x + 2].flatten()
                diffs = np.abs(neighbors - center)
                diffs = np.minimum(diffs, 2 * np.pi - diffs)
                dir_change[y, x] = np.mean(diffs) * (180 / np.pi)

        self.defect_mask = (dir_change > self.angle_thresh).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        self.defect_mask = cv2.morphologyEx(self.defect_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(self.defect_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        defect_centers = []
        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                defect_centers.append((cx, cy))

        self.all_defect_centers = defect_centers
        print(f"检测到缺陷点数量：{len(defect_centers)}")
        return defect_centers

    def sort_and_segment_defects(self):
        if not self.all_defect_centers:
            return []
        sorted_centers = sorted(self.all_defect_centers, key=lambda p: p[0])
        segments = []
        current_seg = [sorted_centers[0]]
        for i in range(1, len(sorted_centers)):
            prev_x = current_seg[-1][0]
            curr_x = sorted_centers[i][0]
            if abs(curr_x - prev_x) > self.distance_threshold:
                segments.append(current_seg)
                current_seg = [sorted_centers[i]]
            else:
                current_seg.append(sorted_centers[i])
        segments.append(current_seg)

        seg_centers = [(int(np.mean([p[0] for p in s])), int(np.mean([p[1] for p in s]))) for s in segments]
        self.segmented_centers = seg_centers
        print(f"分为 {len(segments)} 个区间")
        return seg_centers

    def gradient_residual_loss(self, params, center):
        cx, cy = center
        a, b = params
        if not (0 < a < 10 and 0 < b < 5):
            return np.inf
        ellipse_mask = np.zeros_like(self.binary_img)
        cv2.ellipse(ellipse_mask, (cx, cy), (int(round(a)), int(round(b))), 0, 0, 360, 255, -1)
        gx = cv2.Sobel(self.binary_img, cv2.CV_64F, 1, 0, 3)
        gy = cv2.Sobel(self.binary_img, cv2.CV_64F, 0, 1, 3)
        grad_mag = gx ** 2 + gy ** 2
        in_mask = ellipse_mask == 255
        if not np.any(in_mask):
            return np.inf
        return abs(np.mean(grad_mag[in_mask]) - np.mean(grad_mag[~in_mask]))

    def optimize_ellipse(self, center):
        best_loss = np.inf
        best_params = [5.0, 2.0]
        print(f"\n处理中心：{center}")
        for i in range(self.max_iter):
            res = minimize(lambda p: self.gradient_residual_loss(p, center),
                           best_params, method="L-BFGS-B", bounds=[(0.1, 9.9), (0.1, 4.9)])
            if res.fun < best_loss:
                best_loss = res.fun
                best_params = res.x
            print(f"  迭代{i + 1} | 残差={best_loss:.1f} | a={best_params[0]:.1f}, b={best_params[1]:.1f}")
            if best_loss < 1:
                break
        return best_params

    def process_all(self):
        self.detect_defects_by_gradient_direction()
        self.sort_and_segment_defects()
        for center in self.segmented_centers:
            a, b = self.optimize_ellipse(center)
            cv2.ellipse(self.fixed_img, center, (int(round(a)), int(round(b))), 0, 0, 360, 255, -1)
        self.fixed_img = cv2.medianBlur(self.fixed_img, 3)

    # ==================================================================
    # 🔥 【你要的功能】输出梯度方向矩阵
    # ==================================================================
    def print_gradient_direction_matrix(self):
        print("\n" + "=" * 60)
        print("           🔥 梯度方向矩阵（单位：弧度）")
        print("=" * 60)
        print(self.grad_direction_matrix)

        # 保存成文件方便查看
        np.savetxt("gradient_direction_matrix.txt", self.grad_direction_matrix, fmt="%.4f")
        print("\n✅ 梯度方向矩阵已保存至：gradient_direction_matrix.txt")

    def show_gradient_direction_image(self):
        """可视化梯度方向图"""
        dir_normalized = ((self.grad_direction_matrix + np.pi) / (2 * np.pi) * 255).astype(np.uint8)
        cv2.imwrite("gradient_direction.png", dir_normalized)
        print("✅ 梯度方向可视化图像已保存：gradient_direction.png\n")

        plt.figure(figsize=(8, 6))
        plt.imshow(dir_normalized, cmap="hsv")
        plt.title("Gradient Direction Map")
        plt.axis("off")
        plt.show()

    def show_and_save(self):
        plt.figure(figsize=(16, 5))
        plt.subplot(131), plt.imshow(self.original_img, cmap='gray'), plt.title('Original'), plt.axis('off')
        plt.subplot(132), plt.imshow(self.defect_mask, cmap='gray'), plt.title('Defects'), plt.axis('off')
        plt.subplot(133), plt.imshow(self.fixed_img, cmap='gray'), plt.title('Repaired'), plt.axis('off')
        plt.tight_layout()
        plt.show()


# ==================== 运行 ====================
if __name__ == "__main__":
    IMAGE_PATH = "your_binary_image.png"

    fitter = GradientDirDefectFitter(
        image_path=IMAGE_PATH,
        max_iter=30,
        distance_threshold=10,
        angle_thresh=20
    )

    fitter.process_all()

    # --------------------------
    # 🔥 输出梯度方向矩阵
    # --------------------------
    fitter.print_gradient_direction_matrix()
    fitter.show_gradient_direction_image()

    fitter.show_and_save()