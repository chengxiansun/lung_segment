import nibabel as nib
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from PIL import Image
from collections import defaultdict
import json


class GrowingCircleTracker:
    def __init__(self, nii_path, initial_step=3.0, slice_size=50, min_radius=2.0, max_radius=15.0,
                 circularity_threshold=(0.7, 1.3), min_contour_area=5):
        """
        初始化生长式圆形跟踪器（精确切片位置版本）

        参数:
            nii_path: NIfTI文件路径
            initial_step: 初始步长（体素单位）
            slice_size: 每个切片的大小（正方形）
            min_radius: 最小检测半径
            max_radius: 最大检测半径
            circularity_threshold: 圆度阈值范围 (min, max)
            min_contour_area: 最小轮廓面积
        """
        # 加载NIfTI数据
        self.img = nib.load(nii_path)
        self.data = self.img.get_fdata()
        self.affine = self.img.affine
        self.shape = self.data.shape
        self.voxel_size = np.abs(np.diag(self.affine)[:3])  # 获取体素大小

        # 算法参数
        self.initial_step = initial_step
        self.slice_size = slice_size
        self.half_slice = slice_size // 2  # 15 for 30x30
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.circularity_threshold = circularity_threshold
        self.min_contour_area = min_contour_area

        # 生长状态
        self.active_branches = []  # 活跃的生长分支
        self.all_branches_history = []  # 所有分支的历史记录
        self.branch_id_counter = 0

        # 输出目录
        self.output_folder = "temp_growing_precise"
        os.makedirs(self.output_folder, exist_ok=True)

    def extract_plane_slice(self, center_point, normal_vector):
        """
        提取3D空间中指定点处垂直于法线的30x30小切片
        超出边界时自动用0填充

        参数:
            center_point: 切片中心点坐标 (x, y, z) - 必须是3D空间中的精确点
            normal_vector: 切片法线向量 (nx, ny, nz) - 切片平面垂直于此向量

        返回:
            slice_data: 30x30的2D切片数据
            plane_basis: 平面的两个正交基向量 (u, v)
        """
        # 归一化法线向量
        normal = normal_vector / np.linalg.norm(normal_vector)
        print(f"切片中心点坐标 ({center_point}),切片法线向量({normal})")

        # 生成平面的两个正交基向量
        # 选择一个不与法线平行的向量作为初始方向
        if abs(normal[0]) < 0.9:
            u = np.array([1, 0, 0])
        else:
            u = np.array([0, 1, 0])

        # 正交化
        u = u - np.dot(u, normal) * normal
        u = u / np.linalg.norm(u)
        v = np.cross(normal, u)

        # 生成30x30平面上的网格点
        # 坐标范围: [-15, 14] 共30个点，中心点在(0,0)
        x = np.arange(-self.half_slice, self.half_slice)
        y = np.arange(-self.half_slice, self.half_slice)
        xx, yy = np.meshgrid(x, y)

        # 计算每个网格点对应的3D坐标
        points_3d = (center_point[np.newaxis, np.newaxis, :] +
                     xx[:, :, np.newaxis] * u +
                     yy[:, :, np.newaxis] * v)

        # 使用最近邻插值提取切片（适合mask数据）
        # mode='constant' 超出边界自动填充0，cval=0
        slice_data = map_coordinates(self.data,
                                     [points_3d[..., 0],
                                      points_3d[..., 1],
                                      points_3d[..., 2]],
                                     order=0,  # 最近邻插值，保持mask二值性
                                     mode='constant',
                                     cval=0.0)

        print("下一张切片坐标")
        print("=" * 30)
        return slice_data, (u, v)

    def \
            detect_circles_in_slice(self, slice_data):
        """
        在30x30小切片中检测符合条件的圆形

        参数:
            slice_data: 30x30的2D切片数据

        返回:
            circles: 检测到的圆列表 [(cx, cy, radius), ...]
                     cx, cy是相对于切片左上角的坐标(0-29)
        """
        # 转换为uint8格式
        mask_uint8 = (slice_data * 255).astype(np.uint8)

        # 寻找轮廓
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        circles = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_contour_area:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(cnt)

            # 半径筛选
            if radius < self.min_radius or radius > self.max_radius:
                continue

            # 圆度筛选
            circle_area = np.pi * (radius ** 2)
            circularity = area / circle_area

            if (self.circularity_threshold[0] < circularity <
                    self.circularity_threshold[1]):
                circles.append((cx, cy, radius))

        return circles

    def convert_slice_2d_to_3d(self, circle_2d, slice_center_3d, plane_basis):
        """
        将切片上的2D圆心坐标转换为3D空间中的精确坐标

        参数:
            circle_2d: 切片上的2D圆 (cx, cy, radius)
            slice_center_3d: 切片在3D空间中的中心点
            plane_basis: 切片平面的两个基向量 (u, v)

        返回:
            circle_3d: 3D空间中的圆 (x, y, z, radius)
        """
        cx, cy, r = circle_2d
        u, v = plane_basis

        # 2D坐标(0-29)转换为相对于切片中心的偏移
        offset_x = cx - self.half_slice
        offset_y = cy - self.half_slice

        # 转换为3D空间中的精确坐标
        point_3d = slice_center_3d + offset_x * u + offset_y * v

        return (point_3d[0], point_3d[1], point_3d[2], r)

    def initialize_growth(self):
        """
        初始化生长过程：从X轴末端开始，找到初始圆
        """
        print("🔍 初始化生长过程...")

        # 从X轴末端开始向前搜索初始圆
        x_dim = self.shape[0]
        initial_circles_found = False

        for x in range(x_dim - 1, max(0, x_dim - 100), -1):
            # 提取YZ平面切片（初始切片平面）
            slice_yz = self.data[x, :, :]
            if np.max(slice_yz) == 0:
                continue

            # 检测圆
            circles = self.detect_circles_in_slice(slice_yz)

            if circles:
                print(f"✅ 在X={x}处找到{len(circles)}个初始圆")

                # 初始切片平面的参数
                initial_slice_center = np.array([x, self.shape[1] // 2, self.shape[2] // 2])
                initial_normal = np.array([-1, 0, 0])  # X轴负方向
                initial_plane_basis = (np.array([0, 1, 0]), np.array([0, 0, 1]))  # Y和Z轴

                # 初始化生长分支
                for circle_2d in circles:
                    # 将初始切片上的2D圆心转换为3D空间中的精确坐标,由于跟切片相关，初始化的坐标直接设置
                    # circle_3d = self.convert_slice_2d_to_3d(
                    #     circle_2d, initial_slice_center, initial_plane_basis
                    # )
                    z, y, r = circle_2d
                    circle_3d = (x, y, z, r)
                    center_3d = np.array(circle_3d[:3])
                    print(f"初始点坐标{center_3d}")
                    print(self.data[int(center_3d[0]), int(center_3d[1]), int(center_3d[2])])
                    radius = circle_3d[3]

                    branch = {
                        'id': self.branch_id_counter,
                        'center': center_3d,  # 当前圆在3D空间中的精确中心
                        'normal': initial_normal,  # 当前切片平面的法线方向
                        'radius': radius,
                        'step': self.initial_step,
                        'history': [(center_3d.copy(), initial_normal.copy(), radius)],
                        'active': True
                    }

                    self.active_branches.append(branch)
                    self.branch_id_counter += 1

                initial_circles_found = True
                break

        if not initial_circles_found:
            print("❌ 未找到任何初始圆，生长终止")
            return False

        return True

    def grow_one_step(self):
        """
        执行一步生长：
        1. 对于每个活跃分支，从其当前3D圆心出发，沿法线方向移动step距离
        2. 在新位置提取垂直于法线的30x30切片
        3. 在新切片中检测圆
        4. 匹配并更新分支
        5. 为未匹配的圆创建新分支
        """
        if not self.active_branches:
            return False

        print(f"\n📌 执行生长步骤，当前活跃分支数: {len(self.active_branches)}")

        new_active_branches = []
        all_new_circles_global = []  # 收集所有新检测到的圆用于分支创建

        # 逐个处理每个活跃分支
        for branch in self.active_branches:
            branch_id = branch['id']
            current_circle_center_3d = branch['center']  # 当前圆在3D空间中的精确中心
            current_normal = branch['normal']  # 当前切片平面的法线方向
            current_radius = branch['radius']

            # ==============================================
            # 核心修正：精确计算新切片的位置
            # ==============================================
            # 1. 从当前圆的3D圆心出发，沿法线方向移动step距离
            #    这就是新切片的中心点
            new_slice_center_3d = current_circle_center_3d + current_normal * self.initial_step

            # 2. 检查新切片中心点是否超出数据边界
            #    只要中心点在数据范围内就继续（边缘会自动填充0）
            if (new_slice_center_3d[0] < 0 or new_slice_center_3d[0] >= self.shape[0] or
                    new_slice_center_3d[1] < 0 or new_slice_center_3d[1] >= self.shape[1] or
                    new_slice_center_3d[2] < 0 or new_slice_center_3d[2] >= self.shape[2]):
                print(f"⚠️ 分支{branch_id}: 新切片中心点超出边界，停止生长")
                continue

            # 3. 在新位置提取垂直于当前法线的30x30切片
            new_slice_data, new_plane_basis = self.extract_plane_slice(
                new_slice_center_3d, current_normal
            )
            # 4. 在新切片中检测所有圆
            new_circles_2d = self.detect_circles_in_slice(new_slice_data)
            if not new_circles_2d:
                print(f"⚠️ 分支{branch_id}: 新切片中未检测到圆，停止生长")
                continue

            # 5. 将所有新检测到的2D圆转换为3D空间中的精确坐标
            new_circles_3d = []
            for circle_2d in new_circles_2d:
                circle_3d = self.convert_slice_2d_to_3d(
                    circle_2d, new_slice_center_3d, new_plane_basis
                )
                new_circles_3d.append(circle_3d)
            print("新坐标")
            print("=" * 30)
            print(new_circles_3d)
            # 6. 匹配新旧圆（最近邻匹配，距离小于2倍步长）
            distances = []
            for i, (x, y, z, r) in enumerate(new_circles_3d):
                dist = np.linalg.norm(current_circle_center_3d - np.array([x, y, z]))
                distances.append((i, dist))

            distances.sort(key=lambda x: x[1])
            best_match_idx = None

            if distances and distances[0][1] < self.initial_step * 2:
                best_match_idx = distances[0][0]
            print(distances)
            if best_match_idx is None:
                print(f"⚠️ 分支{branch_id}: 未找到匹配的圆，停止生长")
                continue

            # 7. 更新当前分支
            matched_circle_3d = new_circles_3d[best_match_idx]
            new_circle_center_3d = np.array(matched_circle_3d[:3])
            new_radius = matched_circle_3d[3]

            # 更新法线方向：从旧圆心指向新圆心（新的切片将垂直于此方向）
            new_normal = new_circle_center_3d - current_circle_center_3d
            new_normal = new_normal / np.linalg.norm(new_normal)

            # 更新分支信息
            branch['center'] = new_circle_center_3d
            branch['normal'] = new_normal
            branch['radius'] = new_radius
            branch['history'].append((new_circle_center_3d.copy(), new_normal.copy(), new_radius))

            new_active_branches.append(branch)
            print(f"✅ 分支{branch_id}: 成功生长")
            print(
                f"   旧中心: ({current_circle_center_3d[0]:.1f}, {current_circle_center_3d[1]:.1f}, {current_circle_center_3d[2]:.1f})")
            print(
                f"   新中心: ({new_circle_center_3d[0]:.1f}, {new_circle_center_3d[1]:.1f}, {new_circle_center_3d[2]:.1f})")
            print(f"   新法线: ({new_normal[0]:.3f}, {new_normal[1]:.3f}, {new_normal[2]:.3f})")
            print(f"   半径: {new_radius:.1f}")
            self.all_branches_history.append({
                "old_center":  self.np_to_python(current_circle_center_3d),
                "new_center":  self.np_to_python(new_circle_center_3d),
                "radius":  self.np_to_python(new_radius)
            })

            # 8. 收集未匹配的新圆（用于创建新分支）
            for i, circle_3d in enumerate(new_circles_3d):
                if i != best_match_idx:
                    all_new_circles_global.append((circle_3d, new_normal, branch_id))

            # 9. 保存当前分支的切片可视化
            self.visualize_branch_slice(
                new_slice_data, new_circles_2d, best_match_idx,
                branch_id, new_slice_center_3d
            )

        # 10. 处理未匹配的新圆，创建新分支
        for (circle_3d, inherited_normal, parent_branch_id) in all_new_circles_global:
            new_center = np.array(circle_3d[:3])
            new_radius = circle_3d[3]

            # 检查这个新圆是否已经被其他分支匹配
            already_matched = False
            for existing_branch in new_active_branches:
                if np.linalg.norm(existing_branch['center'] - new_center) < 1.0:
                    already_matched = True
                    break

            if not already_matched:
                new_branch = {
                    'id': self.branch_id_counter,
                    'center': new_center,
                    'normal': inherited_normal,  # 继承父分支的法线方向
                    'radius': new_radius,
                    'step': self.initial_step,
                    'history': [(new_center.copy(), inherited_normal.copy(), new_radius)],
                    'active': True,
                    'parent_id': parent_branch_id
                }

                new_active_branches.append(new_branch)
                self.branch_id_counter += 1
                print(f"🌱 创建新分支: ID={new_branch['id']}，父分支={parent_branch_id}")

        # 更新活跃分支列表
        self.active_branches = new_active_branches

        # 保存所有分支的历史
        return len(self.active_branches) > 0

    def visualize_branch_slice(self, slice_data, circles, matched_idx, branch_id, slice_center):
        """
        可视化单个分支的30x30切片及检测到的圆
        """
        # 转换为彩色图
        mask_uint8 = (slice_data * 255).astype(np.uint8)
        display_img = cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2BGR)

        # 绘制所有检测到的圆
        for i, (cx, cy, r) in enumerate(circles):
            center = (int(cx), int(cy))
            if i == matched_idx:
                # 匹配的圆用绿色（当前分支跟踪的目标）
                cv2.circle(display_img, center, int(r), (0, 255, 0), 1)
                cv2.circle(display_img, center, 1, (0, 255, 0), -1)
            else:
                # 未匹配的圆用黄色（将创建新分支）
                cv2.circle(display_img, center, int(r), (0, 255, 255), 1)
                cv2.circle(display_img, center, 1, (0, 255, 255), -1)

        # 绘制切片中心点（红色十字）
        cv2.drawMarker(display_img, (self.half_slice, self.half_slice), (0, 0, 255),
                       cv2.MARKER_CROSS, 3, 1)

        # 保存图像
        file_name = f"branch_{branch_id:03d}_x{int(slice_center[0]):04d}_y{int(slice_center[1]):04d}_z{int(slice_center[2]):04d}.png"
        cv2.imwrite(os.path.join(self.output_folder, file_name), display_img)

    def run_growth(self, max_steps=100):
        """
        运行完整的生长过程

        参数:
            max_steps: 最大生长步数
        """
        print("🚀 开始生长式圆形跟踪（精确切片位置版本）...")
        print(f"数据形状: {self.shape}")
        print(f"体素大小: {self.voxel_size}")
        print(f"切片大小: {self.slice_size}x{self.slice_size}")
        print(f"初始步长: {self.initial_step}体素")

        # 初始化
        if not self.initialize_growth():
            return

        # 生长循环
        step_count = 0
        while step_count < max_steps and self.active_branches:
            print(f"\n{'=' * 50}")
            print(f"生长步数: {step_count + 1}/{max_steps}")
            print('=' * 50)

            if not self.grow_one_step():
                break
            step_count += 1

        print(f"\n🏁 生长完成！总步数: {step_count}")
        print(f"最终活跃分支数: {len(self.active_branches)}")
        print(f"总分支数: {self.branch_id_counter}")

        # 保存最终结果
        self.save_results()

    def np_to_python(self, val):
        # 如果是 numpy 数组/矩阵，转成列表再递归处理
        if isinstance(val, np.ndarray):
            return [self.np_to_python(item) for item in val.tolist()]
        # 如果是 numpy 数值，转成 Python 原生类型
        elif isinstance(val, np.number):
            return int(val)  # 强制转整数
        # 普通数值直接返回
        return val


    def save_results(self):
        """
        保存生长结果
        """
        # ------------------- 最后保存为 JSON 文件 -------------------
        with open("branches_history.json", "w", encoding="utf-8") as f:
            json.dump(self.all_branches_history, f, indent=4, ensure_ascii=False)


def main():
    # 使用示例
    nii_file = "data/output/pig_lung_01_final_mask.nii.gz"  # 替换为你的文件名

    # 创建跟踪器并运行
    tracker = GrowingCircleTracker(
        nii_path=nii_file,
        initial_step=3.0,  # 步长可以根据你的数据调整
        slice_size=250,  # 固定30x30切片大小
        min_radius=2.0,
        max_radius=12.0,  # 30x30切片最大半径约14，这里设12留有余量
        circularity_threshold=(0.3, 1.4),  # 适当放宽圆度要求
        min_contour_area=5
    )

    tracker.run_growth(max_steps=150)


if __name__ == "__main__":
    main()
