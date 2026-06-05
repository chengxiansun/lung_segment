import nibabel as nib
import numpy as np
from scipy.ndimage import binary_opening  # 开运算函数

# ====================== 请修改这里 ======================
input_path = "../trunk_branch_growing_result1.nii"  # 你的原始nii文件路径
output_path = "opened_mask.nii"   # 输出文件保存路径
# ========================================================

# 1. 读取nii文件
img = nib.load(input_path)
data = img.get_fdata()  # 获取数组数据

# 2. 确保是二值数据（0和1）
data_binary = (data > 0.5).astype(np.uint8)

# 3. 定义结构元素（控制开运算大小）
# 3x3x3 是最常用的，想更强去噪就改成 5x5x5
structure = np.ones((3, 3, 3))

# 4. 执行开运算（核心步骤）
opened_data = binary_opening(data_binary, structure=structure).astype(np.uint8)

# 5. 保存结果
new_img = nib.Nifti1Image(opened_data, img.affine, img.header)
nib.save(new_img, output_path)

print(f"✅ 开运算完成！文件已保存到：{output_path}")
print(f"原始非0像素：{np.sum(data_binary)}")
print(f"开运算后非0像素：{np.sum(opened_data)}")