import os
import numpy as np
import pydicom
import nibabel as nib
from pydicom.errors import InvalidDicomError


def dcm2nii(dicom_folder, output_nii_path):
    """
    将CT DICOM序列文件夹转换为单个NIfTI文件
    已修复：跳过没有像素数据的DICOM文件（如标注、结构文件）
    """
    # 1. 读取文件夹内所有DICOM文件
    dicom_files = []
    for file_name in os.listdir(dicom_folder):
        file_path = os.path.join(dicom_folder, file_name)
        try:
            # 读取完整DICOM（不提前停止，才能判断是否有像素）
            dcm = pydicom.dcmread(file_path)

            # ✅ 关键修复：只保留有像素数据的DCM文件
            if hasattr(dcm, "PixelData") and dcm.PixelData is not None:
                dicom_files.append((file_path, dcm))

        except InvalidDicomError:
            continue
        except Exception as e:
            # 跳过损坏/无法读取的文件
            continue

    if not dicom_files:
        raise ValueError("未找到带图像的DICOM切片！")

    # 2. 按切片位置排序（CT必须按Z轴排序）
    dicom_files.sort(key=lambda x: float(x[1].ImagePositionPatient[2]))
    sorted_dcms = [dcm for (path, dcm) in dicom_files]

    print(f"✅ 有效切片数量：{len(sorted_dcms)}")

    # 3. 读取像素数据
    slices = []
    for dcm in sorted_dcms:
        try:
            # 读取CT真实HU值
            slope = getattr(dcm, "RescaleSlope", 1)
            intercept = getattr(dcm, "RescaleIntercept", 0)
            pixel_array = dcm.pixel_array * slope + intercept
            slices.append(pixel_array)
        except:
            continue

    if not slices:
        raise ValueError("所有DICOM文件都无法读取图像！")

    # 构建3D图像
    volume = np.stack(slices, axis=0)

    # 4. 获取空间信息
    ref_dcm = sorted_dcms[0]
    pixel_spacing = list(getattr(ref_dcm, "PixelSpacing", [1.0, 1.0]))
    slice_thickness = getattr(ref_dcm, "SliceThickness", 1.0)
    spacing = [slice_thickness] + pixel_spacing

    # 5. 仿射矩阵
    affine = np.eye(4)
    np.fill_diagonal(affine, spacing + [1])

    # 6. 保存NIfTI
    nii_img = nib.Nifti1Image(volume, affine)
    nib.save(nii_img, output_nii_path)

    print(f"\n🎉 转换成功！")
    print(f"📁 输入：{dicom_folder}")
    print(f"📄 输出：{output_nii_path}")
    print(f"📊 图像尺寸：{volume.shape}")


# ====================== 只需要改这里 ======================
if __name__ == "__main__":
    # 你的CT切片文件夹路径
    DICOM_FOLDER = r"data/input/pig_02"

    # 输出nii文件
    OUTPUT_NII = r"data/output/pig_lung_02.nii"
    # ======================================================

    dcm2nii(DICOM_FOLDER, OUTPUT_NII)