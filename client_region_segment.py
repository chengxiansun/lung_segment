import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons


class NiftiLineDrawer:
    def __init__(self, nii_path):
        # 1. Load NIfTI data
        self.nii_path = nii_path
        self.load_nifti()

        # 2. Initialize variables
        self.current_slice = self.data.shape[2] // 2
        self.view_mode = 'axial'
        self.current_line = []
        self.all_lines = []

        # 3. Create main window
        self.fig, self.ax = plt.subplots(figsize=(12, 9))
        plt.subplots_adjust(left=0.05, bottom=0.25, right=0.85)

        # 4. UI
        self.init_ui()

        # 5. Mouse events
        self.cid_press = self.fig.canvas.mpl_connect('button_press_event', self.on_mouse_press)
        self.cid_release = self.fig.canvas.mpl_connect('button_release_event', self.on_mouse_release)

        # 6. First display
        self.update_image()
        plt.show()

    def load_nifti(self):
        nifti_img = nib.load(self.nii_path)
        self.data = nifti_img.get_fdata()
        self.affine = nifti_img.affine
        print(f"Data shape (X, Y, Z): {self.data.shape}")
        print(f"Value range: {np.min(self.data):.1f} ~ {np.max(self.data):.1f}")

    def get_current_slice_data(self):
        if self.view_mode == 'axial':
            return self.data[:, :, self.current_slice]
        elif self.view_mode == 'coronal':
            return self.data[:, self.current_slice, :]
        else:
            return self.data[self.current_slice, :, :]

    def update_image(self):
        self.ax.clear()
        slice_data = self.get_current_slice_data()
        self.ax.imshow(slice_data.T, cmap='gray', origin='lower')

        for line in self.all_lines:
            pts = np.array(line)
            self.ax.plot(pts[:, 0], pts[:, 1], 'r-', linewidth=2)

        if len(self.current_line) > 0:
            pts = np.array(self.current_line)
            self.ax.plot(pts[:, 0], pts[:, 1], 'r-', linewidth=2)

        self.ax.set_title(f'{self.view_mode} view - Slice {self.current_slice}')
        self.fig.canvas.draw_idle()

    def on_mouse_press(self, event):
        if event.inaxes != self.ax:
            return
        self.current_line = [(event.xdata, event.ydata)]

    def on_mouse_release(self, event):
        if event.inaxes != self.ax or len(self.current_line) == 0:
            return

        self.current_line.append((event.xdata, event.ydata))
        self.all_lines.append(self.current_line)

        # ===================== 输出 3D 坐标 (X,Y,Z) =====================

        for i, (x_pix, y_pix) in enumerate(self.current_line):
            x = int(round(x_pix))
            y = int(round(y_pix))

            if self.view_mode == 'axial':
                X = x
                Y = y
                Z = self.current_slice
            elif self.view_mode == 'coronal':
                X = x
                Y = self.current_slice
                Z = y
            else:  # sagittal
                X = self.current_slice
                Y = x
                Z = y
            if i==0:
                print(f"  [ ({X:4d}, {Y:4d}, {Z:4d})",end='')
            else:

                print(f"  , ({X:4d}, {Y:4d}, {Z:4d})]")


        # ===============================================================

        self.current_line = []
        self.update_image()

    def init_ui(self):
        # Slice slider
        ax_slice = plt.axes([0.1, 0.1, 0.65, 0.03])
        max_slice = self.get_max_slice()
        self.slice_slider = Slider(ax_slice, 'Slice', 0, max_slice, valinit=self.current_slice, valstep=1)
        self.slice_slider.on_changed(self.update_slice)

        # View mode
        ax_view = plt.axes([0.88, 0.6, 0.1, 0.15])
        self.view_radio = RadioButtons(ax_view, ['axial', 'coronal', 'sagittal'], active=0)
        self.view_radio.on_clicked(self.change_view)

        # Clear button
        ax_clear = plt.axes([0.88, 0.3, 0.1, 0.05])
        self.clear_btn = Button(ax_clear, 'Clear Lines', color='lightcoral')
        self.clear_btn.on_clicked(self.clear_lines)

    def get_max_slice(self):
        if self.view_mode == 'axial':
            return self.data.shape[2] - 1
        elif self.view_mode == 'coronal':
            return self.data.shape[1] - 1
        else:
            return self.data.shape[0] - 1

    def update_slice(self, val):
        self.current_slice = int(val)
        self.update_image()

    def change_view(self, label):
        self.view_mode = label
        self.current_slice = self.get_max_slice() // 2
        self.slice_slider.set_val(self.current_slice)
        self.slice_slider.valmax = self.get_max_slice()
        self.update_image()

    def clear_lines(self, event):
        self.all_lines = []
        self.current_line = []
        self.update_image()
        print("All lines cleared!")


# ===================== RUN =====================
if __name__ == "__main__":
    # NII_FILE_PATH = "new_segment.nii"  # Replace with your file path ct_output.nii
    NII_FILE_PATH = "ct_output.nii"  # Replace with your file path
    app = NiftiLineDrawer(NII_FILE_PATH)