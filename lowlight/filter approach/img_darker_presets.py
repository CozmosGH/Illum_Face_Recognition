import cv2
import numpy as np
import tkinter as tk
import os, glob, time
from skimage.util import random_noise
from blurgenerator import motion_blur as b_gen
from tkinter import ttk, filedialog, messagebox

# ---------------- Image Functions ----------------


def srgb_to_linear(img):
    """SRGB [0..1] -> Linear light"""
    return np.power(np.clip(img, 0, 1), 2.2)


def linear_to_srgb(img):
    """Linear light -> sRGB [0..1]"""
    return np.power(np.clip(img, 0, 1), 1.0 / 2.2)


def apply_exposure_linear(img_lin, exposure=0.5):
    """Scale brightness in linear space (exposure)"""
    return np.clip(img_lin * exposure, 0.0, 1.0)


def add_shot_read_noise(
    img_lin,
    read_noise=0.01,
    mode="speckle",
    s_vs_p=0.5,
    amount=0.004,
    gauss_sigma=None,
    speckle_sigma=0.1,
):
    """Adds different types of noise"""
    x = np.clip(img_lin, 0.0, 1.0).astype(np.float32)

    if mode == "gaussian":
        sigma = float(gauss_sigma if gauss_sigma is not None else read_noise)
        out = random_noise(
            x, mode="gaussian", mean=0.0, var=sigma**2, clip=True
        ).astype(np.float32)

    elif mode == "poisson":
        out = random_noise(x, mode="poisson", clip=True).astype(np.float32)

    elif mode == "s&p":
        out = random_noise(
            x, mode="s&p", amount=float(amount), salt_vs_pepper=float(s_vs_p), clip=True
        ).astype(np.float32)

    elif mode == "speckle":
        out = random_noise(
            x, mode="speckle", mean=0.0, var=float(speckle_sigma) ** 2, clip=True
        ).astype(np.float32)

    else:
        raise ValueError(f"Unknown noise mode: {mode}")

    return np.clip(out, 0.0, 1.0)


def lift_black_level(img_lin, black=0.02):
    """Raise shadows slightly"""
    return np.clip(img_lin + black, 0.0, 1.0)


def add_tint(img_lin, tint=(1.0, 1.0, 1.0)):
    """Add a tint"""
    # tint is (B, G, R) for openCV
    tb, tg, tr = tint
    out = img_lin.copy()
    out[:, :, 0] *= tb
    out[:, :, 1] *= tg
    out[:, :, 2] *= tr
    return np.clip(out, 0.0, 1.0)


def motion_blur(img, ksize=3, angle=0.0):
    """Motion blur using blurgenerator"""
    return b_gen(img, size=int(max(1, ksize)), angle=float(angle))


def vignette(img, strength=0.1):
    """Darken corners"""
    if strength <= 0:
        return img
    strength = float(np.clip(strength, 0.0, 1.0))
    h, w = img.shape[:2]
    kx, ky = (w | 1), (h | 1)
    gx = cv2.getGaussianKernel(kx, w / 3.0)
    gy = cv2.getGaussianKernel(ky, h / 3.0)
    mask = (gy @ gx.T).astype(np.float32)
    mask /= float(mask.max())
    mask = (1.0 - strength) + strength * mask
    y0 = (ky - h) // 2
    x0 = (kx - w) // 2
    mask = mask[y0 : y0 + h, x0 : x0 + w]
    if img.ndim == 3:
        mask = mask[:, :, None]
    return np.clip(img * mask, 0.0, 1.0)


def add_iso(img, luma, chroma, template_window_size, search_window_size):
    """Adds ISO (noise / grain effect)"""
    new_img = (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    iso_img = cv2.fastNlMeansDenoisingColored(
        new_img, None, luma, chroma, template_window_size, search_window_size
    )
    return iso_img.astype(np.float32) / 255.0


def dim_light_colors(img, strength=0, thresh=None):
    """Reduce saturation in brighter zones"""
    if strength <= 0:
        return img
    f = np.clip(img, 0.0, 1.0).astype(np.float32)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)  # Hue Saturation Value
    V = hsv[..., 2]
    smooth = np.clip(
        (V - float(thresh)) / max(0.000001, 1.0 - float(thresh)), 0.0, 1.0
    )  # Avoids sharp cutoffs
    hsv[..., 1] *= 1.0 - strength * smooth  # Desaturate brights
    hsv[..., 2] *= 1.0 - 0.4 * strength * smooth  # Dim highlights
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ---------------- Main Pipeline ----------------


def simulate_lowlight_bgr(img_bgr, p):
    """Full low light effect pipeline"""
    img = img_bgr.astype(np.float32) / 255.0

    # 1) Linear light
    img_lin = srgb_to_linear(img)

    # 2) Lower exposure
    img_lin = apply_exposure_linear(img_lin, p["exposure"])

    # 3) Add noise
    img_lin = add_shot_read_noise(img_lin, p.get("read_noise", 0.01))

    # 4) Black level
    img_lin = lift_black_level(img_lin, p["black"])

    # 5) Tint
    tint = p["tint"]
    img_lin = add_tint(img_lin, tint)

    # 6) Back to sRGB
    out = linear_to_srgb(img_lin)

    # 7) Add ISO
    if p.get("ISO") is not None:
        iso_range = p["ISO"]
        out = add_iso(
            out,
            iso_range[0],
            iso_range[1],
            template_window_size=7,
            search_window_size=21,
        )

    # 8) Motion blur
    out = motion_blur(out, p.get("blur", 5), p.get("angle", 0.0))

    # 9) Vignette
    out = vignette(out, p["vignette"])

    # 10) Dim bright colors
    out = dim_light_colors(out, strength=p.get("color_dim", 0.0), thresh=0.65)

    return np.clip(out, 0.0, 1.0)


# ---------------- Presets (dim / dark / verydark) ----------------
# !!! Change these ranges to adjust the presets !!!


def preset_params(name, rng, include_iso=False):
    if name == "dim":
        params = dict(
            exposure=float(rng.uniform(0.40, 0.55)),
            read_noise=float(rng.uniform(0.004, 0.01)),
            black=float(rng.uniform(0.005, 0.012)),
            blur=int(rng.integers(1, 3)),
            angle=float(rng.uniform(0, 180)),
            vignette=float(rng.uniform(0.05, 0.10)),
            tint=(
                float(rng.uniform(0.98, 1.05)),
                float(rng.uniform(0.98, 1.05)),
                float(rng.uniform(0.95, 1.02)),
            ),
            shot_scale=4096.0,
            min_mean=0.07,
            ISO=None,
            color_dim=float(rng.uniform(0.03, 0.08)),
            tag="dim",
        )
        if include_iso:
            params["ISO"] = (3, 4)
        return params
    elif name == "dark":
        params = dict(
            exposure=float(rng.uniform(0.20, 0.30)),
            read_noise=float(rng.uniform(0.01, 0.016)),
            black=float(rng.uniform(0.015, 0.025)),
            blur=int(rng.integers(4, 6)),
            angle=float(rng.uniform(0, 180)),
            vignette=float(rng.uniform(0.10, 0.15)),
            tint=(
                float(rng.uniform(1.03, 1.12)),
                float(rng.uniform(0.96, 1.04)),
                float(rng.uniform(0.80, 0.92)),
            ),
            shot_scale=4096.0,
            min_mean=0.060,
            ISO=None,
            color_dim=float(rng.uniform(0.10, 0.18)),
            tag="dark",
        )
        if include_iso:
            params["ISO"] = (6, 8)
        return params
    elif name == "verydark":
        params = dict(
            exposure=float(rng.uniform(0.05, 0.15)),
            read_noise=float(rng.uniform(0.016, 0.024)),
            black=float(rng.uniform(0.030, 0.050)),
            blur=int(rng.integers(6, 9)),
            angle=float(rng.uniform(0, 180)),
            vignette=float(rng.uniform(0.15, 0.20)),
            tint=(
                float(rng.uniform(1.05, 1.12)),
                float(rng.uniform(0.95, 1.03)),
                float(rng.uniform(0.78, 0.88)),
            ),
            shot_scale=4096.0,
            min_mean=0.050,
            ISO=None,
            color_dim=float(rng.uniform(0.18, 0.28)),
            tag="verydark",
        )
        if include_iso:
            params["ISO"] = (10, 13)
        return params
    else:
        raise ValueError("Unknown preset")


# ---------------- I/O helpers ----------------


def process_one_path(in_path, out_dir, params):
    img_bgr = cv2.imread(in_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read {in_path}")
    out = simulate_lowlight_bgr(img_bgr, params)
    out8 = (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    base = os.path.splitext(os.path.basename(in_path))[0]
    out_name = f"{base}_lowlight_{params.get('tag', 'manual')}.jpg"
    out_path = os.path.join(out_dir, out_name)
    cv2.imwrite(out_path, out8)
    return out_path


# ---------------- GUI ----------------


class App(tk.Tk):

    def __init__(self):
        super().__init__()
        ttk.Style().theme_use("clam")
        # Initialize main window
        self.title("Low Light Image Generator")
        self.geometry("500x520")
        self.resizable(False, False)
        self.mode = tk.StringVar(value="file")
        self.input_path = tk.StringVar(value="")
        self.glob_pattern = tk.StringVar(value="*.jpg")
        self.output_dir = tk.StringVar(value="")
        self.seed = tk.IntVar(value=0)
        self.preset_name = tk.StringVar(value="verydark")
        self.use_iso_presets = tk.BooleanVar(value=False)
        self._build()

    def _build(self):
        # Layout
        pad = {"padx": 8, "pady": 6}
        frm_in = ttk.LabelFrame(self, text="Input")
        frm_in.place(x=10, y=10, width=480, height=120)
        ttk.Radiobutton(
            frm_in, text="Single file", variable=self.mode, value="file"
        ).grid(row=0, column=0, sticky="w", **pad)
        ttk.Radiobutton(frm_in, text="Folder", variable=self.mode, value="folder").grid(
            row=1, column=0, sticky="w", **pad
        )
        ttk.Button(frm_in, text="Choose File", command=self.choose_file).grid(
            row=0, column=1, **pad
        )
        ttk.Button(frm_in, text="Choose Folder", command=self.choose_folder).grid(
            row=1, column=1, **pad
        )
        ttk.Label(frm_in, text="Glob:").grid(row=1, column=2, sticky="e", **pad)
        ttk.Entry(frm_in, width=14, textvariable=self.glob_pattern).grid(
            row=1, column=3, **pad
        )
        ttk.Label(self, textvariable=self.input_path, foreground="black").place(
            x=10, y=130, width=780, height=18
        )
        frm_out = ttk.LabelFrame(self, text="Output")
        frm_out.place(x=10, y=155, width=480, height=120)
        ttk.Button(
            frm_out, text="Choose Output Folder", command=self.choose_output
        ).grid(row=0, column=0, **pad)
        ttk.Label(frm_out, textvariable=self.output_dir, foreground="black").grid(
            row=0, column=1, sticky="w", **pad
        )
        ttk.Checkbutton(frm_out, text="ISO", variable=self.use_iso_presets).grid(
            row=2, column=0, sticky="w", **pad
        )
        frm_opt = ttk.LabelFrame(self, text="Options")
        frm_opt.place(x=10, y=285, width=480, height=60)
        ttk.Label(frm_opt, text="Seed").grid(row=0, column=0, sticky="e", **pad)
        ttk.Entry(frm_opt, width=10, textvariable=self.seed).grid(
            row=0, column=1, sticky="w", **pad
        )
        frm_mode = ttk.LabelFrame(self, text="Mode")
        frm_mode.place(x=10, y=355, width=480, height=70)
        ttk.Label(frm_mode, text="Preset").grid(row=0, column=0, sticky="e", **pad)
        self.cmb_preset = ttk.Combobox(
            frm_mode,
            values=["dim", "dark", "verydark"],
            state="readonly",
            textvariable=self.preset_name,
            width=18,
        )
        self.cmb_preset.grid(row=0, column=1, sticky="w", **pad)
        ttk.Button(self, text="Preview", command=self.preview_one).place(
            x=100, y=430, width=100, height=36
        )
        ttk.Button(self, text="Run", command=self.run_batch).place(
            x=300, y=430, width=100, height=36
        )
        self.status = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.status, foreground="#555").place(
            x=10, y=470, width=780, height=20
        )

    def choose_file(self):
        p = filedialog.askopenfilename(
            title="Choose image file",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if p:
            self.input_path.set(p)
            self.mode.set("file")

    def choose_folder(self):
        p = filedialog.askdirectory(title="Choose input folder")
        if p:
            self.input_path.set(p)
            self.mode.set("folder")

    def choose_output(self):
        p = filedialog.askdirectory(title="Choose output folder")
        if p:
            self.output_dir.set(p)

    def preview_one(self):
        """Show a side by side preview for one file"""
        if not self.input_path.get():
            messagebox.showerror("Error", "Pick an input file or folder")
            return
        if self.mode.get() == "file":
            path = self.input_path.get()
        else:
            pat = self.glob_pattern.get().strip() or "*.jpg"
            cands = sorted(glob.glob(os.path.join(self.input_path.get(), pat)))
            if not cands:
                messagebox.showerror("Error", f"No files matched pattern: {pat}")
                return
            path = cands[0]

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Error", f"Failed to read {path}")
            return
        rng = np.random.default_rng(int(self.seed.get()))
        params = preset_params(
            self.preset_name.get(), rng, include_iso=self.use_iso_presets.get()
        )
        # Show preview (side by side)
        out = simulate_lowlight_bgr(img, params)
        side = np.hstack([img, (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)])
        cv2.imshow("Preview (Left: original / Right: low light)", side)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def run_batch(self):
        in_path = self.input_path.get().strip()
        out_dir = self.output_dir.get().strip()
        if not in_path:
            messagebox.showerror("Error", "Choose an input file or folder")
            return
        if not out_dir:
            messagebox.showerror("Error", "Choose an output folder")
            return
        os.makedirs(out_dir, exist_ok=True)

        if self.mode.get() == "folder":
            pat = self.glob_pattern.get().strip() or "*.jpg"
            paths = sorted(glob.glob(os.path.join(in_path, pat)))
            if not paths:
                messagebox.showerror("Error", f"No files matched pattern: {pat}")
                return
        else:
            paths = [in_path]

        rng = np.random.default_rng(int(self.seed.get()))

        done = 0
        t0 = time.time()
        for pth in paths:
            params = preset_params(
                self.preset_name.get(), rng, include_iso=self.use_iso_presets.get()
            )
            process_one_path(pth, out_dir, params)
            done += 1

        secs = time.time() - t0
        self.status.set(f"Done: {done} images -> {out_dir} ({secs:.1f}s)")
        messagebox.showinfo("Done", f"Processed {done} image(s).\nSaved to:\n{out_dir}")


if __name__ == "__main__":
    App().mainloop()

# https://github.com/NatLee/Blur-Generator
# https://www.geeksforgeeks.org/python/python-opencv-cv2-cvtcolor-method
# https://docs.opencv.org/4.x/d3/dc1/tutorial_basic_linear_transform.html
# https://stackoverflow.com/questions/22654770/creating-vignette-filter-in-opencv
# https://stackoverflow.com/questions/44865023/how-can-i-create-a-circular-mask-for-a-numpy-array
# https://stackoverflow.com/questions/57030125/automatically-adjusting-brightness-of-image-with-opencv
# https://medium.com/%40ms_somanna/guide-to-adding-noise-to-your-data-using-python-and-numpy-c8be815df524
# https://stackoverflow.com/questions/18951500/automatically-remove-hot-dead-pixels-from-an-image-in-python
# https://stackoverflow.com/questions/71831042/generate-simulate-noise-for-images-in-python-to-resemble-high-iso-shoot
# https://stackoverflow.com/questions/22937589/how-to-add-noise-gaussian-salt-and-pepper-etc-to-image-in-python-with-opencv
