"""
Script to use with DPR repo. Place it in the same directory as testNetwork_demo_512.py.
Takes in 112x112 face images, upscales to 512x512 then downscales back to 112x112.
This script mirrors the subdirectory given.
"""
import sys
sys.path.append('model')
sys.path.append('utils')

from utils_SH import *
import os
import cv2
import time
import torch
import numpy as np
from torch.autograd import Variable
from torchvision.utils import make_grid

# ---------------- create normal for rendering half sphere ------
img_size = 256
x = np.linspace(-1, 1, img_size)
z = np.linspace(1, -1, img_size)
x, z = np.meshgrid(x, z)

mag = np.sqrt(x**2 + z**2)
valid = mag <=1
y = -np.sqrt(1 - (x*valid)**2 - (z*valid)**2)
x = x * valid
y = y * valid
z = z * valid
normal = np.concatenate((x[...,None], y[...,None], z[...,None]), axis=2)
normal = np.reshape(normal, (-1, 3))
#-----------------------------------------------------------------

# --- Tkinter pick input/output roots ---
from tkinter import Tk, filedialog, messagebox
Tk().withdraw()
in_root = filedialog.askdirectory(title='Select input root (contains subfolders of 112x112 images)')
if not in_root:
    messagebox.showerror('Error', 'No input directory selected.')
    raise SystemExit(1)
out_root = filedialog.askdirectory(title='Select output root.')
if not out_root:
    messagebox.showerror('Error', 'No output directory selected.')
    raise SystemExit(1)

modelFolder = 'trained_model/'

# load model
from defineHourglass_512_gray_skip import *
my_network = HourglassNet()
my_network.load_state_dict(torch.load(os.path.join(modelFolder, 'trained_model_03.t7')))
my_network.cuda()
my_network.train(False)

lightFolder = 'data/example_light/'

IMG_EXTS = {'.jpg', '.jpeg', '.png'}

def is_image(p):
    return os.path.splitext(p)[1].lower() in IMG_EXTS

def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p)

# loop subfolders (mirror structure)
subdirs = sorted([d for d in os.listdir(in_root) if os.path.isdir(os.path.join(in_root, d))])
if not subdirs:
    # treat root as a single "subfolder"
    subdirs = ['.']

for sub in subdirs:
    in_dir = os.path.join(in_root, sub) if sub != '.' else in_root
    out_dir = os.path.join(out_root, sub if sub != '.' else os.path.basename(os.path.normpath(in_root)))
    ensure_dir(out_dir)

    # list images in this subfolder/root
    imgs = sorted([f for f in os.listdir(in_dir) if is_image(os.path.join(in_dir, f))])

    for fname in imgs:
        img_path = os.path.join(in_dir, fname)
        stem, ext = os.path.splitext(fname)

        img = cv2.imread(img_path)
        if img is None:
            print('[skip] failed to read', img_path)
            continue

        # should be 112x112 input
        row, col, _ = img.shape  
        # upscale to 512x512
        img512 = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        Lab = cv2.cvtColor(img512, cv2.COLOR_BGR2LAB)

        inputL = Lab[:,:,0]
        inputL = inputL.astype(np.float32)/255.0
        inputL = inputL.transpose((0,1))
        inputL = inputL[None,None,...]
        inputL = Variable(torch.from_numpy(inputL).cuda())

        for i in range(7):
            sh = np.loadtxt(os.path.join(lightFolder, 'rotate_light_{:02d}.txt'.format(i)))
            sh = sh[0:9]
            # bright: 1.0
            # dim: 0.80
            # dark: 0.40
            # very dark: 0.40
            sh[0]  *= 1.0
            # bright: 0.80
            # dim: 0.60
            # dark: 0.40
            # very dark: 0.35
            sh = sh * 0.80

            #  rendering images using the network
            sh_net = np.reshape(sh, (1,9,1,1)).astype(np.float32)
            sh_net = Variable(torch.from_numpy(sh_net).cuda())
            outputImg, outputSH  = my_network(inputL, sh_net, 0)
            outputImg = outputImg[0].cpu().data.numpy()
            outputImg = outputImg.transpose((1,2,0))
            outputImg = np.squeeze(outputImg)
            outputImg = (outputImg*255.0).astype(np.uint8)
            Lab_out = Lab.copy()
            Lab_out[:,:,0] = outputImg
            resultLab = cv2.cvtColor(Lab_out, cv2.COLOR_LAB2BGR)

            # downscale back to 112x112
            resultLab = cv2.resize(resultLab, (col, row), interpolation=cv2.INTER_LANCZOS4)

            # filename: <subfolder>_<imagename>_sh{i}.jpg
            sub_prefix = (sub if sub != '.' else os.path.basename(os.path.normpath(in_root)))
            out_name = f'{sub_prefix}_{stem}_sh{i}.jpg'
            cv2.imwrite(os.path.join(out_dir, out_name), resultLab, [cv2.IMWRITE_JPEG_QUALITY, 95])
