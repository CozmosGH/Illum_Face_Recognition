"""
Replace gen_feat.py in MagFace repo with this script to run it.
This script adds on face estimations for age, gender, and race using DeepFace.
Saves MagFace scores and new add ons in a .csv.
"""

#!/usr/bin/env python
import sys

sys.path.append("..")
sys.path.append("../../")

from utils import utils
from .network_inf import builder_inf
import cv2
from termcolor import cprint
from torchvision import datasets
from torchvision import transforms
import torch.utils.data as data
import torch.nn.functional as F
import torch.multiprocessing as mp
import torch.distributed as dist
import torch.utils.data.distributed
import torchvision
import torch
import argparse
import numpy as np
import warnings
import time
import pprint
import os

from deepface import DeepFace
import csv

# parse the args
cprint("=> parse the args ...", "green")
parser = argparse.ArgumentParser(description="Trainer for posenet")
parser.add_argument(
    "--arch", default="iresnet100", type=str, help="backbone architechture"
)
parser.add_argument("--inf_list", default="", type=str, help="the inference list")
parser.add_argument("--feat_list", type=str, help="The save path for saveing features")
parser.add_argument(
    "-j",
    "--workers",
    default=4,
    type=int,
    metavar="N",
    help="number of data loading workers (default: 4)",
)
parser.add_argument(
    "-b",
    "--batch_size",
    default=256,
    type=int,
    metavar="N",
    help="mini-batch size (default: 256), this is the total "
    "batch size of all GPUs on the current node when "
    "using Data Parallel or Distributed Data Parallel",
)
parser.add_argument(
    "--embedding_size", default=512, type=int, help="The embedding feature size"
)
parser.add_argument(
    "--resume",
    default=None,
    type=str,
    metavar="PATH",
    help="path to latest checkpoint (default: none)",
)
parser.add_argument(
    "-p",
    "--print-freq",
    default=100,
    type=int,
    metavar="N",
    help="print frequency (default: 10)",
)
parser.add_argument("--cpu-mode", action="store_true", help="Use the CPU.")
parser.add_argument("--dist", default=1, help="use this if model is trained with dist")
args = parser.parse_args()


class ImgInfLoader(data.Dataset):
    def __init__(self, ann_file, transform=None):
        self.ann_file = ann_file
        self.transform = transform
        cprint("=> preparing dataset for inference ...")
        self.init()

    def init(self):
        with open(self.ann_file) as f:
            self.imgs = f.readlines()

    def __getitem__(self, index):
        ls = self.imgs[index].strip().split()
        # change here
        img_path = ls[0]
        if not os.path.isfile(img_path):
            raise Exception("{} does not exist".format(img_path))
            exit(1)
        img = cv2.imread(img_path)
        if img is None:
            raise Exception("{} is empty".format(img_path))
            exit(1)
        _img = cv2.flip(img, 1)
        return [self.transform(img), self.transform(_img)], img_path

    def __len__(self):
        return len(self.imgs)


def main(args):
    cprint("=> torch version : {}".format(torch.__version__), "green")

    ngpus_per_node = torch.cuda.device_count()
    cprint("=> ngpus : {}".format(ngpus_per_node), "green")
    main_worker(ngpus_per_node, args)


def main_worker(ngpus_per_node, args):
    cprint("=> modeling the network ...", "green")
    model = builder_inf(args)
    model = torch.nn.DataParallel(model)
    if not args.cpu_mode:
        model = model.cuda()

    cprint("=> building the dataloader ...", "green")
    trans = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]),
        ]
    )
    inf_dataset = ImgInfLoader(ann_file=args.inf_list, transform=trans)

    inf_loader = torch.utils.data.DataLoader(
        inf_dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        shuffle=False,
    )

    cprint("=> starting inference engine ...", "green")
    cprint("=> embedding features will be saved into {}".format(args.feat_list))

    batch_time = utils.AverageMeter("Time", ":6.3f")
    data_time = utils.AverageMeter("Data", ":6.3f")

    progress = utils.ProgressMeter(
        len(inf_loader), [batch_time, data_time], prefix="Extract Features: "
    )

    # switch to evaluate mode
    model.eval()

    fio = open(args.feat_list, "w")
    with torch.no_grad():
        end = time.time()

        for i, (input, img_paths) in enumerate(inf_loader):
            # measure data loading time
            data_time.update(time.time() - end)

            # compute output
            embedding_feat = model(input[0])

            # embedding_feat = F.normalize(embedding_feat, p=2, dim=1)
            _feat = embedding_feat.data.cpu().numpy()

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i)

            # write feat into files
            for feat, path in zip(_feat, img_paths):
                fio.write("{} ".format(path))
                for e in feat:
                    fio.write("{} ".format(e))
                fio.write("\n")
    # close
    fio.close()

    # DeepFace add-on
    try:
        names = []
        feats = []
        with open(args.feat_list, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                names.append(parts[0])
                feats.append([float(x) for x in parts[1:]])

        feats = np.asarray(feats, dtype=np.float32)
        qualities = np.linalg.norm(feats, axis=1)

        # DeepFace actions
        actions = ["age", "gender", "race"]
        ages, genders, races = [], [], []

        for img_path in names:
            try:
                result = DeepFace.analyze(
                    img_path=img_path,
                    actions=actions,
                    enforce_detection=False,
                    detector_backend="skip",
                )

                result0 = result[0]
                ages.append(result0.get("age"))
                genders.append(result0.get("gender"))
                races.append(result0.get("dominant_race"))

            except Exception as e:
                print(f"DeepFace failed on {img_path}: {e}")
                ages.append(None)
                genders.append(None)
                races.append(None)

        out_csv = os.path.splitext(args.feat_list)[0] + "_with_attributes.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "magface_quality", "age", "gender", "race"])
            for name, q, age, gender, race in zip(
                names, qualities, ages, genders, races
            ):
                writer.writerow([name, float(q), age, gender, race])

        cprint("=> saved MagFace quality + attributes into {}".format(out_csv), "green")

    except Exception as e:
        warnings.warn("DeepFace postprocessing failed: {}".format(e))


if __name__ == "__main__":
    # parse the args
    cprint("=> parse the args ...", "green")
    pprint.pprint(vars(args))
    main(args)
