# -*- coding: utf-8 -*-
"""
Created on Sat Feb  8 16:03:18 2025

@author: lf1017
"""

import os
import csv
import shutil
import cv2
import numpy as np
import torch
import celldetection as cd
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import measure, morphology

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

torch.set_num_threads(1)
cv2.setNumThreads(0)

DEFAULT_MODEL_NAME = "ginoro_CpnResNeXt101UNet-fbe875f1a3e5ce2c"
_CACHED_MODELS = {}


def get_device(device=None):
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_resnet_model(model_name=DEFAULT_MODEL_NAME, device=None):
    """Fetches, caches, and returns a CellDetection CpnResNet/ResNeXt UNet model in eval mode."""
    dev = get_device(device)
    cache_key = (model_name, dev)
    if cache_key not in _CACHED_MODELS:
        print(f"[DEBUG] Loading CellDetection model '{model_name}' on device '{dev}'...")
        model = cd.fetch_model(model_name, check_hash=True, progress=True).to(dev)
        model.eval()
        _CACHED_MODELS[cache_key] = model
    return _CACHED_MODELS[cache_key]


def predict_resnet(img, model=None, model_name=DEFAULT_MODEL_NAME, device=None):
    """
    Runs CpnResNeXt101UNet inference on a 2D grayscale image and returns a
    uint16 instance-labeled mask (0 = background, 1..N = individual cells).
    """
    dev = get_device(device)
    if model is None:
        model = load_resnet_model(model_name=model_name, device=dev)

    img_float = img.astype(np.float32)
    min_val = np.min(img_float)
    max_val = np.max(img_float)
    if max_val > min_val:
        img_8bit_1ch = np.uint8(((img_float - min_val) / (max_val - min_val)) * 255.0)
    else:
        img_8bit_1ch = np.zeros(img_float.shape[:2], dtype=np.uint8)

    img_8bit_3ch = cv2.cvtColor(img_8bit_1ch, cv2.COLOR_GRAY2RGB)

    with torch.no_grad():
        x = cd.to_tensor(img_8bit_3ch, transpose=True, device=dev, dtype=torch.float32)
        x = x / 255.0
        x = x[None]  # [1, 3, H, W]
        y = model(x)

    contours = y["contours"][0]
    h, w = img_float.shape[:2]
    labeled_mask = np.zeros((h, w), dtype=np.uint16)

    if contours is None or len(contours) == 0:
        return labeled_mask

    cell_id = 1
    for contour in contours:
        np_contour = cd.asnumpy(contour)
        if np_contour.size == 0:
            continue
        np_contour = np_contour.reshape(-1, 1, 2).astype(np.int32)
        temp_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(temp_mask, [np_contour], -1, color=1, thickness=cv2.FILLED)
        if np.any(temp_mask):
            labeled_mask[temp_mask > 0] = cell_id
            cell_id += 1

    return labeled_mask


def run_batch_nd2(images_dir="./Images", model_name=DEFAULT_MODEL_NAME):
    """Standalone batch processing mode for .nd2 microscopy stacks."""
    import nd2

    device = get_device()
    print(f"Device in use: {device}")
    model = load_resnet_model(model_name=model_name, device=device)

    if not os.path.exists(images_dir):
        print(f"[WARNING] Directory '{images_dir}' not found.")
        return

    for img_file in os.listdir(images_dir):
        if not img_file.endswith(".nd2"):
            continue

        print(f"Processing: {img_file}")
        folder_name = f"./{os.path.splitext(img_file)[0]}"

        if os.path.exists(folder_name):
            shutil.rmtree(folder_name)
        os.makedirs(folder_name, exist_ok=True)

        with open(f"{folder_name}/results.tsv", "w", newline="") as outfile:
            fieldnames = ["cell_num", "eccentricity", "length_skl", "area_ski", "a", "edge"]
            writer = csv.DictWriter(outfile, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()

            input_image = nd2.imread(os.path.join(images_dir, img_file))
            min_val = np.min(input_image)
            max_val = np.max(input_image)
            img_8bit_1channel = np.uint8(((input_image - min_val) / (max_val - min_val + 1e-8)) * 255)
            img_8bit_3channel = cv2.cvtColor(img_8bit_1channel, cv2.COLOR_GRAY2RGB)

            with torch.no_grad():
                x = cd.to_tensor(img_8bit_3channel, transpose=True, device=device, dtype=torch.float32) / 255.0
                x = x[None]
                y = model(x)

            contours = y["contours"][0]
            np.save(f"{folder_name}/celldetection_output_contours.npy", cd.asnumpy(contours))
            cd.imshow_row(x, x, figsize=(16, 9), titles=("input", "contours"))
            cd.plot_contours(contours, contour_line_width=1)
            plt.savefig(f"{folder_name}/celldetection_output_img.png", dpi=300)
            plt.close()

            full_mask = np.zeros(input_image.shape, dtype=np.uint16)

            for index, contour in enumerate(contours):
                np_contour = cd.asnumpy(contour).reshape(-1, 1, 2).astype(np.int32)
                mask = np.zeros(input_image.shape, dtype=np.uint8)
                cv2.drawContours(mask, [np_contour], -1, color=255, thickness=cv2.FILLED)

                label_im, nb_labels = ndimage.label(mask)
                if nb_labels == 0:
                    continue

                object_features = measure.regionprops(label_im)
                label_i = object_features[0].label
                im = (label_im == label_i).astype(np.uint8)

                eccentricity = object_features[0].eccentricity
                area_ski = object_features[0].area

                rows, cols = np.where(im > 0)
                margin = 10
                min_row = max(0, np.min(rows) - margin)
                max_row = min(im.shape[0] - 1, np.max(rows) + margin)
                min_col = max(0, np.min(cols) - margin)
                max_col = min(im.shape[1] - 1, np.max(cols) + margin)

                edge = (
                    max_row == im.shape[0] - 1
                    or min_row == 0
                    or max_col == im.shape[1] - 1
                    or min_col == 0
                )

                im_crop = im[min_row:max_row + 1, min_col:max_col + 1]
                skeleton = morphology.skeletonize(im_crop).astype(np.float32)
                y_skl, x_skl = np.where(skeleton > 0)

                try:
                    a, b, c = np.polyfit(x_skl, y_skl, 2)
                except Exception as e:
                    print(f"Polynomial fit error: {e}. Skipping cell {index}.")
                    continue

                x_fit = np.linspace(0, im_crop.shape[1], 1000)
                y_fit_masked, x_fit_masked = [], []
                for x_val in x_fit:
                    y_val = a * (x_val ** 2) + b * x_val + c
                    y_r, x_r = int(round(y_val)), int(round(x_val))
                    if 0 <= y_r < im_crop.shape[0] and 0 <= x_r < im_crop.shape[1] and im_crop[y_r, x_r] > 0:
                        y_fit_masked.append(y_val)
                        x_fit_masked.append(x_val)

                x_fit_masked = np.array(x_fit_masked)
                y_fit_masked = np.array(y_fit_masked)

                if len(x_fit_masked) > 1:
                    curve = np.column_stack((x_fit_masked, y_fit_masked))
                    length_skl = np.sum(np.sqrt(np.sum((curve[:-1] - curve[1:]) ** 2, axis=1)))
                else:
                    length_skl = 0.0

                plt.imshow(im_crop, cmap="binary_r", interpolation="nearest")
                plt.imshow(skeleton, cmap=plt.cm.Reds, alpha=0.5)
                plt.plot(x_fit_masked, y_fit_masked, c="blue", label="Quadratic Fit", linewidth=2)
                plt.title(
                    f"Area: {round(area_ski, 3)}, Eccentricity: {round(eccentricity, 3)}, "
                    f"Length: {round(length_skl, 3)}, a: {round(a, 5)}"
                )
                plt.savefig(f"{folder_name}/cell_{index}_skeleton.png")
                plt.close()

                cv2.imwrite(f"{folder_name}/cell_{index}_mask_img.tif", mask)
                writer.writerow({
                    "cell_num": index,
                    "eccentricity": eccentricity,
                    "length_skl": length_skl,
                    "area_ski": area_ski,
                    "a": a,
                    "edge": edge,
                })
                full_mask[mask > 0] = index + 1

            cv2.imwrite(f"{folder_name}/CpnResNet_Prediction.tif", full_mask)


if __name__ == "__main__":
    run_batch_nd2()