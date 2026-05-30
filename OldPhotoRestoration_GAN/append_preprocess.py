# -*- coding: utf-8 -*-
"""
append_preprocess.py
追加预处理：将 data\inputs 下的新图片居中裁剪并追加编号到 data\inputs_processed（保留已有文件）。
默认会把原图移动到 data\inputs_done（归档），防止二次处理；使用 --no-move 可保留原图。
用法示例：
  python code\append_preprocess.py
  python code\append_preprocess.py --no-move
"""

import os
import cv2
import shutil
import argparse
import re
import sys

VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')


def get_default_paths():
    repo_root = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
    inp = os.path.join(repo_root, 'data', 'inputs')
    out = os.path.join(repo_root, 'data', 'inputs_processed')
    arch = os.path.join(repo_root, 'data', 'inputs_done')
    return inp, out, arch


def get_max_index(out_dir):
    if not os.path.exists(out_dir):
        return 0
    max_idx = 0
    for fname in os.listdir(out_dir):
        base = os.path.splitext(fname)[0]
        m = re.match(r'^0*([0-9]+)$', base)
        if m:
            try:
                idx = int(m.group(1))
                if idx > max_idx:
                    max_idx = idx
            except Exception:
                pass
    return max_idx


def center_crop_resize(img, size):
    h, w = img.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    crop = img[top:top + side, left:left + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LANCZOS4)


def is_image_file(fname):
    return fname.lower().endswith(VALID_EXTS)


def main():
    default_inp, default_out, default_arch = get_default_paths()
    parser = argparse.ArgumentParser(description='追加预处理：将 inputs -> inputs_processed（不覆盖已有文件）')
    parser.add_argument('--input', default=default_inp, help='原始图片目录')
    parser.add_argument('--output', default=default_out, help='输出（已处理）目录')
    parser.add_argument('--archive', default=default_arch, help='处理后原图归档目录（默认移动）')
    parser.add_argument('--size', type=int, default=512, help='输出图像边长，默认512')
    parser.add_argument('--no-move', action='store_true', help='处理后不移动原图（默认会移动到 archive）')
    args = parser.parse_args()

    inp = os.path.abspath(args.input)
    out = os.path.abspath(args.output)
    arch = os.path.abspath(args.archive)
    size = args.size
    move_originals = not args.no_move

    if not os.path.exists(inp):
        print(f"输入目录不存在: {inp}")
        return

    os.makedirs(out, exist_ok=True)
    if move_originals:
        os.makedirs(arch, exist_ok=True)

    files = sorted([f for f in os.listdir(inp) if is_image_file(f)])
    if len(files) == 0:
        print(f"未在 {inp} 中检测到图片。")
        return

    cur = get_max_index(out)
    idx = cur
    for fn in files:
        src = os.path.join(inp, fn)
        if not os.path.isfile(src):
            continue
        img = cv2.imread(src)
        if img is None or img.size == 0:
            print(f"跳过无法读取的文件: {fn}")
            if move_originals:
                # 将无法读取的文件也归档，便于人工检查
                dst_bad = os.path.join(arch, fn) if not os.path.exists(os.path.join(arch, fn)) else os.path.join(arch, f"bad_{fn}")
                try:
                    shutil.move(src, dst_bad)
                except Exception:
                    pass
            continue
        try:
            out_img = center_crop_resize(img, size)
            # 找到下一个可用编号，避免与现有文件冲突
            while True:
                idx += 1
                outname = f"{idx:03d}.png"
                outpath = os.path.join(out, outname)
                if not os.path.exists(outpath):
                    break
            cv2.imwrite(outpath, out_img)
            if move_originals:
                dst_archive = os.path.join(arch, fn)
                if os.path.exists(dst_archive):
                    base, ext = os.path.splitext(fn)
                    dst_archive = os.path.join(arch, f"{base}_arch{ext}")
                try:
                    shutil.move(src, dst_archive)
                except Exception as e:
                    print(f"警告：移动原图失败 {fn} -> {dst_archive}: {e}")
            print(f"已处理: {fn} -> {outname}")
        except Exception as e:
            print(f"处理失败 {fn}: {e}")
            # 处理失败时不移动源文件，便于人工检查

    print("追加预处理完成。")


if __name__ == '__main__':
    main()
