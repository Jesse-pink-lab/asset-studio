"""Puts an object photographed on near-white onto pure white with a margin, so that the outline finder of factory/studio.py sees a quiet border. usage: clean.py IN.png OUT.png"""
import sys, numpy as np, cv2; from scipy import ndimage
im = cv2.imread(sys.argv[1]); lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); h, w = im.shape[:2]
grey = (lab[..., 0] > 205) & (np.abs(lab[..., 1] - 128) < 5) & (np.abs(lab[..., 2] - 128) < 6); l, n = ndimage.label(grey); edge = np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]]); bg = np.isin(l, edge[edge > 0]); k = ~bg
l, n = ndimage.label(k); size = ndimage.sum(k, l, range(1, n + 1)); k = np.isin(l, [i + 1 for i, s in enumerate(size) if s > size.max() * .02]); k = ndimage.binary_fill_holes(k) if "--solid" in sys.argv else k
soft = cv2.GaussianBlur(k.astype(np.float32), (0, 0), .8)[..., None]; out = (im * soft + 255 * (1 - soft)).astype(np.uint8); cv2.imwrite(sys.argv[2], cv2.copyMakeBorder(out, 90, 90, 90, 90, cv2.BORDER_CONSTANT, value=(255, 255, 255))); print(sys.argv[2], round(k.mean(), 3))
