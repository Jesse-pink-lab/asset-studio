"""The faces of the comparison (crew/compare.py) enlarged: picture, ours, picture, ours. usage: faces.py CMP.jpg OUT.jpg"""
import sys, cv2, numpy as np
R = lambda im, h: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_CUBIC); c = cv2.imread(sys.argv[1]); x = np.cumsum([0, 699, 699, 588, 588, 478, 478]); T = [c[:, x[i]:x[i + 1]] for i in range(6)]
cv2.imwrite(sys.argv[2], np.hstack([R(T[0][0:460, 200:545], 760), R(T[1][10:470, 205:550], 760), R(T[2][125:395, 195:395], 760), R(T[3][118:388, 180:380], 760), R(T[4][115:395, 60:340], 760), R(T[5][110:390, 60:340], 760)]), [cv2.IMWRITE_JPEG_QUALITY, 93])
