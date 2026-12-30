"""Where the irises lie in the owner's sharp front face and in ours (same camera): circles fitted to the edge of each iris, in units of the 1120-wide frame."""
import cv2, numpy as np, sys
from scipy.optimize import least_squares
S=1086/390
ref=cv2.imread('refs/true_face_front.png'); big=cv2.imread(sys.argv[1] if len(sys.argv)>1 else 'build/_big_front.png'); K=big.shape[1]/1120
ours=cv2.resize(big[int(250*K):int(770*K), int(380*K):int(770*K)], (1086,1448), interpolation=cv2.INTER_CUBIC)
def show(im): return cv2.resize(im[540:740, 230:880], None, fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC)
A,B=show(ref),show(ours)
for q in (A,B):
    for x in range(0,650,50): cv2.line(q,(int(x*2.4),0),(int(x*2.4),12),(0,255,255),1); cv2.putText(q,str(230+x),(int(x*2.4)+2,24),0,.42,(0,255,255),1)
    for y in range(0,200,20): cv2.line(q,(0,int(y*2.4)),(10,int(y*2.4)),(0,255,255),1); cv2.putText(q,str(540+y),(12,int(y*2.4)+4),0,.36,(0,255,255),1)
cv2.imwrite('look/_iris.jpg',np.vstack([A,B]),[cv2.IMWRITE_JPEG_QUALITY,95]); print(A.shape)
