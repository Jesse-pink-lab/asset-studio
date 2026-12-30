"""How a hand holds things. The tool frame used everywhere: +Y runs along the handle out of the thumb side of the fist, +Z is the way a blow goes."""
import numpy as np
from rig import IX, turn
def fist(rig, side, slide=0.0, roll=0.0, tilt=0.0):
    """Rotation and place of a handle in the closed hand, on the hand bone. slide moves the hand along the handle, roll turns the tool in the fist (radians), tilt opens the angle between handle and forearm."""
    e = 1 if side == "L" else -1; c = np.array([0.0129 * e, -0.0749, 0.0215]); u = np.array([0.403 * e, -0.401, 0.822]); u /= np.linalg.norm(u); d = rig.J[IX["hand" + side]] - rig.J[IX["fore" + side]]; d /= np.linalg.norm(d); h = np.cross(d, u); h /= np.linalg.norm(h)
    K = lambda a, t: np.cos(t) * np.eye(3) + np.sin(t) * np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]) + (1 - np.cos(t)) * np.outer(a, a); u = K(h, tilt) @ u; s = d - u * (d @ u); s /= np.linalg.norm(s); s = K(u, roll) @ s; R = np.stack([np.cross(u, s), u, s], 1); return R, c - u * slide
