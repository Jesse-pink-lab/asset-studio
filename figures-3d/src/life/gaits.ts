// Written by factory/animals.py from the orders in factory/orders. Do not edit.
/** Walk and trot ground speeds (m/s), plus bounding-sphere middle height, reach and sight distance (m). */
export type Gait = { walk: number; trot: number; middle: number; reach: number; sight: number };
export const gaits: Record<string, Gait> = {
    "cat": { walk: 0.439, trot: 0.981, middle: 0.18, reach: 0.56, sight: 70 },
    "cock": { walk: 0.482, trot: 0, middle: 0.23, reach: 0.68, sight: 48 },
    "cow": { walk: 0.879, trot: 1.966, middle: 0.72, reach: 2.38, sight: 170 },
    "dog": { walk: 0.769, trot: 1.708, middle: 0.36, reach: 1.22, sight: 100 },
    "donkey": { walk: 0.946, trot: 2.088, middle: 0.7, reach: 2.09, sight: 130 },
    "duck": { walk: 0.34, trot: 0, middle: 0.15, reach: 0.66, sight: 60 },
    "goat": { walk: 0.768, trot: 1.695, middle: 0.48, reach: 1.4, sight: 130 },
    "goose": { walk: 0.568, trot: 0, middle: 0.39, reach: 0.99, sight: 85 },
    "hen": { walk: 0.378, trot: 0, middle: 0.18, reach: 0.49, sight: 48 },
    "horse": { walk: 1.212, trot: 2.638, middle: 0.98, reach: 3.12, sight: 170 },
    "pig": { walk: 0.74, trot: 1.559, middle: 0.37, reach: 1.47, sight: 95 },
    "sheep": { walk: 0.706, trot: 1.541, middle: 0.41, reach: 1.31, sight: 150 },
};
