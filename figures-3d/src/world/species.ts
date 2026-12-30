// Every kind of tree: how much room its picture takes from afar, which bark it wears, and how near it must be to be drawn as a solid.

export type Kind = {
    id: string;
    /** Half the width and the full height of the picture that stands in from afar, in metres at size 1. */
    wide: number; tall: number;
    bark: "rough" | "smooth" | "scaly" | "birch";
    /** Radius of the trunk, for anyone walking by. */
    trunk: number;
    /** Small plants can swap to simpler levels sooner. */
    reach: number;
};
/** The order is the order of rows in assets/textures/faraway.png. */
export const kinds: Kind[] = [
    { id: "oak", wide: 8.7, tall: 15.9, bark: "rough", trunk: 0.62, reach: 1 },
    { id: "oak2", wide: 8.1, tall: 17.7, bark: "rough", trunk: 0.55, reach: 1 },
    { id: "ash", wide: 7.7, tall: 18.9, bark: "rough", trunk: 0.4, reach: 1 },
    { id: "lime", wide: 7.0, tall: 16.5, bark: "rough", trunk: 0.5, reach: 1 },
    { id: "beech", wide: 8.4, tall: 17.8, bark: "smooth", trunk: 0.48, reach: 1 },
    { id: "birch", wide: 4.6, tall: 13.1, bark: "birch", trunk: 0.2, reach: 0.9 },
    { id: "alder", wide: 5.0, tall: 12.9, bark: "smooth", trunk: 0.25, reach: 0.9 },
    { id: "apple", wide: 4.2, tall: 6.2, bark: "scaly", trunk: 0.25, reach: 0.7 },
    { id: "haw", wide: 3.6, tall: 5.9, bark: "scaly", trunk: 0.3, reach: 0.65 },
    { id: "hazel", wide: 3.0, tall: 3.7, bark: "smooth", trunk: 0, reach: 0.55 },
    { id: "willow", wide: 6.5, tall: 10.8, bark: "rough", trunk: 0.55, reach: 1 },
    { id: "spruce", wide: 4.6, tall: 19.1, bark: "scaly", trunk: 0.35, reach: 1 },
    { id: "spruce2", wide: 3.9, tall: 16.2, bark: "scaly", trunk: 0.3, reach: 1 },
    { id: "fir", wide: 4.2, tall: 13.8, bark: "scaly", trunk: 0.3, reach: 1 },
    { id: "pine", wide: 5.7, tall: 17.9, bark: "scaly", trunk: 0.32, reach: 1 },
    { id: "snag", wide: 6.0, tall: 12.3, bark: "smooth", trunk: 0.4, reach: 1 },
];
/** Pictures of each kind from this many sides. */
export const SIDES = 8;
/** The far picture reaches a little below the foot of the trunk. */
export const SUNK = 0.06;
