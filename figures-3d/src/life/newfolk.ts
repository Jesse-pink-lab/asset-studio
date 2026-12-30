// Written by factory/people.py from the orders in factory/orders. Do not edit.
import { assets } from "clay";

export const newfolk: Record<string, ReturnType<typeof assets.gltf>> = {
    "dairywoman": assets.gltf("assets/models/folk/dairywoman.glb"),
    "fisherwoman": assets.gltf("assets/models/folk/fisherwoman.glb"),
    "potter": assets.gltf("assets/models/folk/potter.glb"),
};
