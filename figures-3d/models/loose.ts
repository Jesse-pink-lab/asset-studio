// Things that are not nailed down. Each is modelled round the middle of its own body, so that physics can turn it over.
import { Group, Object3D } from "three";
import * as s from "clay/modeling";
import { ball, disc, hex, Model, Shape, shapeOf, vary } from "./lib/kit";
import { barrel, greyOak, iron, oak, paleOak } from "./lib/house";
import { basket, crate, fruit, linen, pot, sack } from "./lib/props";

const root = new Group();
function done(m: Model, name: string): void {
    const g = m.finish(name, { radius: 0.4, samples: 24, ground: false });
    g.name = name;
    root.add(g);
}
function once(turns: number, make: () => s.Part): Shape {
    const out: Shape[] = [];
    s.detail(turns, () => { out.push(shapeOf(make())); });
    return out[0];
}
export default function bake(): Object3D {
    let m = new Model(301);
    crate(m, 0, -0.21, 0, 0.72, 0.42, 0.52, 0);
    done(m, "crate");

    m = new Model(302);
    barrel(m, 0, -0.39, 0, 0.56, 0.78, oak);
    done(m, "barrel");

    m = new Model(303);
    sack(m, 0, -0.33, 0, 0.5, 0.7, linen);
    done(m, "sackful");

    m = new Model(304);
    basket(m, 0, -0.165, 0, 0.55, 0.33, "apples");
    done(m, "tub");
    m = new Model(305);
    basket(m, 0, -0.165, 0, 0.55, 0.33, "none");
    done(m, "tubEmpty");

    // Three kinds of pot, thrown and glazed differently.
    const clays = [hex(0xa9623c), hex(0x8b4a30), hex(0x74603c)];
    for (let i = 0; i < 3; i++) {
        m = new Model(306 + i);
        const h = [0.26, 0.34, 0.44][i], d = [0.2, 0.26, 0.32][i];
        pot(m, 0, -h / 2, 0, d, h, clays[i]);
        done(m, "pot" + i);
    }
    m = new Model(310);
    m.block("clay", 0, 0, 0, 0.09, 0.012, 0.07, hex(0x9a5636), 0.2, 0);
    done(m, "shard");

    m = new Model(311);
    m.place("board", once(14, () => s.shell(s.cone("pail", 0.8, 1, 1), 0.06, "top")), 0, -0.15, 0, 0.32, 0.3, 0.32, greyOak);
    for (const y of [-0.10, 0.07]) m.place("metal", disc[0], 0, y, 0, 0.29 + (y + 0.15) * 0.12, 0.025, 0.29 + (y + 0.15) * 0.12, iron);
    for (let i = 0; i < 7; i++) { const a = (i / 7) * Math.PI, b = ((i + 1) / 7) * Math.PI; m.pole("metal", Math.cos(a) * 0.15, 0.15 - Math.sin(a) * 0.02, Math.sin(a) * 0.17, Math.cos(b) * 0.15, 0.15 - Math.sin(b) * 0.02, Math.sin(b) * 0.17, 0.012, iron); }
    done(m, "pail");

    m = new Model(312);
    for (let i = 0; i < 1; i++) m.aim("leafy", fruit(), 0, 0, 0, 0, 1, 0, 0, 0, 1, 0.068, 0.068, 0.068, hex(0xa8352a));
    done(m, "apple");

    // Half of a split round: bark outside, pale wood where the axe went through.
    m = new Model(313);
    m.place("timber", once(12, () => { const p = s.cylinder("half", 1, 1); return p; }), 0, -0.152, -0.0225, 0.096, 0.304, 0.048, hex(0x5c5650));
    m.block("board", 0, 0, 0.0025, 0.089, 0.30, 0.008, hex(0xd2b384), 0, 0, true);
    done(m, "halflog");

    // Stitched leather ball the children play with.
    m = new Model(314);
    m.place("sack", ball[0], 0, -0.105, 0, 0.21, 0.21, 0.21, vary(hex(0x7a4a28), m.rng, 0.05));
    done(m, "ball");

    m = new Model(315);
    m.place("timber", disc[0], 0, -0.17, 0, 0.35, 0.325, 0.35, hex(0x5a4632));
    m.place("board", disc[0], 0, 0.152, 0, 0.325, 0.018, 0.325, hex(0xb8996c));
    done(m, "stump");

    m = new Model(316);
    m.beam("board", -0.55, 0, -0.07, 0.55, 0, -0.07, 0.13, 0.03, paleOak, 0, 0, 1);
    m.beam("board", -0.55, 0, 0.07, 0.55, 0, 0.07, 0.13, 0.03, paleOak, 0, 0, 1);
    done(m, "plank");
    return root;
}
