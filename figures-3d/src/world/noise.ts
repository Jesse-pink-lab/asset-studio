// Deterministic noise shared by bake scripts and the running game.

export function hash1(n: number): number {
    const v = Math.sin(n * 127.1 + 11.7) * 43758.5453123;
    return v - Math.floor(v);
}

export function hash2(x: number, y: number): number {
    const v = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
    return v - Math.floor(v);
}

export function clamp(v: number, lo: number, hi: number): number {
    return v < lo ? lo : v > hi ? hi : v;
}

export function lerp(a: number, b: number, t: number): number {
    return a + (b - a) * t;
}

/** Hermite ramp. Works with a > b for a falling ramp. */
export function smooth(a: number, b: number, v: number): number {
    const t = clamp((v - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
}

/** Value noise, -1..1, features about one unit across. */
export function noise2(x: number, y: number): number {
    const ix = Math.floor(x), iy = Math.floor(y);
    const fx = x - ix, fy = y - iy;
    const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
    const uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
    const a = hash2(ix, iy), b = hash2(ix + 1, iy), c = hash2(ix, iy + 1), d = hash2(ix + 1, iy + 1);
    return (a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy) * 2 - 1;
}

export function fbm2(x: number, y: number, octaves: number): number {
    let sum = 0, amp = 0.5, fx = x, fy = y;
    for (let i = 0; i < octaves; i++) {
        sum += amp * noise2(fx, fy);
        const nx = fx * 1.6 + fy * 1.2 + 17.3;
        fy = fy * 1.6 - fx * 1.2 + 9.1;
        fx = nx;
        amp *= 0.5;
    }
    return sum;
}

export function ridged2(x: number, y: number, octaves: number): number {
    let sum = 0, amp = 0.55, fx = x, fy = y, prev = 1;
    for (let i = 0; i < octaves; i++) {
        let n = 1 - Math.abs(noise2(fx, fy));
        n = n * n * prev;
        prev = clamp(n * 1.6, 0, 1);
        sum += amp * n;
        const nx = fx * 1.6 + fy * 1.2 + 3.7;
        fy = fy * 1.6 - fx * 1.2 + 21.9;
        fx = nx;
        amp *= 0.5;
    }
    return sum;
}

/** Small seeded generator, so every model comes out the same on each bake. */
export class Rng {
    private state: number;
    constructor(seed: number) {
        this.state = (seed * 48271 + 12345) % 2147483647;
        if (this.state <= 0) this.state += 2147483646;
    }
    next(): number {
        this.state = (this.state * 48271) % 2147483647;
        return this.state / 2147483647;
    }
    range(a: number, b: number): number {
        return a + (b - a) * this.next();
    }
    /** Centred on zero. */
    spread(a: number): number {
        return (this.next() * 2 - 1) * a;
    }
    int(n: number): number {
        return Math.min(n - 1, Math.floor(this.next() * n));
    }
    chance(p: number): boolean {
        return this.next() < p;
    }
}
