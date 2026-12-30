// When people laugh in their films, in seconds of the movement: from, to.
const LAUGHS: Record<string, number[][]> = { churn: [[3.55, 5.35]] };
/** 0 serious, 1 laughing, at this moment of a movement; it comes and goes softly. */
export function laughing(clip: string, t: number): number {
    const all = LAUGHS[clip];
    if (all === undefined) return 0;
    let most = 0;
    for (const [a, b] of all) { const k = Math.max(0, Math.min(1, (t - a) / 0.35, (b - t) / 0.6)); most = Math.max(most, k * k * (3 - 2 * k)); }
    return most;
}
