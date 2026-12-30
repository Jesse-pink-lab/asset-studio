/** How high somebody's brows are, 0 to 1: up with the loud words of whoever speaks, and slowly down again. */
export function brows(was: number, loud: number, dt: number): number {
    const want = Math.max(0, Math.min(1, (loud - 0.4) * 2.2));
    return was + (want - was) * Math.min(1, dt * (want > was ? 9 : 2.5));
}
