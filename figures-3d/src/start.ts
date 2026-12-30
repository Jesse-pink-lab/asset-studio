// The start of the game in small steps. The engine stops any single piece of work that takes longer than two seconds, and on a busy PC everything at
// once would. Whatever can wait for the first pictures is put on this list and done over the first frames, while the screen is still dark.
const list: (() => void)[] = [];
let next = 0;
export function soon(work: () => void): void { list.push(work); }
/** Works on the list for about `ms` milliseconds. */
export function settle(ms: number): void {
    if (next >= list.length) return;
    const t = performance.now();
    while (next < list.length && performance.now() - t < ms) list[next++]();
}
