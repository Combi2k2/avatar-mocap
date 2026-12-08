// Hungarian matching, for any pairing problem: hands to wrists, faces to bodies, people across frames.

/**
 * Hungarian matching: pairs rows with columns at the least total cost, each used at most once.
 * An Infinity cost forbids a pair. Returns each row's column, or -1.
 */
export function assign(cost: readonly (readonly number[])[]): number[] {
    const rows = cost.length;
    const cols = rows ? cost[0]!.length : 0;
    if (rows > cols) {
        const byColumn = assign(Array.from({ length: cols }, (_, j) => cost.map((row) => row[j]!)));
        const result = new Array<number>(rows).fill(-1);
        byColumn.forEach((row, col) => {
            if (row >= 0) result[row] = col;
        });
        return result;
    }
    const at = (i: number, j: number) => (Number.isFinite(cost[i]![j]!) ? cost[i]![j]! : 1e9);
    // Potentials u, v; p[j] is the row on column j. Index 0 is a dummy, so rows and columns count from 1.
    const u = new Array<number>(rows + 1).fill(0);
    const v = new Array<number>(cols + 1).fill(0);
    const p = new Array<number>(cols + 1).fill(0);
    const way = new Array<number>(cols + 1).fill(0);
    for (let i = 1; i <= rows; i++) {
        p[0] = i;
        let j0 = 0;
        const minv = new Array<number>(cols + 1).fill(Infinity);
        const used = new Array<boolean>(cols + 1).fill(false);
        do {
            used[j0] = true;
            const i0 = p[j0]!;
            let delta = Infinity;
            let j1 = 0;
            for (let j = 1; j <= cols; j++) {
                if (used[j]) continue;
                const reduced = at(i0 - 1, j - 1) - u[i0]! - v[j]!;
                if (reduced < minv[j]!) {
                    minv[j] = reduced;
                    way[j] = j0;
                }
                if (minv[j]! < delta) {
                    delta = minv[j]!;
                    j1 = j;
                }
            }
            for (let j = 0; j <= cols; j++) {
                if (used[j]) {
                    u[p[j]!]! += delta;
                    v[j]! -= delta;
                } else minv[j]! -= delta;
            }
            j0 = j1;
        } while (p[j0] !== 0);
        do {
            const j1 = way[j0]!;
            p[j0] = p[j1]!;
            j0 = j1;
        } while (j0);
    }
    const result = new Array<number>(rows).fill(-1);
    for (let j = 1; j <= cols; j++) {
        const i = p[j]! - 1;
        if (i >= 0 && Number.isFinite(cost[i]![j - 1]!)) result[i] = j - 1;
    }
    return result;
}
