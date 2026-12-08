/** Solves A X = B (A n x n, B n x m, row-major) by Gaussian elimination. Overwrites both; returns B. */
export function solve(A: Float64Array, B: Float64Array, n: number, m: number): Float64Array {
    for (let col = 0; col < n; col++) {
        let pivot = col;
        for (let row = col + 1; row < n; row++)
            if (Math.abs(A[row * n + col]!) > Math.abs(A[pivot * n + col]!))
                pivot = row;
        if (Math.abs(A[pivot * n + col]!) < 1e-14)
            throw new RangeError('The system has no single solution');

        if (pivot !== col) {
            for (let i = 0; i < n; i++) [A[col * n + i], A[pivot * n + i]] = [A[pivot * n + i]!, A[col * n + i]!];
            for (let i = 0; i < m; i++) [B[col * m + i], B[pivot * m + i]] = [B[pivot * m + i]!, B[col * m + i]!];
        }
        for (let row = col + 1; row < n; row++) {
            const factor = A[row * n + col]! / A[col * n + col]!;
            if (factor === 0) continue;
            for (let i = col; i < n; i++) A[row * n + i]! -= factor * A[col * n + i]!;
            for (let i = 0; i < m; i++) B[row * m + i]! -= factor * B[col * m + i]!;
        }
    }
    // Back substitution.
    for (let r = n - 1; r >= 0; r--)
    for (let j = 0; j < m; j++) {
        let value = B[r * m + j]!;
        for (let c = r + 1; c < n; c++)
            value -= A[r * n + c]! * B[c * m + j]!;
        B[r * m + j] = value / A[r * n + r]!;
    }
    return B;
}

/** Ridge regression: W = (XᵀX + λI)⁻¹ XᵀY, with X rows x p and Y rows x q. Returns W, p x q. */
export function ridgeFit(x: Float64Array, y: Float64Array, rows: number, p: number, q: number, lambda: number): Float64Array {
    const xtx = new Float64Array(p * p);
    const xty = new Float64Array(p * q);
    for (let row = 0; row < rows; row++)
    for (let i = 0; i < p; i++) {
        const value = x[row * p + i]!;
        if (value === 0) continue;
        for (let j = 0; j < p; j++) xtx[i * p + j]! += value * x[row * p + j]!;
        for (let j = 0; j < q; j++) xty[i * q + j]! += value * y[row * q + j]!;
    }
    for (let i = 0; i < p; i++) xtx[i * p + i]! += lambda;
    return solve(xtx, xty, p, q);
}
