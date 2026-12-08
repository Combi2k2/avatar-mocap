/** Saves bytes or text as a file the user downloads. */
export function saveFile(data: BlobPart, name: string, type: string): void {
    const url = URL.createObjectURL(new Blob([data], { type }));
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** A file name stamp like 2026-11-13_14-05-09. */
export function stamp(date = new Date()): string {
    return date.toISOString().slice(0, 19).replace('T', '_').replaceAll(':', '-');
}
