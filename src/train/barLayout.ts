/**
 * Left and right edges of contiguous bars centred on the given positions
 * (0–100). The bars share their edges, so they touch with no gap.
 */
export function barEdges(positions: number[]): Array<[number, number]> {
  if (positions.length === 0) return [];
  if (positions.length === 1) {
    const half = 0.9;
    return [[Math.max(0, positions[0] - half), Math.min(100, positions[0] + half)]];
  }

  return positions.map((center, index) => {
    const previous =
      index === 0 ? center - (positions[1] - center) : positions[index - 1];
    const next =
      index === positions.length - 1
        ? center + (center - previous)
        : positions[index + 1];
    return [
      Math.max(0, (previous + center) / 2),
      Math.min(100, (center + next) / 2),
    ];
  });
}
