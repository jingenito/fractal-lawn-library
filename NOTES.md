# Personal notes

## Why the rule uses `keep` and `gap`

The labels describe what happens during a subdivision. The weight gives the piece's share of its parent interval. The label tells the SDK what to do with that piece.

- `Segment.keep(weight)` means **keep this interval for the next round of subdivision**. Apply the same rule inside it to find smaller gaps.
- `Segment.gap(weight)` means **record this interval as part of the fractal string**. It stays a gap at every later depth, and subdivision stops there.

For example, the Cantor rule is `keep(1), gap(1), keep(1)`. At depth 1, the middle third is the only interval in the string. At depth 2, each outer third contributes a new middle-third gap of length `1/9`. The string now contains all three gaps. Continuing indefinitely, the points that survive every subdivision form the Cantor set, and the gaps accumulated along the way form the Cantor string.

When reading the code, read `keep` as “subdivide again” and `gap` as “include in the string.” In Lapidus’s construction, the `keep` weights become the contraction ratios and the `gap` weights become the initial gap ratios after normalization. [Lapidus’s construction in the README](README.md#lapiduss-construction)
