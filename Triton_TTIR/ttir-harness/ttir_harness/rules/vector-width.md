# Coalescing contiguously indexed vector loads/stores

Look for several adjacent scalar or narrow-vector `tt.load`/`tt.store` ops whose pointers differ by a constant element stride within the same tile. A single wider vector access with the merged mask is a candidate when all source addresses are contiguous and alignment permits the wider width.

Establish the base alignment in bytes for the frozen inputs, and the element type width. Merged loads must not cross an alignment boundary that the backend would split anyway, and the merged mask must be exactly the union of the original masks. Preserve aliasing order between loads and stores, and the tail behavior when the tile is partially masked. Record whether the emitted npubin changed, the reported UB requirements, and the paired device time against the immediate parent before retaining the change.
