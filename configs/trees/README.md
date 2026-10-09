# Trees

Small, versioned phylogenetic trees used to build GPN-Star phylo-distance
assets. One file per clade, referenced from `configs/clades/<clade>.yaml`:

```
configs/trees/<clade>.mod     # PHAST .mod (TREE: line) or
configs/trees/<clade>.nwk     # Newick
```

The tree must contain every species of the alignment (reference first) with
branch lengths, matching the order in `scripts/common.py`. Trees live here (not
under `data_root`) so they are tracked; the large element FASTA zips stay under
`data_root` and are ignored.
