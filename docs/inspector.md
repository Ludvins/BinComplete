---
template: inspector.html
---

# BinCompleteInspector

Open a local report to inspect bin refinement results and RNA evidence.

1. [Export a JSON report](reporting.md#generate-the-report) from a completed
   selection, or start with **Try synthetic report** in the viewer.
2. Open the Inspector under `/inspector/` in the
   [local documentation preview](documentation.md#preview-locally) or on
   [GitHub Pages](https://ludvins.github.io/BinComplete/inspector/) after publication.
3. Select **Open report** to read the JSON. Open **Bins** to inspect a bin,
   compare evaluated proposals, and view its saved RNA evidence.

The **Overview** plots GC and read depth for contigs in modified bins with saved
measurements. The relative plot compares each addition with the original
contigs' median GC and median depth in its recipient bin. Hover over a point
or use **Highlight a bin** to see that bin's additions in both plots.
Expand **GC and read depth by modified bin** for individual plots with
a shared depth scale and shaded ranges for the original contigs.

The browser reads the JSON locally. The optional sequence viewer also reads
its matching FASTA locally. See
[added contig evidence](reporting.md#include-added-contig-evidence) for the
extra export fields needed for GC, coverage and RNA feature coordinates.
