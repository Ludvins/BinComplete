---
template: inspector.html
---

# BinCompleteInspector

Open local reports to inspect bin refinement results and RNA evidence.

1. [Export a JSON report](reporting.md#generate-the-report) from a completed
   selection, or start with **Try synthetic report** in the viewer.
2. Open the Inspector under `/inspector/` in the
   [local documentation preview](documentation.md#preview-locally) or on
   [GitHub Pages](https://ludvins.github.io/BinComplete/inspector/) after publication.
3. Select **Open reports** to choose one or more JSON files, or drop them onto
   the welcome screen. When you select several files, the Inspector combines
   their bins and proposals into one report. The overview, graphs, lists, and
   method outcomes use the combined records.
4. Open **Bins** to inspect a bin, compare evaluated proposals, and view its saved
   RNA evidence.

For an approved alternative, **Decision** shows how many of its added contigs
appear in the saved selection. **Kept here** links to the selected proposal for
the current bin. Links to other bins identify shared contigs that were selected
there. Open the alternative to see the placement of each contig.

When reports contain individual classifier ranks, **Classifier rankings** shows
the distribution for approved or selected proposals. Each classifier is
summarized by its worst rank among a proposal's added contigs. **HQ transitions**
shows the median added-contig rank for each classifier. Hover over a median to
see the range. Select the global rank in the bin's combined proposal queue to
open the per-contig details.

For MIMAG reports, each **Newly passed HQ criteria** cell shows six marks in order:
completeness above 90%, contamination below 5%, 5S, 16S, 23S, and at least 18
tRNA types. A check means the original bin failed the criterion and the final
bin passed it. A dash includes criteria that the original bin already passed.
Hover over a mark to see the before and after values.
Expand an **RNA checks** badge to see the individual rRNA and tRNA results.

The **Overview** plots GC and read depth for contigs in modified bins with saved
measurements. Gray circles are original contigs and blue diamonds are
additions. The relative plot shows additions against the original bin's median
GC and depth. Hover over a point to show its measurements and mark it with an
orange ring. Other bins fade while its bin is highlighted. Click a contig to
show its bin's absolute and relative plots below the overview and mark the
clicked contig with a green ring. **Highlight a bin** opens the same two plots
for the bin you choose. Clicking a transition in **HQ transitions plot** pins
that bin in both views. Selecting a contig also pins its bin's HQ transition
when the report includes one.
Expand **GC and read depth by modified bin** for individual plots with
a shared depth scale and shaded ranges for the original contigs.

The browser reads the JSON files locally. The optional sequence viewer also
reads its matching FASTA locally. See
[added contig evidence](reporting.md#include-added-contig-evidence) for the
extra export fields needed for GC, coverage and RNA feature coordinates.

## Combine reports

Choose valid BinComplete report JSON files that use the same HQ policy. The
Inspector combines matching bins and proposals from the same dataset and
counts repeated records once. Repeated IDs from different datasets get a
dataset number that you can look up in **Provenance**.

If a file is invalid or records disagree on a bin's measurements or selection,
the Inspector reports the conflict and keeps the current view. **Provenance**
shows settings and receipts for each source file. **Methods → Method
comparison** shows the saved overlap, validation, and benchmark results for
each file.
