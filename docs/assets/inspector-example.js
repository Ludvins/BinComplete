// Deterministic fictional cap-8 ensemble report for the Inspector demo.
import { summarize, trnaMinTypes } from "./inspector-data.js";

const method = "ensemble_v07";
const classifiers = ["kmers", "hgb_full_pool", "logistic_full_pool"];
const rows = [];

function rna(five = true, sixteen = true, twentyThree = true, types = 19) {
  const status = [five, sixteen, twentyThree, types].includes(null) ? "unknown"
    : five && sixteen && twentyThree && types >= trnaMinTypes ? "pass" : "fail";
  return { rrna_5s: five, rrna_16s: sixteen, rrna_23s: twentyThree, trna_types: types, status };
}

const unknownRna = rna(null, null, null, null);

function quality(completeness, contamination, evidence = rna()) {
  const metricsPass = completeness > 90 && contamination < 5;
  const hq_status = completeness === null || contamination === null || (metricsPass && evidence.status === "unknown")
    ? "unknown" : metricsPass && evidence.status === "pass" ? "pass" : "fail";
  const checkm2 = completeness === null ? {} : {
    completeness_model: "General", genome_size: 2170000, contig_count: 84,
    contig_n50: 42600, gc_content: .528, coding_density: .891, average_gene_length: 309.2,
    coding_sequences: 2044, translation_table: 11, max_contig_length: 173400,
  };
  return { completeness, contamination, hq_status, rna: evidence, checkm2 };
}

const unassessed = quality(null, null, unknownRna);

function rankedDonor(id, rank, properties = {}) {
  const { ranks = [rank, rank + 1, rank + 2], ...measurements } = properties;
  return {
    id, rank, length_bp: 9200, mean_depth: 34.2, depth_variance: 12.8, score: (101 - rank) / 100,
    ...measurements,
    classifier_ranks: Object.fromEntries(classifiers.map((model, index) => [model, ranks[index]])),
    classifier_scores: Object.fromEntries(classifiers.map((model, index) => [model, 1 / (1 + ranks[index] / 30)])),
  };
}

function contigEvidence(bin, proposal) {
  const seed = Number(bin.id.slice(-3));
  const centerGc = .45 + seed % 21 * .007;
  const centerDepth = 8 + seed % 19 * 3.2;
  const count = bin.original.checkm2.contig_count;
  const lengths = Array.from({ length: count - 1 }, (_, index) => 16_000 + (index * 473 % 17_000));
  lengths.push(bin.original.checkm2.genome_size - lengths.reduce((sum, length) => sum + length, 0));
  return {
    original: lengths.map((length_bp, index) => ({
      length_bp, mean_depth: centerDepth * (.69 + (index * 11 % 31) / 50),
      gc_fraction: centerGc + (index * 17 % 31 - 15) / 500,
    })),
    added: proposal.donors.map(({ id, rank }) => ({
      id, gc_fraction: centerGc + (rank % 9 - 4) / 100,
      // Deterministic placeholders for fictional sequences.
      sequence_sha256: Array.from(id, (char) => char.charCodeAt(0).toString(16)).join("").padEnd(64, "0").slice(0, 64),
    })),
    rna_features: [],
  };
}

function updateBinQuality(bin, final) {
  bin.final = final;
  const { original } = bin;
  bin.hq_transition = [original.hq_status, final.hq_status].includes("unknown") ? "unknown"
    : original.hq_status === "pass" ? final.hq_status === "pass" ? "retained" : "loss"
    : final.hq_status === "pass" ? "gain" : "non_hq";
  bin.delta = Object.fromEntries(["completeness", "contamination"].map((metric) => [
    metric, original[metric] == null || final[metric] == null ? null : final[metric] - original[metric],
  ]));
}

function addBin(id, original, recipient = true) {
  const bin = { id, original, recipient, selected_proposal_id: null, proposals: [], assessment_mismatches: [] };
  updateBinQuality(bin, original);
  rows.push(bin);
  return bin;
}

function addProposal(bin, fields) {
  const data = {
    id: bin.id + "-" + (bin.proposals.length + 1), method, artifact_id: method, quality: unassessed,
    donors: [rankedDonor("contig_" + bin.id.slice(-3) + "_alternative", 6)],
    assessed: false, selected: false, within_size_rank: 1, priority_rank: 1, assessment_tier: 1, ...fields,
  };
  data.added_bp = data.donors.reduce((sum, item) => sum + item.length_bp, 0);
  data.added_contig_count = data.donors.length;
  data.mean_added_score = data.donors.reduce((sum, item) => sum + item.score, 0) / data.donors.length;
  data.min_added_score = Math.min(...data.donors.map((item) => item.score));
  data.approved = data.assessed && data.quality.hq_status === "pass";
  data.exported = data.selected;
  if (data.assessed && data.quality.checkm2.genome_size != null && bin.original.checkm2.genome_size != null) {
    data.quality = { ...data.quality, checkm2: { ...data.quality.checkm2,
      genome_size: bin.original.checkm2.genome_size + data.added_bp,
      contig_count: bin.original.checkm2.contig_count + data.added_contig_count } };
  }
  bin.proposals.push(data);
  if (data.selected) {
    bin.selected_proposal_id = data.id;
    updateBinQuality(bin, data.quality);
    bin.contig_evidence = contigEvidence(bin, data);
  }
  return data;
}

const focus = addBin("bin_042", quality(85.4, 2.4, rna(true, false, true, 17)));
const selected = addProposal(focus, { id: "P-042-L3", assessed: true, selected: true, quality: quality(94.7, 2.9),
  priority_rank: 3, donors: [
    rankedDonor("contig_514", 1, { length_bp: 10800, ranks: [2, 1, 3] }),
    rankedDonor("contig_276", 2, { mean_depth: 33.6, depth_variance: 11.4, ranks: [1, 4, 2] }),
    rankedDonor("contig_982", 3, { length_bp: 8600, mean_depth: 32.9, depth_variance: 13.2, ranks: [9, 3, 5] }),
  ] });
focus.contig_evidence.added = [
  { id: "contig_514", gc_fraction: .45, sequence_sha256: "4e4cd8094e1041716f728927e25d08c7d19cf94c01d896fb01c5d07d67b6879c" },
  { id: "contig_276", gc_fraction: .47, sequence_sha256: "71d75289d2936269e4e78b2a9759c2f1e68934dc3dbd8c5db320c175e6aa0350" },
  { id: "contig_982", gc_fraction: .487, sequence_sha256: "cfe291575dab07e3cd3f1b70535dd60719b7475b709d61d6818b96ae3318f1e1" },
];
focus.contig_evidence.rna_features = [
  { contig_id: "contig_514", feature: "16S rRNA", start_bp: 2401, end_bp: 3900, strand: "+" },
  { contig_id: "contig_276", feature: "tRNA-Lys", start_bp: 301, end_bp: 380, strand: "-" },
  { contig_id: "contig_982", feature: "tRNA-Trp", start_bp: 521, end_bp: 600, strand: "+" },
];
const shared = rankedDonor("contig_063_shared", 1, { length_bp: 12000, mean_depth: 31.7, ranks: [1, 2, 3] });
addProposal(focus, { id: "P-042-L1", assessed: true, quality: quality(92.1, 2.5, rna(true, true, true, 18)),
  donors: selected.donors.slice(0, 1) });
addProposal(focus, { id: "P-042-L2", assessed: true, priority_rank: 2, quality: quality(93.2, 2.7),
  donors: selected.donors.slice(0, 2) });
addProposal(focus, { id: "P-042-L4", assessed: true, priority_rank: 4, within_size_rank: 2,
  quality: quality(85.8, 2.4, focus.original.rna), donors: [rankedDonor("contig_042_unused", 7)] });
addProposal(focus, { id: "P-042-L5", assessed: true, priority_rank: 5, within_size_rank: 2, quality: quality(93.7, 3.2),
  donors: [selected.donors[0], rankedDonor(shared.id, 4, { length_bp: shared.length_bp,
    mean_depth: shared.mean_depth, ranks: [6, 7, 8] })] });
const second = addBin("bin_063", quality(76.8, 4.9, rna(false, false, true, 17)));
addProposal(second, { assessed: true, selected: true, priority_rank: 2, quality: quality(90.2, 3.7, rna(true, true, true, 18)),
  donors: [shared, rankedDonor("contig_063_second", 2, { mean_depth: 29.4, ranks: [4, 1, 4] })] });
addBin("bin_118", quality(92, 2.8));
const failed = addBin("bin_156", quality(70.1, 5.6, rna(false, true, true, 15)));
addProposal(failed, { assessed: true, quality: quality(91.5, 4, rna(true, true, true, 17)) });
const lowContamination = addBin("bin_181", quality(93.9, 5.6, rna(true, true, true, 18)));
addProposal(lowContamination, { assessed: true, selected: true, quality: quality(96.3, 3.8),
  donors: [rankedDonor("contig_181_selected", 1, { mean_depth: 19.8, ranks: [3, 1, 1] })] });
const incomplete = addBin("bin_207", quality(78.5, 6.1, unknownRna));
addProposal(incomplete, { assessed: true, quality: quality(91, 4.6, unknownRna) });

const occupied = new Set(rows.map((bin) => bin.id));
for (let i = 1; i <= 248; i++) {
  const id = "bin_" + String(i).padStart(3, "0");
  if (occupied.has(id)) continue;
  const recipient = rows.length < 190;
  const completeness = 61 + (i * 13 % 380) / 10;
  const contamination = 1 + (i * 11 % 93) / 10;
  const original = quality(completeness, contamination,
    i % 13 === 0 ? unknownRna : rna(true, true, i % 8 !== 0, 17 + i % 4));
  const bin = addBin(id, original, recipient);
  if (!recipient || original.hq_status !== "fail") continue;
  const candidate = quality(Math.min(100, completeness + 7.7), contamination + .4);
  if (candidate.hq_status === "pass" && i % 3 === 0) {
    const donors = Array.from({ length: 1 + i % 4 }, (_, index) => rankedDonor(
      "contig_" + i + "_selected_" + (index + 1), index + 1, {
        mean_depth: (8 + i % 19 * 3.2) * (1 + (index - 1) * .13),
        ranks: [1 + (i + index) % 12, 1 + (i * 2 + index) % 19, 1 + (i * 3 + index) % 29],
      }));
    addProposal(bin, { assessed: true, selected: true, quality: candidate, priority_rank: donors.length, donors });
  } else if (candidate.hq_status === "fail" && i % 2 === 0) {
    addProposal(bin, { assessed: true, quality: candidate });
  }
}

const targeted = rows.filter((bin) => bin.proposals.length);
const proposals = targeted.flatMap((bin) => bin.proposals);
const constructions = new Set(targeted.flatMap((bin) => bin.proposals.map((proposal) =>
  JSON.stringify([bin.id, ...proposal.donors.map(({ id }) => id).sort()])))).size;
const hq_policy = { mode: "external", standard: "mimag",
  description: "Computational HQ requires CheckM2 completeness >90%, contamination <5%, detected 5S, 16S and 23S rRNAs, and at least 18 directly reported canonical tRNA types." };

export const example = {
  format: "bincomplete-report", schema_version: 2, synthetic: true, hq_policy,
  provenance: {
    bincomplete_version: "0.7.0b1 (synthetic example)", dataset_identity: "synthetic-inspector-example", selection_optimal: true,
    selection_canonical_tie_break: true, selection_upper_bound: rows.filter((bin) => bin.selected_proposal_id).length,
    approved_recipient_union: targeted.filter((bin) => bin.proposals.some((proposal) => proposal.approved)).length,
    priority: { strategy: "size_balanced_weakest_donor", version: 1, first_tier_limit: 40 },
    assessment_sources: [{ tool: "CheckM2", version: "Example", settings: "Synthetic quality measurements", format: "checkm2" },
      { tool: "External RNA annotation", version: "Example", settings: "Synthetic marker calls and tRNA amino acid types", format: "tsv" }],
  },
  ...summarize({ bins: rows, hq_policy }),
  comparison: {
    methods: { [method]: {
      method, evaluated_recipients: targeted.length, scored_candidates: targeted.length * 100,
      proposals: proposals.length, distinct_constructions: constructions, constructions_unique_to_method: constructions,
      score_kind: "rank_derived", search: { name: "expanded_ranked_alternatives", max_checks: 128,
        singleton_depth: 50, boundary_width: 2, max_added_fraction: 1 },
    } },
    common_recipients_all_methods: targeted.length, distinct_construction_union: constructions,
    donor_contigs_proposed_for_multiple_recipients: 1, pairwise: [],
  },
  bins: rows,
};
