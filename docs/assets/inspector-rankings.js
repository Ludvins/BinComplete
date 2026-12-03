import { el, num, panel } from "./inspector-ui.js";

export const classifierLabels = [
  ["kmers", "4-mers"], ["hgb_full_pool", "DNABERT-S HGB"], ["logistic_full_pool", "Logistic regression"],
];
const rankBands = [["Top 5", "top-five"], ["Over 5 to 10", "top-ten"], ["Above 10", "above-ten"]];
const rankBand = (rank) => rank <= 5 ? 0 : rank <= 10 ? 1 : 2;

function contigRanks(proposal, method) {
  const { donors, added_contig_count: count } = proposal ?? {};
  if (!donors?.length || donors.length !== count) return null;
  const ranks = [];
  for (const { classifier_ranks: saved } of donors) {
    const rank = saved?.[method];
    if (!Number.isFinite(rank) || rank < 1) return null;
    ranks.push(rank);
  }
  return ranks;
}

export function classifierRankSummary(proposal, method) {
  const ranks = contigRanks(proposal, method);
  if (!ranks) return null;
  ranks.sort((left, right) => left - right);
  const middle = Math.floor(ranks.length / 2);
  const median = ranks.length % 2 ? ranks[middle] : (ranks[middle - 1] + ranks[middle]) / 2;
  return { median, best: ranks[0], worst: ranks.at(-1) };
}

export function classifierRankCell(summary) {
  if (!summary) return "—";
  const { median, best, worst } = summary;
  const [, kind] = rankBands[rankBand(median)];
  const cell = el("span", `rank-cell ${kind}`, num(median));
  cell.title = `Median rank ${num(median)} · range ${num(best)}–${num(worst)}`;
  return cell;
}

function rankDistribution(rows) {
  const legend = el("ul", "bar-legend", ...rankBands.map(([label, kind]) =>
    el("li", "", el("span", `bar-fill ${kind}`), label)));
  const bars = classifierLabels.map(([method, label]) => {
    const counts = [0, 0, 0];
    for (const { ranks } of rows) counts[rankBand(ranks.get(method))]++;
    const parts = rankBands.flatMap(([band, kind], index) => {
      const count = counts[index];
      if (!count) return [];
      const part = el("span", `bar-fill ${kind}`, el("span", "", num(count)));
      part.style.flexGrow = count;
      part.title = `${band} · ${num(count)} of ${num(rows.length)} proposals`;
      return [part];
    });
    const bar = el("div", "rank-bar bar-track", ...parts);
    bar.setAttribute("role", "img");
    bar.setAttribute("aria-label", `${label} · ${rankBands.map(([band], i) => `${band}: ${num(counts[i])}`).join(", ")}`);
    return el("li", "", el("span", "", label), bar);
  });
  return [legend, el("ul", "bar-chart rank-bars", ...bars)];
}

export function classifierRankings(proposals) {
  const approved = proposals.filter((proposal) => proposal.approved);
  const selected = approved.filter((proposal) => proposal.selected);
  const ranked = approved.flatMap((proposal) => {
    const ranks = classifierLabels.map(([method]) => {
      const saved = contigRanks(proposal, method);
      return [method, saved ? Math.max(...saved) : null];
    });
    return ranks.every(([, rank]) => rank !== null)
      ? [{ selected: proposal.selected, ranks: new Map(ranks) }] : [];
  });
  if (!ranked.length) return null;

  let outcome = ranked.some((row) => row.selected) ? "selected" : "approved";
  const filters = el("div", "rank-outcome-pills");
  filters.setAttribute("role", "group");
  filters.setAttribute("aria-label", "Proposal outcome");
  const buttons = new Map([["selected", "Selected"], ["approved", "Approved"]].map(([value, label]) => {
    const button = el("button", "", label);
    button.type = "button";
    button.setAttribute("aria-pressed", String(outcome === value));
    button.addEventListener("click", () => {
      if (outcome === value) return;
      buttons.get(outcome).setAttribute("aria-pressed", "false");
      outcome = value;
      button.setAttribute("aria-pressed", "true");
      render();
    });
    filters.append(button);
    return [value, button];
  }));
  const content = el("div", "rank-content");
  function render() {
    const selectedOnly = outcome === "selected";
    const rows = selectedOnly ? ranked.filter((row) => row.selected) : ranked;
    const total = selectedOnly ? selected.length : approved.length;
    const missing = rows.length < total
      ? el("p", "chart-caption", `Complete classifier ranks for ${num(rows.length)} of ${num(total)} proposals.`) : null;
    content.replaceChildren(
      el("h3", "", "Rank distribution"),
      el("p", "chart-caption", "Worst rank among each proposal’s added contigs. Lower is better."),
      ...(missing ? [missing] : []),
      ...(rows.length ? rankDistribution(rows)
        : [el("p", "description", "No proposals with complete classifier ranks in this group.")]),
    );
  }
  render();
  const section = panel("Classifier rankings",
    el("div", "rank-controls",
      el("p", "chart-caption", `${num(approved.length)} approved · ${num(selected.length)} selected`),
      filters),
    content);
  section.classList.add("classifier-rankings");
  return section;
}
