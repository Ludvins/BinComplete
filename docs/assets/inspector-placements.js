import { el, link, num, routeTo } from "./inspector-ui.js";

export function selectedDonorPlacements(report, recipient) {
  const dataset = report.datasetByBin?.get(recipient);
  const byDonor = new Map();
  let complete = true;
  for (const bin of report.bins) {
    if (bin.selected_proposal_id === null || report.datasetByBin?.get(bin.id) !== dataset) continue;
    const proposal = report.byProposal.get(bin.selected_proposal_id);
    if (!proposal?.donors || proposal.donors.length !== proposal.added_contig_count) complete = false;
    const destination = { bin: bin.id, proposal: bin.selected_proposal_id };
    for (const { id } of proposal?.donors ?? []) {
      if (!byDonor.has(id)) byDonor.set(id, []);
      byDonor.get(id).push(destination);
    }
  }
  return { byDonor, complete };
}

function destinationLink(destination, recipient, label) {
  const here = destination.bin === recipient;
  return link(label, routeTo(here ? "proposals" : "bins", here ? destination.proposal : destination.bin));
}

export function proposalPlacement(item, recipient, { byDonor, complete }) {
  if (!item.donors?.length || item.donors.length !== item.added_contig_count) {
    return el("span", "proposal-placement", "Contig placement unavailable");
  }
  const groups = new Map();
  let unplaced = 0;
  for (const { id } of item.donors) {
    const destinations = byDonor.get(id);
    if (!destinations) {
      unplaced++;
      continue;
    }
    for (const destination of destinations) {
      if (!groups.has(destination.bin)) groups.set(destination.bin, { destination, count: 0 });
      groups.get(destination.bin).count++;
    }
  }
  const entries = [...groups.values()].map(({ destination, count }) => {
    const contigs = `${num(count)} ${count === 1 ? "contig" : "contigs"}`;
    return destination.bin === recipient
      ? el("span", "", destinationLink(destination, recipient, `${contigs} kept here`))
      : el("span", "", `${contigs} used in `, destinationLink(destination, recipient, destination.bin));
  });
  if (unplaced) entries.push(el("span", "",
    complete ? `${num(unplaced)} not in the saved selection` : `Placement unavailable for ${num(unplaced)}`));
  return el("span", "proposal-placement", ...entries);
}

export function donorPlacement(id, recipient, { byDonor, complete }) {
  const destinations = byDonor.get(id);
  if (!destinations) return complete ? "Not in the saved selection" : "Placement unavailable";
  return el("span", "proposal-placement", ...destinations.map((destination) => el("span", "",
    destinationLink(destination, recipient, destination.bin === recipient ? "Kept here · selected proposal" : destination.bin))));
}
