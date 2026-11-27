// Annex S — AMBE+2 half-rate dibit interleave table.
//
// Normative TIA-102.BABA-A Annex data, fixed and verified against the
// published standard. Read verbatim: do not reformat, "clean up", or
// reconstruct these values from a formula.

pub(crate) static ANNEX_S: [DibitMap; 36] = [
    DibitMap { bit1_vec: 0, bit1_idx: 23, bit0_vec: 0, bit0_idx: 5 },
    DibitMap { bit1_vec: 1, bit1_idx: 10, bit0_vec: 2, bit0_idx: 3 },
    DibitMap { bit1_vec: 0, bit1_idx: 22, bit0_vec: 0, bit0_idx: 4 },
    DibitMap { bit1_vec: 1, bit1_idx: 9, bit0_vec: 2, bit0_idx: 2 },
    DibitMap { bit1_vec: 0, bit1_idx: 21, bit0_vec: 0, bit0_idx: 3 },
    DibitMap { bit1_vec: 1, bit1_idx: 8, bit0_vec: 2, bit0_idx: 1 },
    DibitMap { bit1_vec: 0, bit1_idx: 20, bit0_vec: 0, bit0_idx: 2 },
    DibitMap { bit1_vec: 1, bit1_idx: 7, bit0_vec: 2, bit0_idx: 0 },
    DibitMap { bit1_vec: 0, bit1_idx: 19, bit0_vec: 0, bit0_idx: 1 },
    DibitMap { bit1_vec: 1, bit1_idx: 6, bit0_vec: 3, bit0_idx: 13 },
    DibitMap { bit1_vec: 0, bit1_idx: 18, bit0_vec: 0, bit0_idx: 0 },
    DibitMap { bit1_vec: 1, bit1_idx: 5, bit0_vec: 3, bit0_idx: 12 },
    DibitMap { bit1_vec: 0, bit1_idx: 17, bit0_vec: 1, bit0_idx: 22 },
    DibitMap { bit1_vec: 1, bit1_idx: 4, bit0_vec: 3, bit0_idx: 11 },
    DibitMap { bit1_vec: 0, bit1_idx: 16, bit0_vec: 1, bit0_idx: 21 },
    DibitMap { bit1_vec: 1, bit1_idx: 3, bit0_vec: 3, bit0_idx: 10 },
    DibitMap { bit1_vec: 0, bit1_idx: 15, bit0_vec: 1, bit0_idx: 20 },
    DibitMap { bit1_vec: 1, bit1_idx: 2, bit0_vec: 3, bit0_idx: 9 },
    DibitMap { bit1_vec: 0, bit1_idx: 14, bit0_vec: 1, bit0_idx: 19 },
    DibitMap { bit1_vec: 1, bit1_idx: 1, bit0_vec: 3, bit0_idx: 8 },
    DibitMap { bit1_vec: 0, bit1_idx: 13, bit0_vec: 1, bit0_idx: 18 },
    DibitMap { bit1_vec: 1, bit1_idx: 0, bit0_vec: 3, bit0_idx: 7 },
    DibitMap { bit1_vec: 0, bit1_idx: 12, bit0_vec: 1, bit0_idx: 17 },
    DibitMap { bit1_vec: 2, bit1_idx: 10, bit0_vec: 3, bit0_idx: 6 },
    DibitMap { bit1_vec: 0, bit1_idx: 11, bit0_vec: 1, bit0_idx: 16 },
    DibitMap { bit1_vec: 2, bit1_idx: 9, bit0_vec: 3, bit0_idx: 5 },
    DibitMap { bit1_vec: 0, bit1_idx: 10, bit0_vec: 1, bit0_idx: 15 },
    DibitMap { bit1_vec: 2, bit1_idx: 8, bit0_vec: 3, bit0_idx: 4 },
    DibitMap { bit1_vec: 0, bit1_idx: 9, bit0_vec: 1, bit0_idx: 14 },
    DibitMap { bit1_vec: 2, bit1_idx: 7, bit0_vec: 3, bit0_idx: 3 },
    DibitMap { bit1_vec: 0, bit1_idx: 8, bit0_vec: 1, bit0_idx: 13 },
    DibitMap { bit1_vec: 2, bit1_idx: 6, bit0_vec: 3, bit0_idx: 2 },
    DibitMap { bit1_vec: 0, bit1_idx: 7, bit0_vec: 1, bit0_idx: 12 },
    DibitMap { bit1_vec: 2, bit1_idx: 5, bit0_vec: 3, bit0_idx: 1 },
    DibitMap { bit1_vec: 0, bit1_idx: 6, bit0_vec: 1, bit0_idx: 11 },
    DibitMap { bit1_vec: 2, bit1_idx: 4, bit0_vec: 3, bit0_idx: 0 },
];
