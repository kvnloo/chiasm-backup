"""Regression tests for GitHub issue openevidence/chiasm#18:
ascertainment-consistent genome-wide 9-cell parental prior, specific-ALT per-read
substitution error calibration, exact posterior-class Mendelian classification,
sub-tile region invariance, sex-chromosome ploidy handling, trio/duo symmetry,
and small-indel de novo, parental allelic dropout, REF-dropout MV guard, and
homopolymer stutter / low-VAF artifact suppression.
"""
from __future__ import annotations

import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

try:
    import pysam
    HAS_PYSAM = True
except ImportError:
    HAS_PYSAM = False

import chiasm

pytestmark = pytest.mark.skipif(not HAS_PYSAM, reason="pysam required")

# Realistic human autosomal polymorphic parental pair weights:
# marginal REF/HET/HOM = (0.28, 0.51, 0.21) on polymorphic candidate sites.
_POLY_PAIRS: list[tuple[tuple[int, int], float]] = [
    ((0, 1), 0.22),
    ((1, 0), 0.22),
    ((1, 1), 0.19),
    ((0, 2), 0.06),
    ((2, 0), 0.06),
    ((1, 2), 0.10),
    ((2, 1), 0.10),
    ((2, 2), 0.05),
]
_ALT_TRANS = str.maketrans("ACGT", "CTAG")  # C->T, A->C, G->A, T->G
_SUB_CHOICES = {
    ord("A"): (ord("C"), ord("G"), ord("T")),
    ord("C"): (ord("A"), ord("G"), ord("T")),
    ord("G"): (ord("A"), ord("C"), ord("T")),
    ord("T"): (ord("A"), ord("C"), ord("G")),
}


@dataclass
class _ControlledSite:
    pos0: int
    ref_base: str
    alt_base: str
    prob_pile: tuple[int, int, tuple[int, int] | None]
    mat_pile: tuple[int, int, tuple[int, int] | None]
    pat_pile: tuple[int, int, tuple[int, int] | None]


def _make_ref(rng: np.random.Generator, length: int) -> str:
    lut = np.frombuffer(b"ACGT", dtype=np.uint8)
    return lut[rng.integers(0, 4, size=length, dtype=np.uint8)].tobytes().decode("ascii")


def _write_fasta(fa_path: Path, contigs: list[tuple[str, str]]) -> None:
    with open(fa_path, "w", encoding="ascii") as fh:
        for name, seq in contigs:
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i : i + 80] + "\n")
    pysam.faidx(str(fa_path))


def _gt_to_haps(ref_seq: str, variants: list[tuple[int, str, int]]) -> tuple[bytes, bytes]:
    """Build (hap0, hap1) byte sequences from (pos0, alt_base, dosage in {0,1,2})."""
    h0 = bytearray(ref_seq.encode("ascii"))
    h1 = bytearray(ref_seq.encode("ascii"))
    for pos0, alt_b, g in variants:
        b = ord(alt_b)
        if g == 2:
            h0[pos0] = b
            h1[pos0] = b
        elif g == 1:
            h1[pos0] = b
    return bytes(h0), bytes(h1)


def _sample_child_gt(rng: np.random.Generator, gm: int, gp: int) -> int:
    am = 0 if gm == 0 else (1 if gm == 2 else int(rng.integers(0, 2)))
    ap = 0 if gp == 0 else (1 if gp == 2 else int(rng.integers(0, 2)))
    return am + ap


def _build_qual_templates(
    rng: np.random.Generator,
    rlen: int,
    n_templates: int = 64,
    low_bq_frac: float = 0.03,
    hi_q: int = 37,
    lo_q_range: tuple[int, int] = (10, 14),
) -> tuple[list[array.array], list[np.ndarray]]:
    quals: list[array.array] = []
    low_idxs: list[np.ndarray] = []
    n_low = int(round(rlen * low_bq_frac))
    for _ in range(n_templates):
        q = np.full(rlen, hi_q, dtype=np.uint8)
        if n_low > 0:
            idx = rng.choice(rlen, size=n_low, replace=False)
            q[idx] = rng.integers(lo_q_range[0], lo_q_range[1] + 1, size=n_low, dtype=np.uint8)
        else:
            idx = np.empty(0, dtype=np.int64)
        quals.append(array.array("B", q.tobytes()))
        low_idxs.append(idx)
    return quals, low_idxs


def _write_single_contig_bam(
    bam_path: Path,
    chrom: str,
    ref_seq: str,
    h0: bytes,
    h1: bytes,
    depth: float,
    rlen: int,
    seed: int,
    ctrl_sites: list[_ControlledSite],
    role: str,
    err_rate: float = 0.002,
    low_bq_frac: float = 0.03,
    low_bq_err: float = 0.06,
) -> None:
    """Write a coordinate-sorted, indexed single-contig BAM with exact controlled piles."""
    rr = np.random.default_rng(seed)
    L = len(ref_seq)
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": chrom, "LN": L}]}

    n_reads = max(20, int(round(L * depth / rlen)))
    starts = np.sort(rr.integers(0, L - rlen, size=n_reads))
    haps = rr.integers(0, 2, size=n_reads, dtype=np.uint8)

    if ctrl_sites:
        ctrl_pos = np.array(sorted(cs.pos0 for cs in ctrl_sites), dtype=np.int64)
        idx = np.searchsorted(ctrl_pos, starts, side="left")
        idx_safe = np.minimum(idx, len(ctrl_pos) - 1)
        ov = (idx < len(ctrl_pos)) & (ctrl_pos[idx_safe] < starts + rlen)
        starts = starts[~ov]
        haps = haps[~ov]

    hi_qual_arr = array.array("B", bytes([37]) * rlen)
    ctrl_recs: list[tuple[int, str, array.array, int, str]] = []
    for cs in ctrl_sites:
        n_ref, n_alt, alt_bq = (
            cs.prob_pile if role == "prob" else (cs.mat_pile if role == "mat" else cs.pat_pile)
        )
        tot = n_ref + n_alt
        if tot == 0:
            continue
        ref_b = ord(cs.ref_base)
        alt_b = ord(cs.alt_base)
        alt_indices = set(np.linspace(0, tot - 1, num=n_alt, dtype=int).tolist()) if n_alt > 0 else set()
        for k in range(tot):
            if len(alt_indices) >= n_alt:
                break
            alt_indices.add(k)
        alt_s = 0
        ref_s = 0
        for k in range(tot):
            off = int(round(0.28 * rlen + (0.44 * rlen * k) / max(1, tot - 1)))
            st = cs.pos0 - off
            seq_b = bytearray(h0[st : st + rlen])
            is_alt = k in alt_indices
            seq_b[off] = alt_b if is_alt else ref_b
            if is_alt:
                flag = 16 if (alt_s & 1) else 0
                alt_s += 1
            else:
                flag = 16 if (ref_s & 1) else 0
                ref_s += 1
            if is_alt and alt_bq is not None:
                q_arr = array.array("B", bytes([37]) * rlen)
                q_arr[off] = int(rr.integers(alt_bq[0], alt_bq[1] + 1))
            else:
                q_arr = hi_qual_arr
            ctrl_recs.append((st, seq_b.decode("ascii"), q_arr, flag, f"c_{cs.pos0}_{k}"))
    ctrl_recs.sort(key=lambda x: x[0])

    qual_tmpls, low_idxs = _build_qual_templates(rr, rlen, low_bq_frac=low_bq_frac)
    n_tmpls = len(qual_tmpls)
    cigar_full = [(0, rlen)]
    n_bg = len(starts)
    bg_flags = np.where(rr.random(n_bg) < 0.5, 0, 16)
    hi_errs = rr.binomial(rlen, err_rate, size=n_bg) if err_rate > 0 else np.zeros(n_bg, dtype=np.int64)
    n_low = len(low_idxs[0])
    lo_errs = (
        rr.binomial(n_low, low_bq_err, size=n_bg)
        if (n_low > 0 and low_bq_err > 0)
        else np.zeros(n_bg, dtype=np.int64)
    )

    ci = 0
    n_ctrl = len(ctrl_recs)
    with pysam.AlignmentFile(str(bam_path), "wb", header=hdr) as out:
        for i in range(n_bg):
            st = int(starts[i])
            while ci < n_ctrl and ctrl_recs[ci][0] <= st:
                cst, cseq, cqual, cflag, cqn = ctrl_recs[ci]
                a = pysam.AlignedSegment()
                a.query_name = cqn
                a.reference_id = 0
                a.reference_start = cst
                a.query_sequence = cseq
                a.query_qualities = cqual
                a.cigartuples = cigar_full
                a.flag = cflag
                a.mapping_quality = 60
                out.write(a)
                ci += 1

            seq_b = bytearray((h0 if haps[i] == 0 else h1)[st : st + rlen])
            ti = i & (n_tmpls - 1)
            ne_hi = int(hi_errs[i])
            if ne_hi > 0:
                ep = rr.integers(0, rlen, size=ne_hi)
                ch = rr.integers(0, 3, size=ne_hi)
                for k_e in range(ne_hi):
                    idx_e = int(ep[k_e])
                    opts = _SUB_CHOICES.get(seq_b[idx_e])
                    if opts is not None:
                        seq_b[idx_e] = opts[int(ch[k_e])]
            ne_lo = int(lo_errs[i])
            if ne_lo > 0:
                lidx = low_idxs[ti]
                n_take = min(ne_lo, len(lidx))
                ep = rr.choice(lidx, size=n_take, replace=False)
                ch = rr.integers(0, 3, size=n_take)
                for k_e in range(n_take):
                    idx_e = int(ep[k_e])
                    opts = _SUB_CHOICES.get(seq_b[idx_e])
                    if opts is not None:
                        seq_b[idx_e] = opts[int(ch[k_e])]

            a = pysam.AlignedSegment()
            a.query_name = f"r_{i}"
            a.reference_id = 0
            a.reference_start = st
            a.query_sequence = seq_b.decode("ascii")
            a.query_qualities = qual_tmpls[ti]
            a.cigartuples = cigar_full
            a.flag = int(bg_flags[i])
            a.mapping_quality = 60
            out.write(a)

        while ci < n_ctrl:
            cst, cseq, cqual, cflag, cqn = ctrl_recs[ci]
            a = pysam.AlignedSegment()
            a.query_name = cqn
            a.reference_id = 0
            a.reference_start = cst
            a.query_sequence = cseq
            a.query_qualities = cqual
            a.cigartuples = cigar_full
            a.flag = cflag
            a.mapping_quality = 60
            out.write(a)
            ci += 1

    pysam.index(str(bam_path))


def _write_multi_contig_bam(
    bam_path: Path,
    contig_defs: list[tuple[str, str]],
    contig_plans: dict[str, tuple[bytes, bytes, float, list[tuple[int, str, str, int, int]]]],
    rlen: int,
    seed: int,
    err_rate: float = 0.001,
) -> None:
    """Write a coordinate-sorted, indexed multi-contig BAM.

    contig_plans maps chrom -> (h0, h1, depth, controlled_piles) where each controlled pile is
    (pos0, ref_base, alt_base, n_ref, n_alt). Contigs absent or with depth <= 0 receive 0 reads.
    """
    rr = np.random.default_rng(seed)
    hdr = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": nm, "LN": len(sq)} for nm, sq in contig_defs],
    }
    hi_qual = array.array("B", bytes([37]) * rlen)
    cigar_full = [(0, rlen)]

    with pysam.AlignmentFile(str(bam_path), "wb", header=hdr) as out:
        for tid, (cname, rseq) in enumerate(contig_defs):
            plan = contig_plans.get(cname)
            if plan is None:
                continue
            h0, h1, depth, ctrl = plan
            if depth <= 0.0:
                continue
            L = len(rseq)
            n_reads = max(20, int(round(L * depth / rlen)))
            starts = np.sort(rr.integers(0, L - rlen, size=n_reads))
            haps = rr.integers(0, 2, size=n_reads, dtype=np.uint8)

            if ctrl:
                cpos = np.array(sorted(x[0] for x in ctrl), dtype=np.int64)
                idx = np.searchsorted(cpos, starts, side="left")
                idx_safe = np.minimum(idx, len(cpos) - 1)
                ov = (idx < len(cpos)) & (cpos[idx_safe] < starts + rlen)
                starts = starts[~ov]
                haps = haps[~ov]

            ctrl_recs: list[tuple[int, str, int, str]] = []
            for pos0, rb, ab, n_ref, n_alt in ctrl:
                tot = n_ref + n_alt
                if tot == 0:
                    continue
                alt_idx = set(np.linspace(0, tot - 1, num=n_alt, dtype=int).tolist()) if n_alt > 0 else set()
                for k in range(tot):
                    if len(alt_idx) >= n_alt:
                        break
                    alt_idx.add(k)
                a_s = 0
                r_s = 0
                for k in range(tot):
                    off = int(round(0.28 * rlen + (0.44 * rlen * k) / max(1, tot - 1)))
                    st = pos0 - off
                    sb = bytearray(h0[st : st + rlen])
                    is_alt = k in alt_idx
                    sb[off] = ord(ab) if is_alt else ord(rb)
                    if is_alt:
                        fl = 16 if (a_s & 1) else 0
                        a_s += 1
                    else:
                        fl = 16 if (r_s & 1) else 0
                        r_s += 1
                    ctrl_recs.append((st, sb.decode("ascii"), fl, f"c_{tid}_{pos0}_{k}"))
            ctrl_recs.sort(key=lambda x: x[0])

            n_bg = len(starts)
            flags = np.where(rr.random(n_bg) < 0.5, 0, 16)
            errs = rr.binomial(rlen, err_rate, size=n_bg) if err_rate > 0 else np.zeros(n_bg, dtype=np.int64)
            ci = 0
            for i in range(n_bg):
                st = int(starts[i])
                while ci < len(ctrl_recs) and ctrl_recs[ci][0] <= st:
                    cst, cseq, cfl, cqn = ctrl_recs[ci]
                    a = pysam.AlignedSegment()
                    a.query_name = cqn
                    a.reference_id = tid
                    a.reference_start = cst
                    a.query_sequence = cseq
                    a.query_qualities = hi_qual
                    a.cigartuples = cigar_full
                    a.flag = cfl
                    a.mapping_quality = 60
                    out.write(a)
                    ci += 1

                sb = bytearray((h0 if haps[i] == 0 else h1)[st : st + rlen])
                ne = int(errs[i])
                if ne > 0:
                    ep = rr.integers(0, rlen, size=ne)
                    ch = rr.integers(0, 3, size=ne)
                    for k_e in range(ne):
                        idx_e = int(ep[k_e])
                        opts = _SUB_CHOICES.get(sb[idx_e])
                        if opts is not None:
                            sb[idx_e] = opts[int(ch[k_e])]

                a = pysam.AlignedSegment()
                a.query_name = f"r_{tid}_{i}"
                a.reference_id = tid
                a.reference_start = st
                a.query_sequence = sb.decode("ascii")
                a.query_qualities = hi_qual
                a.cigartuples = cigar_full
                a.flag = int(flags[i])
                a.mapping_quality = 60
                out.write(a)

            while ci < len(ctrl_recs):
                cst, cseq, cfl, cqn = ctrl_recs[ci]
                a = pysam.AlignedSegment()
                a.query_name = cqn
                a.reference_id = tid
                a.reference_start = cst
                a.query_sequence = cseq
                a.query_qualities = hi_qual
                a.cigartuples = cigar_full
                a.flag = cfl
                a.mapping_quality = 60
                out.write(a)
                ci += 1

    pysam.index(str(bam_path))


def _check_pl_gt_zero(rec: pysam.VariantRecord) -> None:
    """Assert PL[GT] == 0 for every called sample on a VCF record."""
    for sname in rec.samples:
        s = rec.samples[sname]
        gt = s["GT"]
        pl = s["PL"]
        if gt is None or any(a is None for a in gt):
            continue
        if len(gt) == 1:
            assert len(pl) == 2, f"{sname} haploid PL length != 2 at {rec.chrom}:{rec.pos}: {pl}"
            assert pl[gt[0]] == 0, f"{sname} PL[GT] != 0 at {rec.chrom}:{rec.pos}: GT={gt} PL={pl}"
        else:
            dos = gt[0] + gt[1]
            assert len(pl) == 3, f"{sname} diploid PL length != 3 at {rec.chrom}:{rec.pos}: {pl}"
            assert pl[dos] == 0, f"{sname} PL[GT] != 0 at {rec.chrom}:{rec.pos}: GT={gt} PL={pl}"


def _gt_dos(gt: tuple[int | None, ...]) -> int:
    return sum(a for a in gt if a is not None)


def test_issue18_trio_joint_prior_and_region_invariance(tmp_path: Path) -> None:
    """End-to-end regression test on a realistic ~1.3 SNPs/kb polymorphic background covering:
    (1) pinned chr19:3292937-style 18x DNMs + uc>0 borderline conditioning guard,
    (2) true inherited low-depth parental allelic dropout (DP 4..12) with monotonic GQ,
    (3) polymorphic REF-dropout MV trap (0,22), carrier ALT skew (24,1), and equal-depth tie dropout,
    (4) child low-VAF, weak-child (13,4), and low-BQ (Q10-Q14) artifact suppression, and
    (5) sub-tile 2 kb targeted region invariance (-r chr19:9000-11000).
    """
    rng = np.random.default_rng(1801)
    L = 450_000
    rlen = 150
    chrom = "chr19"
    ref_list = list(_make_ref(rng, L))

    # Reserve exact C>T coordinates for pinned issue #18 & conditioning checks
    pinned_coords = {
        "pinned_9_5_p22_m18": 10_000,   # 1-based 10001 (inside -r chr19:9000-11000)
        "pinned_9_5_p18_m22": 15_000,   # swapped twin
        "pinned_9_5_p22_m23": 20_000,   # deeper twin
        "pinned_11_5_p28_m18": 23_000,  # #18 uc>0 conditioning guard
    }
    for pos0 in pinned_coords.values():
        ref_list[pos0] = "C"
    ref_seq = "".join(ref_list)
    fa_path = tmp_path / "chr19.fa"
    _write_fasta(fa_path, [(chrom, ref_seq)])

    ctrl_sites: list[_ControlledSite] = [
        _ControlledSite(10_000, "C", "T", (9, 5, None), (18, 0, None), (22, 0, None)),
        _ControlledSite(15_000, "C", "T", (9, 5, None), (22, 0, None), (18, 0, None)),
        _ControlledSite(20_000, "C", "T", (9, 5, None), (23, 0, None), (22, 0, None)),
        _ControlledSite(23_000, "C", "T", (11, 5, None), (18, 0, None), (28, 0, None)),
    ]

    # Low-depth parental allelic dropout (DP 4, 6, 8, 10, 12; one paternal and one maternal each)
    dropout_pat: dict[int, int] = {}
    dropout_mat: dict[int, int] = {}
    cursor = 26_000
    for dp in (4, 6, 8, 10, 12):
        rb = ref_seq[cursor]
        ab = rb.translate(_ALT_TRANS)
        ctrl_sites.append(_ControlledSite(cursor, rb, ab, (10, 10, None), (18, 0, None), (dp, 0, None)))
        dropout_pat[dp] = cursor
        cursor += 1_500

        rb = ref_seq[cursor]
        ab = rb.translate(_ALT_TRANS)
        ctrl_sites.append(_ControlledSite(cursor, rb, ab, (10, 10, None), (dp, 0, None), (18, 0, None)))
        dropout_mat[dp] = cursor
        cursor += 1_500

    # Polymorphic MV & skew regression guards
    poly_ref_drop_pos: list[int] = []
    for is_pat_carrier in (True, False, True, False):
        rb = ref_seq[cursor]
        ab = rb.translate(_ALT_TRANS)
        if is_pat_carrier:
            ctrl_sites.append(_ControlledSite(cursor, rb, ab, (30, 0, None), (30, 0, None), (0, 22, None)))
        else:
            ctrl_sites.append(_ControlledSite(cursor, rb, ab, (30, 0, None), (0, 22, None), (30, 0, None)))
        poly_ref_drop_pos.append(cursor)
        cursor += 1_500

    alt_skew_24_1: list[tuple[int, str]] = []
    for is_pat_carrier in (True, False, True, False):
        rb = ref_seq[cursor]
        ab = rb.translate(_ALT_TRANS)
        if is_pat_carrier:
            ctrl_sites.append(_ControlledSite(cursor, rb, ab, (15, 15, None), (30, 0, None), (24, 1, None)))
            alt_skew_24_1.append((cursor, "PATERNAL"))
        else:
            ctrl_sites.append(_ControlledSite(cursor, rb, ab, (15, 15, None), (24, 1, None), (30, 0, None)))
            alt_skew_24_1.append((cursor, "MATERNAL"))
        cursor += 1_500

    tie_dropout_pos: list[int] = []
    for _ in range(2):
        rb = ref_seq[cursor]
        ab = rb.translate(_ALT_TRANS)
        ctrl_sites.append(_ControlledSite(cursor, rb, ab, (10, 10, None), (12, 0, None), (12, 0, None)))
        tie_dropout_pos.append(cursor)
        cursor += 1_500

    # Child artifact suppression strata (lowvaf 15,3 Q37; weak_child 13,4 Q37; lowbq 12,6 Q10-14)
    artifact_pos: list[tuple[int, str]] = []
    for label, prob_pile in [
        ("lowvaf_15_3", (15, 3, None)),
        ("weak_13_4", (13, 4, None)),
        ("lowbq_12_6", (12, 6, (10, 14))),
    ]:
        for _ in range(4):
            rb = ref_seq[cursor]
            ab = rb.translate(_ALT_TRANS)
            ctrl_sites.append(_ControlledSite(cursor, rb, ab, prob_pile, (20, 0, None), (20, 0, None)))
            artifact_pos.append((cursor, label))
            cursor += 1_500

    ctrl_pos_set = {cs.pos0 for cs in ctrl_sites}
    # Place ~580 realistic polymorphic background SNPs across the rest of the 450 kb contig (~1.3 SNPs/kb)
    pair_keys = [p for p, _ in _POLY_PAIRS]
    pair_probs = np.array([w for _, w in _POLY_PAIRS], dtype=np.float64)
    pair_probs /= pair_probs.sum()

    bg_positions = [p for p in range(2_000, L - 2_000, 740) if all(abs(p - cp) >= 400 for cp in ctrl_pos_set)]
    prob_vars: list[tuple[int, str, int]] = []
    mat_vars: list[tuple[int, str, int]] = []
    pat_vars: list[tuple[int, str, int]] = []
    bg_pos_set: set[int] = set()
    pair_draws = rng.choice(len(pair_keys), size=len(bg_positions), p=pair_probs)
    for pos0, pidx in zip(bg_positions, pair_draws):
        gm, gp = pair_keys[int(pidx)]
        gc = _sample_child_gt(rng, gm, gp)
        ab = ref_seq[pos0].translate(_ALT_TRANS)
        if gc > 0:
            prob_vars.append((pos0, ab, gc))
        if gm > 0:
            mat_vars.append((pos0, ab, gm))
        if gp > 0:
            pat_vars.append((pos0, ab, gp))
        bg_pos_set.add(pos0)

    p_h0, p_h1 = _gt_to_haps(ref_seq, prob_vars)
    m_h0, m_h1 = _gt_to_haps(ref_seq, mat_vars)
    f_h0, f_h1 = _gt_to_haps(ref_seq, pat_vars)

    p_bam = tmp_path / "prob.bam"
    m_bam = tmp_path / "mat.bam"
    f_bam = tmp_path / "pat.bam"
    _write_single_contig_bam(p_bam, chrom, ref_seq, p_h0, p_h1, 18.0, rlen, 1811, ctrl_sites, "prob")
    _write_single_contig_bam(m_bam, chrom, ref_seq, m_h0, m_h1, 18.0, rlen, 1812, ctrl_sites, "mat")
    _write_single_contig_bam(f_bam, chrom, ref_seq, f_h0, f_h1, 18.0, rlen, 1813, ctrl_sites, "pat")

    full_vcf = tmp_path / "trio_full.vcf.gz"
    res = chiasm.call_trio_joint(
        ref_path=str(fa_path),
        proband_bam=str(p_bam),
        maternal_bam=str(m_bam),
        paternal_bam=str(f_bam),
        out_vcf=str(full_vcf),
        threads=3,
        verbose=False,
    )
    assert res.n_mendelian_violation == 0, f"Unexpected Mendelian violations: {res.n_mendelian_violation}"

    recs_by_pos0: dict[int, pysam.VariantRecord] = {}
    with pysam.VariantFile(str(full_vcf)) as vf:
        for rec in vf:
            _check_pl_gt_zero(rec)
            assert list(rec.filter.keys()) in (["PASS"], [])
            recs_by_pos0[rec.pos - 1] = rec

    # 1. All 4 pinned DNMs (chr19:3292937 style + swapped + deeper + uc>0 borderline guard)
    for name, pos0 in pinned_coords.items():
        assert pos0 in recs_by_pos0, f"Missing pinned DNM site {name} at pos0={pos0}"
        r = recs_by_pos0[pos0]
        assert r.info["INHERITANCE"] == "DE_NOVO", f"{name}: expected DE_NOVO, got {r.info['INHERITANCE']}"
        assert _gt_dos(r.samples["PROBAND"]["GT"]) == 1, f"{name}: PROBAND GT={r.samples['PROBAND']['GT']}"
        assert _gt_dos(r.samples["MATERNAL"]["GT"]) == 0, f"{name}: MATERNAL GT={r.samples['MATERNAL']['GT']}"
        assert _gt_dos(r.samples["PATERNAL"]["GT"]) == 0, f"{name}: PATERNAL GT={r.samples['PATERNAL']['GT']}"

    # 2. Low-depth parental allelic dropout (DP 4..12): correct parent, 0 false DNM/MV, monotonic GQ
    pat_gqs: list[int] = []
    mat_gqs: list[int] = []
    for dp in (4, 6, 8, 10, 12):
        rp = recs_by_pos0.get(dropout_pat[dp])
        assert rp is not None, f"Missing paternal dropout site at dp={dp}"
        assert rp.info["INHERITANCE"] == "PATERNAL", f"pat dropout dp={dp}: got {rp.info['INHERITANCE']}"
        pat_gqs.append(int(rp.samples["PATERNAL"]["GQ"]))

        rm = recs_by_pos0.get(dropout_mat[dp])
        assert rm is not None, f"Missing maternal dropout site at dp={dp}"
        assert rm.info["INHERITANCE"] == "MATERNAL", f"mat dropout dp={dp}: got {rm.info['INHERITANCE']}"
        mat_gqs.append(int(rm.samples["MATERNAL"]["GQ"]))

    assert pat_gqs == sorted(pat_gqs, reverse=True) and pat_gqs[0] > pat_gqs[-1], f"Non-descending pat GQs: {pat_gqs}"
    assert mat_gqs == sorted(mat_gqs, reverse=True) and mat_gqs[0] > mat_gqs[-1], f"Non-descending mat GQs: {mat_gqs}"

    # 3. Polymorphic MV trap (0,22), carrier ALT skew (24,1), and equal-depth tie dropout (12,0 vs 12,0)
    for pos0 in poly_ref_drop_pos:
        r = recs_by_pos0.get(pos0)
        assert r is not None, f"Missing polymorphic REF-dropout site at {pos0}"
        assert r.info["INHERITANCE"] == "UNTRANSMITTED", f"REF-dropout MV trap at {pos0}: got {r.info['INHERITANCE']}"

    for pos0, exp_inh in alt_skew_24_1:
        r = recs_by_pos0.get(pos0)
        assert r is not None, f"Missing carrier ALT-skew (24,1) site at {pos0}"
        assert r.info["INHERITANCE"] == exp_inh, f"ALT-skew (24,1) at {pos0}: expected {exp_inh}, got {r.info['INHERITANCE']}"

    for pos0 in tie_dropout_pos:
        r = recs_by_pos0.get(pos0)
        assert r is not None, f"Missing tie-dropout site at {pos0}"
        assert r.info["INHERITANCE"] == "BOTH", f"Tie-dropout (12,0 vs 12,0) at {pos0}: got {r.info['INHERITANCE']}"

    # 4. Child artifact suppression (lowvaf 15,3; weak 13,4; lowbq 12,6 Q10-14)
    for pos0, label in artifact_pos:
        r = recs_by_pos0.get(pos0)
        if r is not None:
            inh = r.info.get("INHERITANCE")
            assert inh not in ("DE_NOVO", "MENDELIAN_VIOLATION"), (
                f"Child artifact {label} at {pos0} leaked as {inh} (PROBAND={dict(r.samples['PROBAND'])})"
            )
            assert _gt_dos(r.samples["PROBAND"]["GT"]) == 0, f"Child artifact {label} called non-ref: {dict(r.samples['PROBAND'])}"

    # 5. Background polymorphic sites: zero false DE_NOVO and zero MV
    bg_dnms = [p for p in bg_pos_set if p in recs_by_pos0 and recs_by_pos0[p].info.get("INHERITANCE") == "DE_NOVO"]
    assert len(bg_dnms) == 0, f"Unexpected false DE_NOVO on background polymorphic sites: {bg_dnms}"

    # 6. Sub-tile targeted region invariance (-r chr19:9000-11000 around pinned chr19:10001)
    reg_vcf = tmp_path / "trio_2kb.vcf.gz"
    chiasm.call_trio_joint(
        ref_path=str(fa_path),
        proband_bam=str(p_bam),
        maternal_bam=str(m_bam),
        paternal_bam=str(f_bam),
        out_vcf=str(reg_vcf),
        region="chr19:9000-11000",
        threads=3,
        verbose=False,
    )
    reg_recs: dict[int, pysam.VariantRecord] = {}
    with pysam.VariantFile(str(reg_vcf)) as vf:
        for rec in vf:
            _check_pl_gt_zero(rec)
            reg_recs[rec.pos - 1] = rec

    p_pos0 = pinned_coords["pinned_9_5_p22_m18"]
    assert p_pos0 in reg_recs, "Pinned chr19:10001 missing under -r chr19:9000-11000"
    r_full = recs_by_pos0[p_pos0]
    r_reg = reg_recs[p_pos0]
    assert r_reg.info["INHERITANCE"] == "DE_NOVO" == r_full.info["INHERITANCE"]
    for sname in ("PROBAND", "MATERNAL", "PATERNAL"):
        assert _gt_dos(r_reg.samples[sname]["GT"]) == _gt_dos(r_full.samples[sname]["GT"])
        assert abs(int(r_reg.samples[sname]["GQ"]) - int(r_full.samples[sname]["GQ"])) <= 2, (
            f"2kb region GQ drift for {sname}: full={r_full.samples[sname]['GQ']} vs reg={r_reg.samples[sname]['GQ']}"
        )


def test_issue18_sex_chromosomes_female_x_male_xy(tmp_path: Path) -> None:
    """Verify ploidy-aware genome-wide 9-cell prior & exact posterior-class classifier on:
    (a) Female daughter chrX (pl_c=2, pl_m=2, pl_p=1): paternal, maternal, and DE_NOVO calls,
    (b) Male son chrX (pl_c=1, pl_m=2, pl_p=1) and chrY (pl_c=1, pl_m=0, pl_p=1),
    with 0 MENDELIAN_VIOLATIONs and PL[GT] == 0 across all samples.
    """
    rng = np.random.default_rng(1802)
    L = 30_000
    rlen = 150
    contig_names = ["chr1", "chr2", "chr3", "chr4", "chrX", "chrY"]
    contigs = [(nm, _make_ref(rng, L)) for nm in contig_names]
    ref_map = dict(contigs)
    fa_path = tmp_path / "sex_panel.fa"
    _write_fasta(fa_path, contigs)

    # Autosomes chr1..chr4: diploid 36x with het SNPs in every sample so CopyNumber anchors ploidy=2 cleanly
    auto_pos = list(range(2_000, L - 2_000, 2_200))
    mat_plans: dict[str, tuple[bytes, bytes, float, list[tuple[int, str, str, int, int]]]] = {}
    pat_plans: dict[str, tuple[bytes, bytes, float, list[tuple[int, str, str, int, int]]]] = {}
    dau_plans: dict[str, tuple[bytes, bytes, float, list[tuple[int, str, str, int, int]]]] = {}
    son_plans: dict[str, tuple[bytes, bytes, float, list[tuple[int, str, str, int, int]]]] = {}

    for cname in ("chr1", "chr2", "chr3", "chr4"):
        rseq = ref_map[cname]
        mv, fv, dv, sv = [], [], [], []
        for idx, p0 in enumerate(auto_pos):
            ab = rseq[p0].translate(_ALT_TRANS)
            gm = 1 if (idx % 2 == 0) else 0
            gp = 1 if (idx % 2 == 1) else 0
            mv.append((p0, ab, gm))
            fv.append((p0, ab, gp))
            dv.append((p0, ab, 1))
            sv.append((p0, ab, 1))
        mat_plans[cname] = (*_gt_to_haps(rseq, mv), 36.0, [])
        pat_plans[cname] = (*_gt_to_haps(rseq, fv), 36.0, [])
        dau_plans[cname] = (*_gt_to_haps(rseq, dv), 36.0, [])
        son_plans[cname] = (*_gt_to_haps(rseq, sv), 36.0, [])

    # chrX: 6 paternal-only (F=1, M=0/0 -> dau 0/1, son 0), 6 maternal-only (F=0, M=0/1 -> dau 0/1, son 1),
    #       4 DE_NOVO sites (F=0 [22,0], M=0/0 [22,0] -> dau 0/1 [15,15], son 1 [0,18])
    x_seq = ref_map["chrX"]
    x_pat_pos = [2_000 + i * 1_400 for i in range(6)]
    x_mat_pos = [11_500 + i * 1_400 for i in range(6)]
    x_dnm_pos = [21_500 + i * 1_600 for i in range(4)]

    xm_v = [(p, x_seq[p].translate(_ALT_TRANS), 1) for p in x_mat_pos]
    xf_v = [(p, x_seq[p].translate(_ALT_TRANS), 2) for p in x_pat_pos]
    xd_v = [(p, x_seq[p].translate(_ALT_TRANS), 1) for p in x_pat_pos + x_mat_pos]
    xs_v = [(p, x_seq[p].translate(_ALT_TRANS), 2) for p in x_mat_pos]

    xm_ctrl = [(p, x_seq[p], x_seq[p].translate(_ALT_TRANS), 22, 0) for p in x_dnm_pos]
    xf_ctrl = [(p, x_seq[p], x_seq[p].translate(_ALT_TRANS), 22, 0) for p in x_dnm_pos]
    xd_ctrl = [(p, x_seq[p], x_seq[p].translate(_ALT_TRANS), 15, 15) for p in x_dnm_pos]
    xs_ctrl = [(p, x_seq[p], x_seq[p].translate(_ALT_TRANS), 0, 18) for p in x_dnm_pos]

    mat_plans["chrX"] = (*_gt_to_haps(x_seq, xm_v), 36.0, xm_ctrl)
    pat_plans["chrX"] = (*_gt_to_haps(x_seq, xf_v), 18.0, xf_ctrl)
    dau_plans["chrX"] = (*_gt_to_haps(x_seq, xd_v), 36.0, xd_ctrl)
    son_plans["chrX"] = (*_gt_to_haps(x_seq, xs_v), 18.0, xs_ctrl)

    # chrY: 6 paternal-inherited (F=1 -> son 1), 4 son DE_NOVO (F=0 [22,0] -> son 1 [0,18]); mother & daughter 0 reads
    y_seq = ref_map["chrY"]
    y_pat_pos = [3_000 + i * 2_500 for i in range(6)]
    y_dnm_pos = [19_500 + i * 2_000 for i in range(4)]
    yf_v = [(p, y_seq[p].translate(_ALT_TRANS), 2) for p in y_pat_pos]
    ys_v = [(p, y_seq[p].translate(_ALT_TRANS), 2) for p in y_pat_pos]
    yf_ctrl = [(p, y_seq[p], y_seq[p].translate(_ALT_TRANS), 22, 0) for p in y_dnm_pos]
    ys_ctrl = [(p, y_seq[p], y_seq[p].translate(_ALT_TRANS), 0, 18) for p in y_dnm_pos]

    pat_plans["chrY"] = (*_gt_to_haps(y_seq, yf_v), 18.0, yf_ctrl)
    son_plans["chrY"] = (*_gt_to_haps(y_seq, ys_v), 18.0, ys_ctrl)

    m_bam = tmp_path / "mat.bam"
    f_bam = tmp_path / "pat.bam"
    d_bam = tmp_path / "daughter.bam"
    s_bam = tmp_path / "son.bam"
    _write_multi_contig_bam(m_bam, contigs, mat_plans, rlen, 1821)
    _write_multi_contig_bam(f_bam, contigs, pat_plans, rlen, 1822)
    _write_multi_contig_bam(d_bam, contigs, dau_plans, rlen, 1823)
    _write_multi_contig_bam(s_bam, contigs, son_plans, rlen, 1824)

    # Verify CopyNumber inferred exact expected ploidies
    assert chiasm.calibrate_channel(str(d_bam), str(fa_path)).ploidy_for("chrX") == 2
    assert chiasm.calibrate_channel(str(s_bam), str(fa_path)).ploidy_for("chrX") == 1
    assert chiasm.calibrate_channel(str(s_bam), str(fa_path)).ploidy_for("chrY") == 1
    assert chiasm.calibrate_channel(str(m_bam), str(fa_path)).ploidy_for("chrX") == 2
    assert chiasm.calibrate_channel(str(m_bam), str(fa_path)).ploidy_for("chrY") == 0
    assert chiasm.calibrate_channel(str(f_bam), str(fa_path)).ploidy_for("chrX") == 1
    assert chiasm.calibrate_channel(str(f_bam), str(fa_path)).ploidy_for("chrY") == 1

    # (a) Female chrX trio (pl_c=2, pl_m=2, pl_p=1)
    dau_vcf = tmp_path / "female_x.vcf.gz"
    res_d = chiasm.call_trio_joint(
        ref_path=str(fa_path),
        proband_bam=str(d_bam),
        maternal_bam=str(m_bam),
        paternal_bam=str(f_bam),
        out_vcf=str(dau_vcf),
        threads=3,
        verbose=False,
    )
    assert res_d.n_mendelian_violation == 0, f"Female chrX unexpected MV={res_d.n_mendelian_violation}"
    dx_recs: dict[int, pysam.VariantRecord] = {}
    with pysam.VariantFile(str(dau_vcf)) as vf:
        for rec in vf:
            _check_pl_gt_zero(rec)
            if rec.chrom == "chrX":
                dx_recs[rec.pos - 1] = rec
    for p in x_pat_pos:
        assert p in dx_recs and dx_recs[p].info["INHERITANCE"] == "PATERNAL"
        assert dx_recs[p].samples["PATERNAL"]["GT"] == (1,)
    for p in x_mat_pos:
        assert p in dx_recs and dx_recs[p].info["INHERITANCE"] == "MATERNAL"
        assert dx_recs[p].samples["PATERNAL"]["GT"] == (0,)
    for p in x_dnm_pos:
        assert p in dx_recs and dx_recs[p].info["INHERITANCE"] == "DE_NOVO"
        assert _gt_dos(dx_recs[p].samples["PROBAND"]["GT"]) == 1
        assert dx_recs[p].samples["PATERNAL"]["GT"] == (0,)
        assert _gt_dos(dx_recs[p].samples["MATERNAL"]["GT"]) == 0

    # (b) Male chrX + chrY trio
    son_vcf = tmp_path / "male_xy.vcf.gz"
    res_s = chiasm.call_trio_joint(
        ref_path=str(fa_path),
        proband_bam=str(s_bam),
        maternal_bam=str(m_bam),
        paternal_bam=str(f_bam),
        out_vcf=str(son_vcf),
        threads=3,
        verbose=False,
    )
    assert res_s.n_mendelian_violation == 0, f"Male chrX/chrY unexpected MV={res_s.n_mendelian_violation}"
    sx_recs: dict[int, pysam.VariantRecord] = {}
    sy_recs: dict[int, pysam.VariantRecord] = {}
    with pysam.VariantFile(str(son_vcf)) as vf:
        for rec in vf:
            _check_pl_gt_zero(rec)
            if rec.chrom == "chrX":
                sx_recs[rec.pos - 1] = rec
            elif rec.chrom == "chrY":
                sy_recs[rec.pos - 1] = rec

    for p in x_mat_pos:
        assert p in sx_recs and sx_recs[p].info["INHERITANCE"] == "MATERNAL"
        assert sx_recs[p].samples["PROBAND"]["GT"] == (1,)
    for p in x_dnm_pos:
        assert p in sx_recs and sx_recs[p].info["INHERITANCE"] == "DE_NOVO"
        assert sx_recs[p].samples["PROBAND"]["GT"] == (1,)
        assert _gt_dos(sx_recs[p].samples["MATERNAL"]["GT"]) == 0
    for p in y_pat_pos:
        assert p in sy_recs and sy_recs[p].info["INHERITANCE"] == "PATERNAL"
        assert sy_recs[p].samples["PROBAND"]["GT"] == (1,)
        assert sy_recs[p].samples["MATERNAL"]["GT"] == (None, None)
    for p in y_dnm_pos:
        assert p in sy_recs and sy_recs[p].info["INHERITANCE"] == "DE_NOVO"
        assert sy_recs[p].samples["PROBAND"]["GT"] == (1,)
        assert sy_recs[p].samples["PATERNAL"]["GT"] == (0,)
        assert sy_recs[p].samples["MATERNAL"]["GT"] == (None, None)


def test_issue18_trio_and_duo_parent_swap_symmetry(tmp_path: Path) -> None:
    """Verify exact maternal <-> paternal swap symmetry for BOTH full-trio and single-parent duo modes,
    including identical variant sets, mirrored genotypes/GQs/PLs/INHERITANCE, 0 duo DE_NOVO, and PL[GT]==0.
    """
    rng = np.random.default_rng(1803)
    L = 120_000
    rlen = 150
    chrom = "chr22"
    ref_seq = _make_ref(rng, L)
    fa_path = tmp_path / "chr22.fa"
    _write_fasta(fa_path, [(chrom, ref_seq)])

    # Controlled edge cases (DNMs, asymmetric dropouts, tie dropouts, REF-dropout traps)
    ctrl_sites: list[_ControlledSite] = []
    ctrl_specs = [
        ((9, 5, None), (18, 0, None), (22, 0, None)),
        ((9, 5, None), (22, 0, None), (18, 0, None)),
        ((10, 10, None), (12, 0, None), (12, 0, None)),
        ((10, 10, None), (8, 0, None), (18, 0, None)),
        ((10, 10, None), (18, 0, None), (8, 0, None)),
        ((30, 0, None), (0, 22, None), (30, 0, None)),
        ((30, 0, None), (30, 0, None), (0, 22, None)),
        ((15, 15, None), (24, 1, None), (30, 0, None)),
    ]
    for idx, (pp, mp, fp) in enumerate(ctrl_specs):
        p0 = 4_000 + idx * 1_500
        rb = ref_seq[p0]
        ab = rb.translate(_ALT_TRANS)
        ctrl_sites.append(_ControlledSite(p0, rb, ab, pp, mp, fp))
    ctrl_pos_set = {cs.pos0 for cs in ctrl_sites}

    pair_keys = [p for p, _ in _POLY_PAIRS]
    pair_probs = np.array([w for _, w in _POLY_PAIRS], dtype=np.float64)
    pair_probs /= pair_probs.sum()
    bg_pos = [p for p in range(2_000, L - 2_000, 750) if all(abs(p - cp) >= 400 for cp in ctrl_pos_set)]
    pair_draws = rng.choice(len(pair_keys), size=len(bg_pos), p=pair_probs)

    pv, av, bv = [], [], []
    for p0, pidx in zip(bg_pos, pair_draws):
        ga, gb = pair_keys[int(pidx)]
        gc = _sample_child_gt(rng, ga, gb)
        ab = ref_seq[p0].translate(_ALT_TRANS)
        if gc > 0:
            pv.append((p0, ab, gc))
        if ga > 0:
            av.append((p0, ab, ga))
        if gb > 0:
            bv.append((p0, ab, gb))

    p_bam = tmp_path / "prob.bam"
    a_bam = tmp_path / "parA.bam"
    b_bam = tmp_path / "parB.bam"
    _write_single_contig_bam(p_bam, chrom, ref_seq, *_gt_to_haps(ref_seq, pv), 20.0, rlen, 1831, ctrl_sites, "prob")
    _write_single_contig_bam(a_bam, chrom, ref_seq, *_gt_to_haps(ref_seq, av), 20.0, rlen, 1832, ctrl_sites, "mat")
    _write_single_contig_bam(b_bam, chrom, ref_seq, *_gt_to_haps(ref_seq, bv), 20.0, rlen, 1833, ctrl_sites, "pat")

    def _swap_inh(inh: str | None) -> str | None:
        if inh == "PATERNAL":
            return "MATERNAL"
        if inh == "MATERNAL":
            return "PATERNAL"
        return inh

    # 1. Full trio swap symmetry: (M=A, P=B) vs (M=B, P=A)
    v_ab = tmp_path / "trio_AB.vcf"
    v_ba = tmp_path / "trio_BA.vcf"
    chiasm.call_trio_joint(str(fa_path), str(p_bam), str(v_ab), maternal_bam=str(a_bam), paternal_bam=str(b_bam), threads=3, verbose=False)
    chiasm.call_trio_joint(str(fa_path), str(p_bam), str(v_ba), maternal_bam=str(b_bam), paternal_bam=str(a_bam), threads=3, verbose=False)

    def _load_trio(vp: Path) -> dict[tuple[str, int, str, tuple[str, ...]], tuple]:
        out = {}
        with pysam.VariantFile(str(vp)) as vf:
            for rec in vf:
                _check_pl_gt_zero(rec)
                sp = rec.samples["PROBAND"]
                sm = rec.samples["MATERNAL"]
                sf = rec.samples["PATERNAL"]
                key = (rec.chrom, rec.pos, rec.ref, tuple(rec.alts or ()))
                out[key] = (
                    rec.info.get("INHERITANCE"),
                    (_gt_dos(sp["GT"]), int(sp["GQ"]), tuple(sp["PL"])),
                    (_gt_dos(sm["GT"]), int(sm["GQ"]), tuple(sm["PL"])),
                    (_gt_dos(sf["GT"]), int(sf["GQ"]), tuple(sf["PL"])),
                )
        return out

    t_ab = _load_trio(v_ab)
    t_ba = _load_trio(v_ba)
    assert len(t_ab) >= 100
    assert set(t_ab.keys()) == set(t_ba.keys()), f"Trio swap key diff: {len(t_ab)} vs {len(t_ba)}"
    for k in t_ab:
        inh1, p1, m1, f1 = t_ab[k]
        inh2, p2, m2, f2 = t_ba[k]
        assert inh2 == _swap_inh(inh1), f"Trio swap INH mismatch at {k}: {inh1} vs {inh2}"
        assert p1 == p2, f"Trio swap PROBAND mismatch at {k}: {p1} vs {p2}"
        assert m1 == f2 and f1 == m2, f"Trio swap parent mismatch at {k}: ({m1}, {f1}) vs ({m2}, {f2})"

    # 2. Duo swap symmetry: maternal-only (M=A) vs paternal-only (P=A)
    v_mat = tmp_path / "duo_mat.vcf"
    v_pat = tmp_path / "duo_pat.vcf"
    res_m = chiasm.call_trio_joint(str(fa_path), str(p_bam), str(v_mat), maternal_bam=str(a_bam), threads=3, verbose=False)
    res_p = chiasm.call_trio_joint(str(fa_path), str(p_bam), str(v_pat), paternal_bam=str(a_bam), threads=3, verbose=False)
    assert res_m.n_denovo == 0 and res_p.n_denovo == 0, f"Duo mode must not emit DE_NOVO: M={res_m.n_denovo}, P={res_p.n_denovo}"

    def _load_duo(vp: Path, par_name: str) -> dict[tuple[str, int, str, tuple[str, ...]], tuple]:
        out = {}
        with pysam.VariantFile(str(vp)) as vf:
            for rec in vf:
                _check_pl_gt_zero(rec)
                sp = rec.samples["PROBAND"]
                spar = rec.samples[par_name]
                key = (rec.chrom, rec.pos, rec.ref, tuple(rec.alts or ()))
                out[key] = (
                    rec.info.get("INHERITANCE"),
                    (_gt_dos(sp["GT"]), int(sp["GQ"]), tuple(sp["PL"])),
                    (_gt_dos(spar["GT"]), int(spar["GQ"]), tuple(spar["PL"])),
                )
        return out

    d_mat = _load_duo(v_mat, "MATERNAL")
    d_pat = _load_duo(v_pat, "PATERNAL")
    assert len(d_mat) >= 80
    assert set(d_mat.keys()) == set(d_pat.keys()), f"Duo swap key diff: {len(d_mat)} vs {len(d_pat)}"
    for k in d_mat:
        inh1, p1, par1 = d_mat[k]
        inh2, p2, par2 = d_pat[k]
        assert inh2 == _swap_inh(inh1), f"Duo swap INH mismatch at {k}: {inh1} vs {inh2}"
        assert p1 == p2, f"Duo swap PROBAND mismatch at {k}: {p1} vs {p2}"
        assert par1 == par2, f"Duo swap parent mismatch at {k}: {par1} vs {par2}"


@dataclass
class _ControlledIndelSite:
    pos0: int
    ref_allele: str
    alt_allele: str
    prob_pile: tuple[int, int]
    mat_pile: tuple[int, int]
    pat_pile: tuple[int, int]


_NON_HP_LEFT = "TGACTAGCATCG"          # 12 bp ending in G
_NON_HP_ANCHOR = "C"                   # anchor at pos0
_NON_HP_RIGHT = "GTACGTCAGTCATGAC"     # 16 bp starting with GTAC (tr_len == 1, no HP)
_NON_HP_INS_ALLELES = {1: ("C", "CA"), 2: ("C", "CAT"), 3: ("C", "CAGT")}
_NON_HP_DEL_ALLELES = {1: ("CG", "C"), 2: ("CGT", "C"), 3: ("CGTA", "C")}


def _stamp_non_hp_context(ref_list: list[str], pos0: int) -> None:
    """Stamp a non-repetitive, non-homopolymer context centered at anchor pos0 (tr_len == 1)."""
    tpl = _NON_HP_LEFT + _NON_HP_ANCHOR + _NON_HP_RIGHT
    start = pos0 - len(_NON_HP_LEFT)
    ref_list[start : start + len(tpl)] = list(tpl)


def _stamp_hp_context(ref_list: list[str], pos0: int, hp_base: str, hp_len: int) -> None:
    """Stamp a pure poly-A/T homopolymer starting at pos0 + 1 with distinct flanking bases."""
    anchor = "C" if hp_base == "A" else "G"
    flank_r = "G" if hp_base == "A" else "C"
    left_pad = "TGCTAGTG" if hp_base == "A" else "CAGCAGAC"
    right_pad = "CGTCAGTC" if hp_base == "A" else "ACTGCATG"
    tpl = left_pad + anchor + (hp_base * hp_len) + flank_r + right_pad
    start = pos0 - len(left_pad)
    ref_list[start : start + len(tpl)] = list(tpl)


def _make_indel_read(
    hap_bytes: bytes,
    st: int,
    rlen: int,
    pos0: int,
    ref_allele: str,
    alt_allele: str,
) -> tuple[str, list[tuple[int, int]]]:
    """Construct exact read sequence and CIGAR for a small INS or DEL anchored at pos0."""
    off = pos0 - st
    lr = len(ref_allele)
    la = len(alt_allele)
    if la > lr:
        ins_len = la - lr
        ins_seq = alt_allele[1:]
        right_m = rlen - (off + 1) - ins_len
        seq = (
            hap_bytes[st : pos0 + 1].decode("ascii")
            + ins_seq
            + hap_bytes[pos0 + 1 : pos0 + 1 + right_m].decode("ascii")
        )
        cigar = [(0, off + 1), (1, ins_len), (0, right_m)]
    else:
        del_len = lr - la
        right_m = rlen - (off + 1)
        seq = (
            hap_bytes[st : pos0 + 1].decode("ascii")
            + hap_bytes[pos0 + 1 + del_len : pos0 + 1 + del_len + right_m].decode("ascii")
        )
        cigar = [(0, off + 1), (2, del_len), (0, right_m)]
    return seq, cigar


def _write_indel_trio_bam(
    bam_path: Path,
    chrom: str,
    ref_seq: str,
    h0: bytes,
    h1: bytes,
    depth: float,
    rlen: int,
    seed: int,
    ctrl_sites: list[_ControlledIndelSite],
    role: str,
    bg_indels: list[tuple[int, str, str, int]],
    bg_hps: list[tuple[int, str, int]],
    err_rate: float = 0.002,
    hp_del_rate: float = 0.08,
    hp_ins_rate: float = 0.06,
) -> None:
    """Write a coordinate-sorted, indexed BAM with background SNPs, background small indels,
    background homopolymer stutter (for Pass-0 cm.indel_err calibration), and exact controlled indel piles.
    """
    rr = np.random.default_rng(seed)
    L = len(ref_seq)
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": chrom, "LN": L}]}

    n_reads = max(20, int(round(L * depth / rlen)))
    starts = np.sort(rr.integers(0, L - rlen - 8, size=n_reads))
    haps = rr.integers(0, 2, size=n_reads, dtype=np.uint8)

    if ctrl_sites:
        ctrl_pos = np.array(sorted(cs.pos0 for cs in ctrl_sites), dtype=np.int64)
        idx = np.searchsorted(ctrl_pos, starts - 15, side="left")
        idx_safe = np.minimum(idx, len(ctrl_pos) - 1)
        ov = (idx < len(ctrl_pos)) & (ctrl_pos[idx_safe] < starts + rlen + 15)
        starts = starts[~ov]
        haps = haps[~ov]

    # Build sorted special-feature table (background indels + background homopolymers; mutually spaced >= 250 bp)
    # Each entry: (pos0, end0, kind, ref_or_base, alt_or_len, dosage)
    specials: list[tuple[int, int, int, str, str | int, int]] = []
    for p0, ra, aa, dos in bg_indels:
        specials.append((p0, p0 + len(ra), 0, ra, aa, dos))
    for p0, hb, hl in bg_hps:
        specials.append((p0, p0 + hl + 1, 1, hb, hl, 0))
    specials.sort(key=lambda x: x[0])
    spec_pos = np.array([s[0] for s in specials], dtype=np.int64) if specials else np.empty(0, dtype=np.int64)

    hi_qual_arr = array.array("B", bytes([37]) * rlen)
    ctrl_recs: list[tuple[int, str, list[tuple[int, int]], int, str]] = []
    for cs in ctrl_sites:
        n_ref, n_alt = cs.prob_pile if role == "prob" else (cs.mat_pile if role == "mat" else cs.pat_pile)
        tot = n_ref + n_alt
        if tot == 0:
            continue
        alt_indices = set(np.linspace(0, tot - 1, num=n_alt, dtype=int).tolist()) if n_alt > 0 else set()
        for k in range(tot):
            if len(alt_indices) >= n_alt:
                break
            alt_indices.add(k)
        alt_s = 0
        ref_s = 0
        for k in range(tot):
            off = int(round(0.28 * rlen + (0.44 * rlen * k) / max(1, tot - 1)))
            st = cs.pos0 - off
            is_alt = k in alt_indices
            if is_alt:
                seq, cig = _make_indel_read(h0, st, rlen, cs.pos0, cs.ref_allele, cs.alt_allele)
                flag = 16 if (alt_s & 1) else 0
                alt_s += 1
            else:
                seq = h0[st : st + rlen].decode("ascii")
                cig = [(0, rlen)]
                flag = 16 if (ref_s & 1) else 0
                ref_s += 1
            ctrl_recs.append((st, seq, cig, flag, f"ci_{cs.pos0}_{k}"))
    ctrl_recs.sort(key=lambda x: x[0])

    cigar_full = [(0, rlen)]
    n_bg = len(starts)
    bg_flags = np.where(rr.random(n_bg) < 0.5, 0, 16)
    hi_errs = rr.binomial(rlen, err_rate, size=n_bg) if err_rate > 0 else np.zeros(n_bg, dtype=np.int64)
    hp_u = rr.random(n_bg)

    if len(spec_pos) > 0:
        s_idx = np.searchsorted(spec_pos, starts - 12, side="left")
    else:
        s_idx = np.zeros(n_bg, dtype=np.int64)
    n_spec = len(specials)

    ci = 0
    n_ctrl = len(ctrl_recs)
    with pysam.AlignmentFile(str(bam_path), "wb", header=hdr) as out:
        for i in range(n_bg):
            st = int(starts[i])
            while ci < n_ctrl and ctrl_recs[ci][0] <= st:
                cst, cseq, ccig, cflag, cqn = ctrl_recs[ci]
                a = pysam.AlignedSegment()
                a.query_name = cqn
                a.reference_id = 0
                a.reference_start = cst
                a.query_sequence = cseq
                a.query_qualities = hi_qual_arr
                a.cigartuples = ccig
                a.flag = cflag
                a.mapping_quality = 60
                out.write(a)
                ci += 1

            hap_b = h0 if haps[i] == 0 else h1
            si = int(s_idx[i])
            cig = cigar_full
            seq_str: str | None = None
            skip_read = False

            if si < n_spec:
                sp0, sp_end, skind, s_a, s_b, s_dos = specials[si]
                if sp0 < st + rlen + 12 and sp_end > st - 12:
                    if st + 14 > sp0 or sp_end > st + rlen - 14:
                        # Avoid partial edge truncation across a background indel or homopolymer
                        skip_read = True
                    elif skind == 0:
                        if s_dos == 2 or (s_dos == 1 and haps[i] == 1):
                            seq_str, cig = _make_indel_read(hap_b, st, rlen, sp0, s_a, str(s_b))
                    else:
                        u = float(hp_u[i])
                        anc = ref_seq[sp0]
                        if u < hp_del_rate:
                            seq_str, cig = _make_indel_read(hap_b, st, rlen, sp0, anc + s_a, anc)
                        elif u < hp_del_rate + hp_ins_rate:
                            seq_str, cig = _make_indel_read(hap_b, st, rlen, sp0, anc, anc + s_a)

            if skip_read:
                continue

            if seq_str is None:
                seq_b = bytearray(hap_b[st : st + rlen])
                ne_hi = int(hi_errs[i])
                if ne_hi > 0:
                    ep = rr.integers(0, rlen, size=ne_hi)
                    ch = rr.integers(0, 3, size=ne_hi)
                    for k_e in range(ne_hi):
                        idx_e = int(ep[k_e])
                        opts = _SUB_CHOICES.get(seq_b[idx_e])
                        if opts is not None:
                            seq_b[idx_e] = opts[int(ch[k_e])]
                seq_str = seq_b.decode("ascii")

            a = pysam.AlignedSegment()
            a.query_name = f"ri_{i}"
            a.reference_id = 0
            a.reference_start = st
            a.query_sequence = seq_str
            a.query_qualities = hi_qual_arr
            a.cigartuples = cig
            a.flag = int(bg_flags[i])
            a.mapping_quality = 60
            out.write(a)

        while ci < n_ctrl:
            cst, cseq, ccig, cflag, cqn = ctrl_recs[ci]
            a = pysam.AlignedSegment()
            a.query_name = cqn
            a.reference_id = 0
            a.reference_start = cst
            a.query_sequence = cseq
            a.query_qualities = hi_qual_arr
            a.cigartuples = ccig
            a.flag = cflag
            a.mapping_quality = 60
            out.write(a)
            ci += 1

    pysam.index(str(bam_path))


def test_issue18_indel_denovo_dropout_and_stutter(tmp_path: Path) -> None:
    """End-to-end INDEL regression test on a realistic ~380 kb polymorphic background (~420 SNPs +
    ~80 small indels + 90 background 8-10 bp poly-A/T homopolymers with Pass-0 stutter) covering:
    (1) True de novo 1-3 bp INS and DEL at ~20-24x and ~35x (parent AD_alt == 0),
    (2) True inherited small indels with low-depth parental allelic dropout (DP 4..10, AD_alt == 0),
    (3) Polymorphic indel REF-dropout MV guard (0/0 x 0/1 -> 0/0 with carrier AD=(0, 22)), and
    (4) Child homopolymer stutter (8-10 bp poly-A/T, 1 bp DEL/INS at 2/18-3/18) & low-VAF artifacts.
    """
    rng = np.random.default_rng(1804)
    L = 380_000
    rlen = 150
    chrom = "chr20"
    ref_list = list(_make_ref(rng, L))

    ctrl_sites: list[_ControlledIndelSite] = []
    dnm_sites: dict[str, tuple[int, str, str]] = {}
    dropout_sites: list[tuple[str, int, str, str, str, int]] = []
    ref_dropout_sites: list[tuple[str, int, str, str]] = []
    artifact_sites: list[tuple[str, int, str, str]] = []

    cursor = 4_000

    # 1. True de novo small indels (1-3 bp INS and DEL) at ~20-24x and ~35x
    dnm_specs = [
        # ~20-24x tier (parent AD_alt=0)
        ("dnm_22x_ins1", "INS", 1, (11, 11), (22, 0), (22, 0)),
        ("dnm_22x_ins2", "INS", 2, (12, 10), (24, 0), (20, 0)),
        ("dnm_22x_ins3", "INS", 3, (11, 11), (20, 0), (24, 0)),
        ("dnm_22x_del1", "DEL", 1, (11, 11), (22, 0), (22, 0)),
        ("dnm_22x_del2", "DEL", 2, (12, 10), (24, 0), (20, 0)),
        ("dnm_22x_del3", "DEL", 3, (11, 11), (20, 0), (24, 0)),
        # ~35x tier (parent AD_alt=0)
        ("dnm_35x_ins1", "INS", 1, (18, 17), (35, 0), (35, 0)),
        ("dnm_35x_ins2", "INS", 2, (18, 17), (35, 0), (35, 0)),
        ("dnm_35x_ins3", "INS", 3, (18, 17), (35, 0), (35, 0)),
        ("dnm_35x_del1", "DEL", 1, (18, 17), (35, 0), (35, 0)),
        ("dnm_35x_del2", "DEL", 2, (18, 17), (35, 0), (35, 0)),
        ("dnm_35x_del3", "DEL", 3, (18, 17), (35, 0), (35, 0)),
    ]
    for name, kind, ilen, pp, mp, fp in dnm_specs:
        _stamp_non_hp_context(ref_list, cursor)
        ra, aa = _NON_HP_INS_ALLELES[ilen] if kind == "INS" else _NON_HP_DEL_ALLELES[ilen]
        ctrl_sites.append(_ControlledIndelSite(cursor, ra, aa, pp, mp, fp))
        dnm_sites[name] = (cursor, ra, aa)
        cursor += 1_500

    # 2. True inherited small indels with low-depth parental allelic dropout (DP=4..10, AD_alt=0)
    dropout_specs = [
        (4, "PATERNAL", "INS", 1),
        (4, "MATERNAL", "DEL", 2),
        (6, "PATERNAL", "DEL", 2),
        (6, "MATERNAL", "INS", 3),
        (8, "PATERNAL", "INS", 3),
        (8, "MATERNAL", "DEL", 1),
        (10, "PATERNAL", "DEL", 1),
        (10, "MATERNAL", "INS", 2),
    ]
    for dp, exp_inh, kind, ilen in dropout_specs:
        _stamp_non_hp_context(ref_list, cursor)
        ra, aa = _NON_HP_INS_ALLELES[ilen] if kind == "INS" else _NON_HP_DEL_ALLELES[ilen]
        if exp_inh == "PATERNAL":
            ctrl_sites.append(_ControlledIndelSite(cursor, ra, aa, (11, 11), (24, 0), (dp, 0)))
        else:
            ctrl_sites.append(_ControlledIndelSite(cursor, ra, aa, (11, 11), (dp, 0), (24, 0)))
        dropout_sites.append((f"{exp_inh.lower()}_dp{dp}_{kind.lower()}{ilen}", cursor, ra, aa, exp_inh, dp))
        cursor += 1_500

    # 3. Polymorphic indel REF-dropout MV guard (0/0 x 0/1 -> 0/0 with carrier AD=(0, 22))
    ref_drop_specs = [
        ("refdrop_pat_del1", True, "DEL", 1),
        ("refdrop_mat_ins2", False, "INS", 2),
        ("refdrop_pat_ins3", True, "INS", 3),
        ("refdrop_mat_del2", False, "DEL", 2),
    ]
    for label, is_pat_carrier, kind, ilen in ref_drop_specs:
        _stamp_non_hp_context(ref_list, cursor)
        ra, aa = _NON_HP_INS_ALLELES[ilen] if kind == "INS" else _NON_HP_DEL_ALLELES[ilen]
        if is_pat_carrier:
            ctrl_sites.append(_ControlledIndelSite(cursor, ra, aa, (30, 0), (30, 0), (0, 22)))
        else:
            ctrl_sites.append(_ControlledIndelSite(cursor, ra, aa, (30, 0), (0, 22), (30, 0)))
        ref_dropout_sites.append((label, cursor, ra, aa))
        cursor += 1_500

    # 4. Child homopolymer stutter (8-10 bp poly-A/T at 2/18-3/18) and low-VAF non-HP indel artifacts
    hp_art_specs = [
        ("hp8_polyA_del_2_18", "A", 8, "DEL", (16, 2)),
        ("hp8_polyT_ins_3_18", "T", 8, "INS", (15, 3)),
        ("hp9_polyA_del_3_18", "A", 9, "DEL", (15, 3)),
        ("hp9_polyT_ins_2_18", "T", 9, "INS", (16, 2)),
        ("hp10_polyA_del_3_18", "A", 10, "DEL", (15, 3)),
        ("hp10_polyT_ins_3_18", "T", 10, "INS", (15, 3)),
    ]
    for label, hb, hl, kind, prob_pile in hp_art_specs:
        _stamp_hp_context(ref_list, cursor, hb, hl)
        anc = "C" if hb == "A" else "G"
        ra, aa = (anc + hb, anc) if kind == "DEL" else (anc, anc + hb)
        ctrl_sites.append(_ControlledIndelSite(cursor, ra, aa, prob_pile, (22, 0), (22, 0)))
        artifact_sites.append((label, cursor, ra, aa))
        cursor += 1_500

    for label, kind, prob_pile in [
        ("nonhp_del1_2_18", "DEL", (16, 2)),
        ("nonhp_ins1_3_18", "INS", (15, 3)),
    ]:
        _stamp_non_hp_context(ref_list, cursor)
        ra, aa = _NON_HP_DEL_ALLELES[1] if kind == "DEL" else _NON_HP_INS_ALLELES[1]
        ctrl_sites.append(_ControlledIndelSite(cursor, ra, aa, prob_pile, (22, 0), (22, 0)))
        artifact_sites.append((label, cursor, ra, aa))
        cursor += 1_500

    ctrl_pos_set = {cs.pos0 for cs in ctrl_sites}

    # Plant 90 background 8-10 bp poly-A/T homopolymers across the contig for Pass-0 cm.indel_err calibration
    bg_hp_candidates = [
        p for p in range(2_400, L - 2_400, 3_600) if all(abs(p - cp) >= 400 for cp in ctrl_pos_set)
    ]
    bg_hps: list[tuple[int, str, int]] = []
    for idx_h, p0 in enumerate(bg_hp_candidates[:90]):
        hl = 8 + (idx_h % 3)  # 30 each of length 8, 9, 10
        hb = "A" if (idx_h % 2 == 0) else "T"
        _stamp_hp_context(ref_list, p0, hb, hl)
        bg_hps.append((p0, hb, hl))
    bg_hp_set = {p for p, _, _ in bg_hps}

    # Place ~80 realistic polymorphic background small indels (1-3 bp INS/DEL) well clear of ctrl & HPs
    bg_indel_positions = [
        p
        for p in range(3_200, L - 3_200, 4_000)
        if all(abs(p - cp) >= 400 for cp in ctrl_pos_set) and all(abs(p - hp) >= 350 for hp in bg_hp_set)
    ]
    pair_keys = [p for p, _ in _POLY_PAIRS]
    pair_probs = np.array([w for _, w in _POLY_PAIRS], dtype=np.float64)
    pair_probs /= pair_probs.sum()

    prob_bg_indels: list[tuple[int, str, str, int]] = []
    mat_bg_indels: list[tuple[int, str, str, int]] = []
    pat_bg_indels: list[tuple[int, str, str, int]] = []
    indel_pair_draws = rng.choice(len(pair_keys), size=len(bg_indel_positions), p=pair_probs)
    for idx_i, (p0, pidx) in enumerate(zip(bg_indel_positions, indel_pair_draws)):
        _stamp_non_hp_context(ref_list, p0)
        ilen = 1 + (idx_i % 3)
        ra, aa = _NON_HP_INS_ALLELES[ilen] if (idx_i % 2 == 0) else _NON_HP_DEL_ALLELES[ilen]
        gm, gp = pair_keys[int(pidx)]
        gc = _sample_child_gt(rng, gm, gp)
        prob_bg_indels.append((p0, ra, aa, gc))
        mat_bg_indels.append((p0, ra, aa, gm))
        pat_bg_indels.append((p0, ra, aa, gp))
    bg_indel_set = set(bg_indel_positions)

    ref_seq = "".join(ref_list)
    fa_path = tmp_path / "chr20_indel.fa"
    _write_fasta(fa_path, [(chrom, ref_seq)])

    # Place ~420 polymorphic background SNPs clear of ctrl sites, background indels, and homopolymers
    bg_snp_positions = [
        p
        for p in range(2_000, L - 2_000, 720)
        if all(abs(p - cp) >= 400 for cp in ctrl_pos_set)
        and all(abs(p - ip) >= 250 for ip in bg_indel_set)
        and all(abs(p - hp) >= 250 for hp in bg_hp_set)
    ]
    assert 400 <= len(bg_snp_positions) + len(bg_indel_positions) <= 650

    prob_snps: list[tuple[int, str, int]] = []
    mat_snps: list[tuple[int, str, int]] = []
    pat_snps: list[tuple[int, str, int]] = []
    snp_pair_draws = rng.choice(len(pair_keys), size=len(bg_snp_positions), p=pair_probs)
    for p0, pidx in zip(bg_snp_positions, snp_pair_draws):
        gm, gp = pair_keys[int(pidx)]
        gc = _sample_child_gt(rng, gm, gp)
        ab = ref_seq[p0].translate(_ALT_TRANS)
        if gc > 0:
            prob_snps.append((p0, ab, gc))
        if gm > 0:
            mat_snps.append((p0, ab, gm))
        if gp > 0:
            pat_snps.append((p0, ab, gp))

    p_bam = tmp_path / "prob_indel.bam"
    m_bam = tmp_path / "mat_indel.bam"
    f_bam = tmp_path / "pat_indel.bam"
    _write_indel_trio_bam(
        p_bam, chrom, ref_seq, *_gt_to_haps(ref_seq, prob_snps), 22.0, rlen, 1841,
        ctrl_sites, "prob", prob_bg_indels, bg_hps,
    )
    _write_indel_trio_bam(
        m_bam, chrom, ref_seq, *_gt_to_haps(ref_seq, mat_snps), 22.0, rlen, 1842,
        ctrl_sites, "mat", mat_bg_indels, bg_hps,
    )
    _write_indel_trio_bam(
        f_bam, chrom, ref_seq, *_gt_to_haps(ref_seq, pat_snps), 22.0, rlen, 1843,
        ctrl_sites, "pat", pat_bg_indels, bg_hps,
    )

    # Confirm Pass-0 empirically calibrates elevated homopolymer stutter error vs non-HP indel error
    cm_prob = chiasm.calibrate_channel(str(p_bam), str(fa_path))
    for hl in (8, 9, 10):
        for strand in (0, 1):
            for sign in (-1, +1):
                hp_e = cm_prob.indel_err(strand, hl, sign, True)
                nonhp_e = cm_prob.indel_err(strand, 1, sign, False)
                assert hp_e > 5.0 * nonhp_e, (
                    f"Pass-0 did not calibrate elevated HP error (hp={hl}, s={strand}, sign={sign}): "
                    f"hp={hp_e:.4f} vs non-hp={nonhp_e:.4f}"
                )

    out_vcf = tmp_path / "trio_indel.vcf.gz"
    res = chiasm.call_trio_joint(
        ref_path=str(fa_path),
        proband_bam=str(p_bam),
        maternal_bam=str(m_bam),
        paternal_bam=str(f_bam),
        out_vcf=str(out_vcf),
        threads=3,
        verbose=False,
    )
    assert res.n_mendelian_violation == 0, f"Unexpected Mendelian violations: {res.n_mendelian_violation}"
    assert res.n_indel >= 50, f"Expected realistic polymorphic + controlled INDEL callset, got n_indel={res.n_indel}"

    recs_by_key: dict[tuple[int, str, str], pysam.VariantRecord] = {}
    recs_by_pos0: dict[int, list[pysam.VariantRecord]] = {}
    all_dnms: list[tuple[int, str, tuple[str, ...]]] = []
    with pysam.VariantFile(str(out_vcf)) as vf:
        for rec in vf:
            _check_pl_gt_zero(rec)
            assert list(rec.filter.keys()) in (["PASS"], []), f"Unexpected filter at {rec.pos}: {list(rec.filter.keys())}"
            assert rec.info.get("INHERITANCE") != "MENDELIAN_VIOLATION"
            p0 = rec.pos - 1
            recs_by_pos0.setdefault(p0, []).append(rec)
            for alt in rec.alts or ():
                recs_by_key[(p0, rec.ref, alt)] = rec
            if rec.info.get("INHERITANCE") == "DE_NOVO":
                all_dnms.append((p0, rec.ref, tuple(rec.alts or ())))

    # 1. All 12 true de novo 1-3 bp INS/DEL sites (~20-24x and ~35x)
    for name, (p0, ra, aa) in dnm_sites.items():
        r = recs_by_key.get((p0, ra, aa))
        assert r is not None, f"Missing true de novo indel {name} ({ra}->{aa}) at pos0={p0}"
        assert list(r.filter.keys()) == ["PASS"], f"{name}: expected PASS, got {list(r.filter.keys())}"
        assert r.info["VT"] == "INDEL", f"{name}: expected VT=INDEL, got {r.info['VT']}"
        assert r.info["INHERITANCE"] == "DE_NOVO", f"{name}: expected DE_NOVO, got {r.info['INHERITANCE']}"
        assert r.samples["PROBAND"]["GT"] == (0, 1), f"{name}: PROBAND GT={r.samples['PROBAND']['GT']}"
        assert r.samples["PATERNAL"]["GT"] == (0, 0), f"{name}: PATERNAL GT={r.samples['PATERNAL']['GT']}"
        assert r.samples["MATERNAL"]["GT"] == (0, 0), f"{name}: MATERNAL GT={r.samples['MATERNAL']['GT']}"
        assert r.samples["PATERNAL"]["AD"][1] == 0 and r.samples["MATERNAL"]["AD"][1] == 0

    # Zero false DE_NOVO anywhere across the entire contig (dropouts, artifacts, background HPs, background variants)
    expected_dnm_pos = {p0 for p0, _, _ in dnm_sites.values()}
    false_dnms = [d for d in all_dnms if d[0] not in expected_dnm_pos]
    assert len(false_dnms) == 0, f"Unexpected false DE_NOVO calls: {false_dnms}"
    assert res.n_denovo == len(dnm_sites)

    # 2. Low-depth parental allelic dropout (DP=4..10, AD_alt=0): correct parent, monotonic GQ, 0 DE_NOVO, 0 MV
    pat_drop_gqs: list[int] = []
    mat_drop_gqs: list[int] = []
    for label, p0, ra, aa, exp_inh, dp in dropout_sites:
        r = recs_by_key.get((p0, ra, aa))
        assert r is not None, f"Missing parental dropout indel {label} ({ra}->{aa}) at pos0={p0}"
        assert r.info["INHERITANCE"] == exp_inh, f"{label}: expected {exp_inh}, got {r.info['INHERITANCE']}"
        assert _gt_dos(r.samples["PROBAND"]["GT"]) == 1, f"{label}: PROBAND GT={r.samples['PROBAND']['GT']}"
        carrier = r.samples[exp_inh]
        assert carrier["AD"][1] == 0 and carrier["DP"] == dp, f"{label}: carrier sample={dict(carrier)}"
        if exp_inh == "PATERNAL":
            pat_drop_gqs.append(int(carrier["GQ"]))
        else:
            mat_drop_gqs.append(int(carrier["GQ"]))
    assert pat_drop_gqs == sorted(pat_drop_gqs, reverse=True) and pat_drop_gqs[0] > pat_drop_gqs[-1], (
        f"Non-descending paternal dropout GQs: {pat_drop_gqs}"
    )
    assert mat_drop_gqs == sorted(mat_drop_gqs, reverse=True) and mat_drop_gqs[0] > mat_drop_gqs[-1], (
        f"Non-descending maternal dropout GQs: {mat_drop_gqs}"
    )

    # 3. Polymorphic indel REF-dropout MV guard (0/0 x 0/1 -> 0/0 with carrier AD=(0, 22))
    for label, p0, ra, aa in ref_dropout_sites:
        r = recs_by_key.get((p0, ra, aa))
        assert r is not None, f"Missing REF-dropout MV guard indel {label} ({ra}->{aa}) at pos0={p0}"
        assert r.info["INHERITANCE"] == "UNTRANSMITTED", f"{label}: expected UNTRANSMITTED, got {r.info['INHERITANCE']}"
        assert _gt_dos(r.samples["PROBAND"]["GT"]) == 0, f"{label}: PROBAND GT={r.samples['PROBAND']['GT']}"

    # 4. Child homopolymer stutter (8-10 bp poly-A/T, 2/18-3/18) and low-VAF indel artifacts
    for label, p0, ra, aa in artifact_sites:
        nearby = [rec for pos in range(p0 - 2, p0 + 3) for rec in recs_by_pos0.get(pos, ())]
        for r in nearby:
            inh = r.info.get("INHERITANCE")
            assert inh not in ("DE_NOVO", "MENDELIAN_VIOLATION"), (
                f"Child artifact {label} at pos0={p0} leaked as {inh} (PROBAND={dict(r.samples['PROBAND'])})"
            )
            assert _gt_dos(r.samples["PROBAND"]["GT"]) == 0, (
                f"Child artifact {label} called non-ref in proband: {dict(r.samples['PROBAND'])}"
            )


def _write_paired_sv_and_hp_bam(
    bam_path: Path,
    chrom: str,
    ref_seq: str,
    snps: list[tuple[int, str, int]],
    sv_dels: list[tuple[int, int, int]],
    right_hp_dels: list[tuple[int, int, int]],
    seed: int,
    rlen: int = 150,
    step: int = 11,
) -> None:
    """Write a coordinate-sorted, indexed paired-end short-read BAM containing:
    - polymorphic SNPs,
    - paired-end/split-read >=50 bp SV deletions (aligned with flank soft-clips and discordant TLEN), and
    - 16 bp homopolymer 1 bp DELs explicitly aligned at the RIGHT end of the homopolymer tract.
    """
    rr = np.random.default_rng(seed)
    L = len(ref_seq)
    hdr = pysam.AlignmentHeader.from_references([chrom], [L])
    qual_arr = array.array("B", bytes([37]) * rlen)

    # Build per-haplotype SNP-decorated base sequences
    hap_ref = [list(ref_seq), list(ref_seq)]
    for pos0, alt_b, dos in snps:
        if dos == 2:
            hap_ref[0][pos0] = alt_b
            hap_ref[1][pos0] = alt_b
        elif dos == 1:
            hap_ref[1][pos0] = alt_b
    hap_strs = ["".join(hap_ref[0]), "".join(hap_ref[1])]

    records: list[tuple[int, pysam.AlignedSegment]] = []
    for side in (0, 1):
        base_seq = hap_strs[side]
        active_svs = sorted((p0, dlen) for p0, dlen, dos in sv_dels if dos == 2 or (dos == 1 and side == 1))
        active_hps = [(p0, hlen) for p0, hlen, dos in right_hp_dels if dos == 2 or (dos == 1 and side == 1)]

        old = 0
        hap_seq_parts: list[str] = []
        blocks: list[tuple[int, int, int]] = []  # (hap_lo, hap_hi, ref_lo)
        cur_h = 0
        for p0, dlen in active_svs:
            cut = p0 + 1  # delete ref[p0+1 : p0+1+dlen]
            seg = base_seq[old:cut]
            hap_seq_parts.append(seg)
            blocks.append((cur_h, cur_h + len(seg), old))
            cur_h += len(seg)
            old = cut + dlen
        tail = base_seq[old:]
        hap_seq_parts.append(tail)
        blocks.append((cur_h, cur_h + len(tail), old))
        hap_seq = "".join(hap_seq_parts)
        h_len = len(hap_seq)

        def _align_end(h_start: int) -> tuple[int, int, str, list[tuple[int, int]], int]:
            seq = hap_seq[h_start : h_start + rlen]
            spans: list[tuple[int, int, int]] = []
            for a, b, r_off in blocks:
                lo = max(a, h_start)
                hi = min(b, h_start + rlen)
                if hi > lo:
                    spans.append((hi - lo, lo - h_start, r_off + (lo - a)))
            w, left_clip, r_pos = max(spans)
            right_clip = rlen - left_clip - w
            # If this read spans an active right-aligned 16 bp homopolymer 1 bp DEL cleanly, shift 1D to pos0 + hlen
            if left_clip == 0 and right_clip == 0:
                for hp_p0, hp_len in active_hps:
                    del_at = hp_p0 + hp_len  # rightmost base of the homopolymer tract!
                    if r_pos + 12 <= hp_p0 and del_at + 12 <= r_pos + rlen:
                        left_m = del_at - r_pos
                        right_m = rlen - left_m
                        seq_d = base_seq[r_pos:del_at] + base_seq[del_at + 1 : del_at + 1 + right_m]
                        cig_d = [(0, left_m), (2, 1), (0, right_m)]
                        return r_pos, rlen + 1, seq_d, cig_d, 1
            cigar = [(op, n) for op, n in ((4, left_clip), (0, w), (4, right_clip)) if n > 0]
            nm = sum(1 for ca, cb in zip(ref_seq[r_pos : r_pos + w], seq[left_clip : left_clip + w]) if ca != cb)
            return r_pos, w, seq, cigar, nm

        pair_idx = 0
        for h_st in range(side * 5 + 20, h_len - 460, step):
            width = int(rr.integers(320, 440))
            left = _align_end(h_st)
            right = _align_end(h_st + width - rlen)
            if left[0] > right[0]:
                left, right = right, left
            tlen = right[0] + right[1] - left[0]
            qname = f"p_{seed}_{side}_{pair_idx}"
            pair_idx += 1
            for is_rev, (item, mate) in enumerate(((left, right), (right, left))):
                r_pos, _, seq, cigar, nm = item
                a = pysam.AlignedSegment(hdr)
                a.query_name = qname
                a.query_sequence = seq
                a.query_qualities = qual_arr
                a.reference_id = 0
                a.next_reference_id = 0
                a.reference_start = r_pos
                a.next_reference_start = mate[0]
                a.flag = 147 if is_rev else 99
                a.mapping_quality = 60
                a.template_length = -tlen if is_rev else tlen
                a.cigartuples = cigar
                a.set_tag("NM", nm)
                records.append((r_pos, a))

    records.sort(key=lambda x: x[0])
    with pysam.AlignmentFile(str(bam_path), "wb", header=hdr) as out:
        for _, rec in records:
            out.write(rec)
    pysam.index(str(bam_path))


def test_issue18_short_read_sv_and_long_hp_indel(tmp_path: Path) -> None:
    """End-to-end regression test for:
    (1) Short-read paired-end/split-read SV retention (paternal 200 bp DEL, maternal 180 bp DEL,
        untransmitted paternal 220 bp DEL) under genome-wide P_gw with exact maternal <-> paternal
        swap symmetry and PL[GT] == 0, and
    (2) Long (16 bp) poly-A/T homopolymer inherited 1 bp DELs whose reads align the 1D at the
        rightmost base of the tract (pos0 + 16, outside fixed pad=12).
    """
    rng = np.random.default_rng(1805)
    L = 80_000
    chrom = "chr21"
    ref_list = list(_make_ref(rng, L))

    # Plant two 16 bp homopolymers (poly-A paternal, poly-T maternal) with clean non-repeat flanks
    hp16_pat_pos = 10_000
    hp16_mat_pos = 28_000
    _stamp_hp_context(ref_list, hp16_pat_pos, "A", 16)
    _stamp_hp_context(ref_list, hp16_mat_pos, "T", 16)

    # Plant three >=50 bp SV deletions with clean non-repetitive breakpoint flanks
    sv_pat_pos = 18_000      # 200 bp DEL: father 0/1, mother 0/0, proband 0/1 -> PATERNAL
    sv_mat_pos = 38_000      # 180 bp DEL: mother 0/1, father 0/0, proband 0/1 -> MATERNAL
    sv_untrans_pos = 58_000  # 220 bp DEL: father 0/1, mother 0/0, proband 0/0 -> UNTRANSMITTED
    for p0 in (sv_pat_pos, sv_mat_pos, sv_untrans_pos):
        _stamp_non_hp_context(ref_list, p0)

    ref_seq = "".join(ref_list)
    fa_path = tmp_path / "chr21_sv_hp.fa"
    _write_fasta(fa_path, [(chrom, ref_seq)])

    reserved = [hp16_pat_pos, hp16_mat_pos, sv_pat_pos, sv_mat_pos, sv_untrans_pos]
    bg_snp_pos = [p for p in range(2_000, L - 2_000, 800) if all(abs(p - r) >= 700 for r in reserved)]
    pair_keys = [p for p, _ in _POLY_PAIRS]
    pair_probs = np.array([w for _, w in _POLY_PAIRS], dtype=np.float64)
    pair_probs /= pair_probs.sum()
    draws = rng.choice(len(pair_keys), size=len(bg_snp_pos), p=pair_probs)

    prob_snps: list[tuple[int, str, int]] = []
    mat_snps: list[tuple[int, str, int]] = []
    pat_snps: list[tuple[int, str, int]] = []
    for p0, pidx in zip(bg_snp_pos, draws):
        gm, gp = pair_keys[int(pidx)]
        gc = _sample_child_gt(rng, gm, gp)
        ab = ref_seq[p0].translate(_ALT_TRANS)
        if gc > 0:
            prob_snps.append((p0, ab, gc))
        if gm > 0:
            mat_snps.append((p0, ab, gm))
        if gp > 0:
            pat_snps.append((p0, ab, gp))

    prob_svs = [(sv_pat_pos, 200, 1), (sv_mat_pos, 180, 1), (sv_untrans_pos, 220, 0)]
    mat_svs = [(sv_pat_pos, 200, 0), (sv_mat_pos, 180, 1), (sv_untrans_pos, 220, 0)]
    pat_svs = [(sv_pat_pos, 200, 1), (sv_mat_pos, 180, 0), (sv_untrans_pos, 220, 1)]

    prob_hps = [(hp16_pat_pos, 16, 1), (hp16_mat_pos, 16, 1)]
    mat_hps = [(hp16_pat_pos, 16, 0), (hp16_mat_pos, 16, 1)]
    pat_hps = [(hp16_pat_pos, 16, 1), (hp16_mat_pos, 16, 0)]

    p_bam = tmp_path / "prob_sv.bam"
    m_bam = tmp_path / "mat_sv.bam"
    f_bam = tmp_path / "pat_sv.bam"
    _write_paired_sv_and_hp_bam(p_bam, chrom, ref_seq, prob_snps, prob_svs, prob_hps, seed=1851)
    _write_paired_sv_and_hp_bam(m_bam, chrom, ref_seq, mat_snps, mat_svs, mat_hps, seed=1852)
    _write_paired_sv_and_hp_bam(f_bam, chrom, ref_seq, pat_snps, pat_svs, pat_hps, seed=1853)

    v_mf = tmp_path / "trio_sv_MF.vcf.gz"
    v_fm = tmp_path / "trio_sv_FM.vcf.gz"
    res_mf = chiasm.call_trio_joint(
        ref_path=str(fa_path), proband_bam=str(p_bam),
        maternal_bam=str(m_bam), paternal_bam=str(f_bam),
        out_vcf=str(v_mf), threads=3, verbose=False,
    )
    res_fm = chiasm.call_trio_joint(
        ref_path=str(fa_path), proband_bam=str(p_bam),
        maternal_bam=str(f_bam), paternal_bam=str(m_bam),
        out_vcf=str(v_fm), threads=3, verbose=False,
    )
    assert res_mf.n_mendelian_violation == 0, f"Unexpected MV (MF): {res_mf.n_mendelian_violation}"
    assert res_fm.n_mendelian_violation == 0, f"Unexpected MV (FM): {res_fm.n_mendelian_violation}"
    assert res_mf.n_sv >= 3, f"Expected >=3 short-read SVs retained, got {res_mf.n_sv}"

    def _load_full(vp: Path) -> tuple[list[pysam.VariantRecord], dict[tuple, tuple]]:
        recs: list[pysam.VariantRecord] = []
        table: dict[tuple, tuple] = {}
        with pysam.VariantFile(str(vp)) as vf:
            for rec in vf:
                _check_pl_gt_zero(rec)
                assert list(rec.filter.keys()) == ["PASS"]
                recs.append(rec)
                sp, sm, sf = rec.samples["PROBAND"], rec.samples["MATERNAL"], rec.samples["PATERNAL"]
                key = (rec.chrom, rec.pos, rec.ref, tuple(rec.alts or ()), rec.info.get("VT"))
                table[key] = (
                    rec.info.get("INHERITANCE"),
                    (_gt_dos(sp["GT"]), int(sp["GQ"]), tuple(sp["PL"])),
                    (_gt_dos(sm["GT"]), int(sm["GQ"]), tuple(sm["PL"])),
                    (_gt_dos(sf["GT"]), int(sf["GQ"]), tuple(sf["PL"])),
                )
        return recs, table

    recs_mf, tab_mf = _load_full(v_mf)
    _, tab_fm = _load_full(v_fm)

    # 1. Verify all 3 short-read paired-end SV deletions retained with exact Mendelian inheritance
    sv_recs = [r for r in recs_mf if r.info.get("VT") == "SV"]
    for label, exp_pos0, exp_len, exp_inh, exp_c, exp_m, exp_f in [
        ("pat_200bp_del", sv_pat_pos, -200, "PATERNAL", 1, 0, 1),
        ("mat_180bp_del", sv_mat_pos, -180, "MATERNAL", 1, 1, 0),
        ("untrans_pat_220bp_del", sv_untrans_pos, -220, "UNTRANSMITTED", 0, 0, 1),
    ]:
        hits = [r for r in sv_recs if abs((r.pos - 1) - exp_pos0) <= 50 and abs(int(r.info["SVLEN"]) - exp_len) <= 15]
        assert len(hits) == 1, f"Missing/duplicate short-read SV {label} near {exp_pos0}; sv_recs={[(r.pos-1, r.info.get('SVLEN'), r.info.get('INHERITANCE')) for r in sv_recs]}"
        r = hits[0]
        assert r.info["INHERITANCE"] == exp_inh, f"{label}: expected {exp_inh}, got {r.info['INHERITANCE']}"
        assert _gt_dos(r.samples["PROBAND"]["GT"]) == exp_c, f"{label}: PROBAND={dict(r.samples['PROBAND'])}"
        assert _gt_dos(r.samples["MATERNAL"]["GT"]) == exp_m, f"{label}: MATERNAL={dict(r.samples['MATERNAL'])}"
        assert _gt_dos(r.samples["PATERNAL"]["GT"]) == exp_f, f"{label}: PATERNAL={dict(r.samples['PATERNAL'])}"
        assert int(r.samples["PROBAND"]["DP"]) > 0
        assert int(r.samples["MATERNAL"]["DP"]) > 0
        assert int(r.samples["PATERNAL"]["DP"]) > 0

    # 2. Verify both right-aligned 16 bp poly-A/T homopolymer 1 bp DELs are cleanly called (not dropped!)
    for label, exp_pos0, exp_ref, exp_alt, exp_inh, exp_m, exp_f in [
        ("hp16_polyA_pat_del1", hp16_pat_pos, "CA", "C", "PATERNAL", 0, 1),
        ("hp16_polyT_mat_del1", hp16_mat_pos, "GT", "G", "MATERNAL", 1, 0),
    ]:
        hits = [
            r for r in recs_mf
            if (r.pos - 1) == exp_pos0 and r.ref == exp_ref and exp_alt in (r.alts or ())
        ]
        assert len(hits) == 1, f"Missing right-aligned 16 bp HP DEL {label} at pos0={exp_pos0}"
        r = hits[0]
        assert r.info["VT"] == "INDEL"
        assert r.info["INHERITANCE"] == exp_inh, f"{label}: expected {exp_inh}, got {r.info['INHERITANCE']}"
        assert _gt_dos(r.samples["PROBAND"]["GT"]) == 1, f"{label}: PROBAND={dict(r.samples['PROBAND'])}"
        assert _gt_dos(r.samples["MATERNAL"]["GT"]) == exp_m, f"{label}: MATERNAL={dict(r.samples['MATERNAL'])}"
        assert _gt_dos(r.samples["PATERNAL"]["GT"]) == exp_f, f"{label}: PATERNAL={dict(r.samples['PATERNAL'])}"

    # 3. Verify bit-exact maternal <-> paternal swap symmetry across ALL SNPs, long-HP INDELs, and short-read SVs
    def _swap_inh(inh: str | None) -> str | None:
        return "MATERNAL" if inh == "PATERNAL" else ("PATERNAL" if inh == "MATERNAL" else inh)

    assert set(tab_mf.keys()) == set(tab_fm.keys()), f"SV/HP swap key diff: {len(tab_mf)} vs {len(tab_fm)}"
    for k in tab_mf:
        inh1, p1, m1, f1 = tab_mf[k]
        inh2, p2, m2, f2 = tab_fm[k]
        assert inh2 == _swap_inh(inh1), f"Swap INH mismatch at {k}: {inh1} vs {inh2}"
        assert p1 == p2, f"Swap PROBAND mismatch at {k}: {p1} vs {p2}"
        assert m1 == f2 and f1 == m2, f"Swap parent mismatch at {k}: ({m1}, {f1}) vs ({m2}, {f2})"
