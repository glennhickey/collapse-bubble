#!/usr/bin/env python3

# Merge duplicated variants in phased VCF
# Last update: 18-Dec-2026 (genotypes held as numpy rows rather than read and set per sample)
# Author: Han Cao

import argparse
import gzip
import logging
import os
import re
import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass

import pysam
import numpy as np


logger = logging.getLogger(__name__)

GT_DICT = {0: 0,
           1: 1,
           -1: None}

@dataclass
class VariantCounter:
    """ Counter for different types of variants """
    input: int = 0              # Number of input variants
    output: int = 0             # Number of output variants
    merge: int = 0              # Number of varaints merged by genotype
    concat: int = 0             # Number of concatenated varaints
    # conflict_missing: int = 0   # Number of varaints with missing genotype conflict


class HapIndexer:
    """ Map haplotype index to sample index """

    def __init__(self, var: pysam.VariantRecord):

        self.idx_dict = {}      # VCF haplotype index -> sample index, ploidy, sample nth hap
        hap_idx = 0
        for samp_idx, sample in enumerate(var.samples.values()):
            ploidy = len(sample['GT'])
            for n_hap in range(ploidy):
                self.idx_dict[hap_idx] = (samp_idx, ploidy, n_hap)
                hap_idx += 1
        # the same map as arrays, for update_gt_at()
        self.samp_arr = np.array([x[0] for x in self.idx_dict.values()], dtype=np.intp)
        self.nhap_arr = np.array([x[2] for x in self.idx_dict.values()], dtype=np.intp)

    def __getitem__(self, key):
        return self.idx_dict[key]


## genotypes as text and numpy rows, beside sites-only pysam records
#
# pysam reads and sets genotypes one sample at a time, so with thousands of haplotypes nearly all of
# the time went to get_gt_mat() walking the samples of every record at a position with duplicates,
# in Python.  when GT is the VCF's only FORMAT field (see fast_gt_ok()), the records are read twice
# instead: by pysam with no samples, for every field but the genotypes, and as text, for the
# genotypes.  the genotypes of a record at a position with duplicates are parsed into a numpy row
# when get_gt_mat() first asks for them, and the changes update_gt_at() and update_gt_all() make are
# kept in that row rather than set in the pysam record.  a record is written as the first eight
# columns pysam formats for it, then GT and its genotypes: the text it was read with, or, for the
# samples that were set, what pysam would have written for them (phased, "." for a missing allele)

_TAB, _PIPE, _SLASH, _DOT, _ZERO = 9, 124, 47, 46, 48
# allele index + 1 -> its character in a genotype
_ALLELE_CHAR = np.array([_DOT] + list(range(_ZERO, _ZERO + 10)), dtype=np.uint8)

FAST_GT = False         # set in merge_vcf()
N_SAMPLES = 0           # samples in the header, set in merge_vcf()
_SITES_HEADER = None    # header of the sites-only reader, set in fast_records()


class FastGTUnsupported(Exception):
    """ Something in the VCF the genotypes-as-text path does not handle exactly as pysam would """
_GT_STATE = {}          # id(record) -> GTState, for the records of the position being processed
_GT_LAYOUTS = {}        # which separators of a record's sample columns are tabs -> GTLayout
# a record's separators -> which of them are tabs, as the key of its GTLayout
_TAB_KEY = bytes.maketrans(b'\t|/\x00\x01', b'\x01\x00\x00\x02\x02')


class GTLayout:
    """ Where each haplotype's allele sits in a record's sample columns.  Each allele is one
    character, so the alleles are at the even offsets and the separators ("|", "/" or the tab
    between samples) at the odd ones.  is_tab says which separators are tabs """

    def __init__(self, is_tab: np.ndarray):

        self.length = 2 * len(is_tab) + 1              # bytes of the sample columns
        self.n_hap = len(is_tab) + 1
        # sample of each haplotype, and its index within the sample
        self.sample_of_hap = np.concatenate(([0], np.cumsum(is_tab))).astype(np.intp)
        self.n_samples = int(self.sample_of_hap[-1]) + 1
        self.ploidy = np.bincount(self.sample_of_hap, minlength=self.n_samples).astype(np.intp)
        self.sample_start = np.concatenate(([0], np.cumsum(self.ploidy)[:-1])).astype(np.intp)
        self.nhap_of_hap = np.arange(self.n_hap, dtype=np.intp) - self.sample_start[self.sample_of_hap]
        # every sample phased: the sample columns once update_gt_all() has set them all
        self.template = np.empty(self.length, dtype=np.uint8)
        self.template[1::2] = np.where(is_tab, _TAB, _PIPE)


def get_layout(is_tab: np.ndarray) -> GTLayout:

    key = is_tab.tobytes()
    layout = _GT_LAYOUTS.get(key)
    if layout is None:
        layout = GTLayout(is_tab)
        # htslib fills in the genotypes of samples missing from a line
        if layout.n_samples != N_SAMPLES:
            raise FastGTUnsupported(f'{layout.n_samples} samples in a line of a VCF with {N_SAMPLES}')
        if len(_GT_LAYOUTS) > 64:
            _GT_LAYOUTS.clear()
        _GT_LAYOUTS[key] = layout
    return layout


class GTState:
    """ Genotypes of one record: raw is its sample columns as read; row holds an allele index per
    haplotype (-1 if missing), as get_gt_mat() returns it, once parsed; touched says which samples
    have been set since (None: none of them, True: all of them, or a bool array over samples) """

    __slots__ = ('var', 'raw', 'row', 'layout', 'touched')

    def __init__(self, var: pysam.VariantRecord, raw: bytes):
        self.var = var          # holds the record, so its id() is not reused while this is stored
        self.raw = raw
        self.row = None
        self.layout = None
        self.touched = None


def set_gt_text(var: pysam.VariantRecord, raw: bytes) -> None:
    """ Keep the sample columns a record was read with, until its position is written """

    _GT_STATE[id(var)] = GTState(var, raw)


def copy_gt_state(src: pysam.VariantRecord, dst: pysam.VariantRecord) -> None:
    """ dst is src.copy(): give it src's genotypes """

    if not FAST_GT:
        return
    src_state = gt_state(src)
    state = GTState(dst, src_state.raw)
    state.row = None if src_state.row is None else src_state.row.copy()
    state.layout = src_state.layout
    state.touched = src_state.touched if src_state.touched is None or src_state.touched is True else src_state.touched.copy()
    _GT_STATE[id(dst)] = state


def parse_gt_states(states: list) -> None:
    """ Parse the genotypes of records not parsed yet, all of a length at once """

    by_len = defaultdict(list)
    for state in states:
        if state.row is None:
            by_len[len(state.raw)].append(state)
    for length, group in by_len.items():
        text = np.frombuffer(b''.join(s.raw for s in group), dtype=np.uint8).reshape(len(group), length)
        seps = text[:, 1::2]
        is_tab = seps[0] == _TAB
        # allele index, or -2 for "." (and -1 for "/", which is no allele)
        rows = text[:, 0::2].view(np.int8) - np.int8(_ZERO)
        # one allele character, then a separator, and so on.  The records' tabs in the same places,
        # and their other separators "|" or "/", the same in every record unless phased differently
        ok = length % 2 == 1 and rows.max(initial=0) <= 9 and rows.min(initial=0) >= -2 and \
            not (rows == -1).any() and (is_tab | (seps[0] == _PIPE) | (seps[0] == _SLASH)).all()
        if ok and len(group) > 1 and not (seps == seps[0]).all():
            ok = ((seps == _TAB) == is_tab).all() and (is_tab | (seps == _PIPE) | (seps == _SLASH)).all()
        if not ok:
            if len(group) > 1:
                for state in group:
                    parse_gt_states([state])
                continue
            var = group[0].var
            where = '' if var is None else f' at {var.chrom}:{var.pos}'
            raise FastGTUnsupported(f'Cannot parse the genotypes{where}')
        layout = get_layout(is_tab)
        rows[rows == -2] = -1
        for i, state in enumerate(group):
            state.row = rows[i]
            state.layout = layout


def check_gt_text(raw: bytes) -> None:
    """ Make sure that sample columns written as they were read are ones parse_gt_states() takes:
    one allele character, then a separator, and so on, with the tabs of a layout it has seen """

    if len(raw) % 2 == 0 or raw[1::2].translate(_TAB_KEY) not in _GT_LAYOUTS or \
       raw[0::2].translate(None, b'0123456789.'):
        parse_gt_states([GTState(None, raw)])


def gt_state(var: pysam.VariantRecord) -> GTState:
    """ The genotypes of a record, parsed if they are not yet """

    state = _GT_STATE[id(var)]
    if state.row is None:
        parse_gt_states([state])
    return state


def format_samples(state: GTState) -> bytes:
    """ The sample columns pysam would write for a record """

    if state.touched is None:
        return state.raw
    layout = state.layout
    if state.touched is True:
        text = layout.template.copy()
        text[0::2] = _ALLELE_CHAR[state.row + 1]
    else:
        text = np.frombuffer(state.raw, dtype=np.uint8).copy()
        hap_mask = state.touched[layout.sample_of_hap]
        alleles = text[0::2]
        alleles[hap_mask] = _ALLELE_CHAR[state.row[hap_mask] + 1]
        # a sample that was set is phased: the separator before each of its later alleles is "|"
        sep_haps = np.nonzero(hap_mask & (layout.nhap_of_hap > 0))[0]
        text[2 * sep_haps - 1] = _PIPE
    return text.tobytes()


def clear_gt_state() -> None:
    """ Forget the genotypes of the records of a position once they are written """

    _GT_STATE.clear()


def split_raw_line(line: bytes) -> tuple[bytes, bytes, bytes, bytes]:
    """ CHROM, POS, FORMAT and the sample columns (without the newline) of a VCF line """

    fields = line.split(b'\t', 9)
    if len(fields) < 10:
        raise FastGTUnsupported(f'No sample columns in VCF line {line[:100]!r}')
    # pysam's write() would add INFO/END to a record with a symbolic allele
    if b'<' in fields[4]:
        raise FastGTUnsupported(f'Symbolic allele in VCF line {line[:100]!r}')
    # htslib reads a line ending in CR LF as if it ended in LF
    samples = fields[9].rstrip(b'\r\n')
    return fields[0], fields[1], fields[8], samples


def is_gzipped(path: str) -> bool:

    with open(path, 'rb') as fh:
        return fh.read(2) == b'\x1f\x8b'


def text_records(path: str):
    """ (CHROM, POS, FORMAT, sample columns) of each record of a VCF, read as text: plain, or
    decompressed by bgzip if it is on the PATH """

    compressed = is_gzipped(path)
    proc = None
    if not compressed:
        lines = open(path, 'rb', buffering=1 << 20)
    elif shutil.which('bgzip'):
        proc = subprocess.Popen([shutil.which('bgzip'), '-dc', path], stdout=subprocess.PIPE, bufsize=1 << 20)
        lines = proc.stdout
    else:
        lines = gzip.open(path, 'rb')
    done = False
    try:
        for line in lines:
            if not line.startswith(b'#'):
                yield split_raw_line(line)
                break
        for line in lines:
            yield split_raw_line(line)
        done = True
    finally:
        lines.close()
        if proc is not None:
            if not done and proc.poll() is None:
                proc.terminate()
            if proc.wait() != 0 and done:
                raise RuntimeError(f'bgzip -dc {path} failed')


def fast_records(path: str, track_lines: bool, n_read: int):
    """ The records of a VCF, as pysam reads them without samples, each with its sample columns as
    read from the text.  n_read records have been read from it already """

    # htslib has already said what it has to about the file and those first records (a missing
    # index, contigs not in the header): do not say it again
    verbosity = pysam.set_verbosity(0)
    # pysam's own decompression costs more than the rest of its reading: let bgzip do it
    proc = None
    if shutil.which('bgzip') and is_gzipped(path):
        proc = subprocess.Popen([shutil.which('bgzip'), '-dc', path], stdout=subprocess.PIPE, bufsize=1 << 20)
        sites = pysam.VariantFile(proc.stdout)
    else:
        sites = pysam.VariantFile(path, 'rb')
    sites.subset_samples([])
    if track_lines:
        add_header(sites.header)
    global _SITES_HEADER
    _SITES_HEADER = sites.header
    sites_iter = iter(sites) if proc is not None else sites.fetch()
    raw_iter = text_records(path)
    done = False
    try:
        for i, var in enumerate(sites_iter):
            if i == n_read:
                pysam.set_verbosity(verbosity)
            raw = next(raw_iter, None)
            if raw is None or raw[2] != b'GT' or int(raw[1]) != var.pos or raw[0].decode() != var.chrom:
                raise FastGTUnsupported(f'The VCF text does not match its records at {var.chrom}:{var.pos}')
            yield var, raw[3]
        if next(raw_iter, None) is not None:
            raise FastGTUnsupported('The VCF text has more records than pysam reads')
        done = True
    finally:
        pysam.set_verbosity(verbosity)
        raw_iter.close()
        sites.close()
        if proc is not None:
            proc.stdout.close()
            if not done and proc.poll() is None:
                proc.terminate()
            if proc.wait() != 0 and done:
                raise RuntimeError(f'bgzip -dc {path} failed')


def fast_gt_ok(invcf: pysam.VariantFile, outvcf: str, n: int) -> bool:
    """ Whether the genotypes can be read as text and the records written as text: GT is the only
    FORMAT field, the input is VCF and the output too (pysam writes BCF for a .bcf name), and there
    is no INFO/END, which pysam's VariantFile.write() can change.  Before VCF 4.4 a genotype has no
    way to give the phasing of its first allele, and pysam must format the genotypes of the first
    records just as they are in the text """

    path = invcf.filename.decode() if isinstance(invcf.filename, bytes) else invcf.filename
    version = re.fullmatch(r'VCFv(\d+)\.(\d+)', invcf.header.version or '')
    # output to a file, as merge_vcf() may have to start it again
    if list(invcf.header.formats) != ['GT'] or len(invcf.header.samples) == 0 or \
       'END' in invcf.header.info or invcf.format != 'VCF' or not os.path.isfile(path) or \
       not version or (int(version[1]), int(version[2])) >= (4, 4) or \
       outvcf == '-' or '://' in outvcf or outvcf.endswith('.bcf'):
        return False
    raw_iter = text_records(path)
    ok = True
    # check_vcf() has read these records already, and htslib has said what it had to about them
    verbosity = pysam.set_verbosity(0)
    try:
        for i, var in enumerate(invcf.fetch()):
            if i > n:
                break
            raw = next(raw_iter, None)
            fields = str(var).split('\t', 9)
            if raw is None or raw[2] != b'GT' or len(fields) < 10 or fields[9].rstrip('\n').encode() != raw[3]:
                ok = False
                break
    except (ValueError, FastGTUnsupported):
        ok = False
    pysam.set_verbosity(verbosity)
    raw_iter.close()
    return ok


class VCFTextWriter:
    """ Write the header and records as VCF text, bgzipped if the name ends in .gz as pysam's
    VariantFile(name, 'w') would """

    def __init__(self, path: str, header: pysam.VariantHeader):

        self.proc = None
        if path.endswith('.gz') and shutil.which('bgzip'):
            # bgzip compresses in its own process, and faster
            with open(path, 'wb') as out:
                self.proc = subprocess.Popen([shutil.which('bgzip'), '-c'], stdin=subprocess.PIPE, stdout=out)
            self.fh = self.proc.stdin
        elif path.endswith('.gz'):
            self.fh = pysam.BGZFile(path, 'wb')
        else:
            self.fh = open(path, 'wb')
        self.buf = [str(header).encode()]
        self.buf_len = 0
        # htslib adds a contig, INFO or FILTER a record names to the header it is read with, if the
        # header does not declare it.  pysam's VariantFile writes the header it copied when opened,
        # and fails to write a record naming one added after that
        self.n_contigs = len(header.contigs)
        self.n_info = len(header.info)
        self.n_filters = len(header.filters)

    def write(self, var: pysam.VariantRecord, raw: bytes | None = None) -> None:

        if len(_SITES_HEADER.contigs) > self.n_contigs or len(_SITES_HEADER.info) > self.n_info or \
           len(_SITES_HEADER.filters) > self.n_filters:
            raise FastGTUnsupported(f'A contig, INFO or FILTER the header does not declare, by {var.chrom}:{var.pos}')
        if raw is None:
            raw = format_samples(_GT_STATE[id(var)])
        else:
            check_gt_text(raw)
        # pysam formats every column but the samples: with no samples read, its line ends there
        line = str(var).encode()
        self.buf.append(line[:-1])
        self.buf.append(b'\tGT\t')
        self.buf.append(raw)
        self.buf.append(b'\n')
        self.buf_len += len(line) + len(raw)
        if self.buf_len > (1 << 22):
            self.flush()

    def flush(self) -> None:

        if self.buf:
            self.fh.write(b''.join(self.buf))
            self.buf = []
            self.buf_len = 0

    def close(self) -> None:

        self.flush()
        self.fh.close()
        if self.proc is not None and self.proc.wait() != 0:
            raise RuntimeError('bgzip failed to write the output VCF')

    def abort(self) -> None:
        """ Stop writing, leaving whatever was written """

        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
        try:
            self.fh.close()
        except OSError:
            pass


class DuplicatesDict:
    """ (ref, alt) -> list of variants """

    def __init__(self) -> None:
        self.var_lst = []                   # list of pysam.VariantRecord
        self.n_var = 0                      # number of variants in var_lst
        self.n_merge = 0                    # number of variants merged
        self.dup_dict = defaultdict(list)   # alleles -> [duplicated variant idx]
        self.gt_mat = np.array([])          # haplotype genotype matrix


    def __getitem__(self, key) -> pysam.VariantRecord:
        return self.var_lst[key]

    
    def __len__(self) -> int:
        return self.n_var

    
    def add_variant(self, variant: pysam.VariantRecord) -> None:
        """ Add variant to dictionary when reading from VCF """

        if variant.ref is None or variant.alts is None:
            raise ValueError(f"REF and ALT alleles must be provided at {variant.chrom}:{variant.pos}")

        if len(variant.alts) != 1:
            raise ValueError(f"Only biallelic variants are supported, found {len(variant.alts)} alts at {variant.chrom}:{variant.pos}")
        
        # TODO: see if we should keep the case and do case-insensitive comparison elsewhere
        # (setting an allele to what it already is changes nothing, and costs a lot of records)
        ref, alt = variant.alleles
        if not ref.isupper():
            variant.ref = ref.upper()
        if not alt.isupper():
            variant.alts = (alt.upper(),)
        self.var_lst.append(variant)
        self.dup_dict[variant.alleles].append(self.n_var)
        self.n_var += 1


    def concatenate(self, hap_indexer: HapIndexer, method: str, 
                    mis_as_ref: bool, track: str, max_repeat: int) -> int:
        """ Concatenate alleles, return number of new variants """

        gt_mat = get_gt_mat(self.var_lst)

        if method == "none":
            self.gt_mat = gt_mat
            return 0
        
        new_vars = []
        if method == "position":
            # here, we pass the original gt_mat, so it is updated in-place
            # for safety, we always update gt_mat
            new_vars, new_vars_gt_mat, update_gt_mat = concat_variants(self.var_lst, 
                                                                       gt_mat, 
                                                                       hap_indexer, 
                                                                       mis_as_ref, 
                                                                       track)
            gt_mat = update_gt_mat
        elif method == "repeat":
            motif_dict = defaultdict(list)
            new_vars_gt_lst = []
            # find repeat motif for all variants
            for i, var in enumerate(self.var_lst):
                ref, alt = var.alleles
                if not is_indel(ref, alt):
                    continue
                indel_seq = get_indel_seq(ref, alt)
                if max_repeat is not None and len(indel_seq) > max_repeat:
                    continue
                motif = find_rep_motif(indel_seq)
                motif_dict[motif].append(i)
            
            # the ID of concatenated variants are in format of chr:pos_no.
            # when there are more than 1 motif in the same position,
            # we need to generate unique no across different motifs
            concat_n = 0
            for _, concat_var_idx in motif_dict.items():
                if len(concat_var_idx) < 2:
                    continue
                # here, we pass a copy of gt_mat, so we need to update the gt_mat
                # every motif group lands at the same position, so each call has to know about the
                # variants the previous ones already emitted there
                tmp_vars, tmp_gt_mat, update_gt_mat = concat_variants([self.var_lst[i] for i in concat_var_idx],
                                                                      gt_mat[concat_var_idx],
                                                                      hap_indexer,
                                                                      mis_as_ref,
                                                                      track,
                                                                      concat_id_start=concat_n,
                                                                      prior_vars=new_vars)
                gt_mat[concat_var_idx] = update_gt_mat
                # concat 2 indels with complementary REF and ALT result in no variant, make sure append real variant
                if len(tmp_vars) > 0:
                    new_vars.extend(tmp_vars)
                    new_vars_gt_lst.append(tmp_gt_mat)
                    concat_n += len(tmp_vars)
            
            # combine all genotypes
            if len(new_vars_gt_lst) > 0:
                new_vars_gt_mat = np.vstack(new_vars_gt_lst)

        else:
            raise ValueError(f"Unknown concatenation method: {method}")
            

        # no variants are concatenated
        if len(new_vars) == 0:
            self.gt_mat = gt_mat
            return 0
        else:
            self.gt_mat = np.vstack([gt_mat, new_vars_gt_mat]) # type: ignore

        for var in new_vars:
            self.add_variant(var)
        assert np.all(self.gt_mat == get_gt_mat(self.var_lst)) # TEST ONLY, should be true

        return len(new_vars)

    
    def merge(self, mis_as_ref: bool, track: str) -> int:
        """ Merge genotypes """

        dup_var_idx = get_duplicates(self.dup_dict)
        while len(dup_var_idx) > 1:
            merge_variants([self.var_lst[i] for i in dup_var_idx],
                           self.gt_mat[dup_var_idx],
                           mis_as_ref,
                           track)
            self.update_merging((self.var_lst[dup_var_idx[0]].alleles))
            dup_var_idx = get_duplicates(self.dup_dict)
        
        return self.n_merge
    

    def update_merging(self, dup_key: tuple):
        """ Update the dup_dict after merging duplicates """

        self.n_merge += len(self.dup_dict[dup_key]) - 1
        self.dup_dict[dup_key] = [self.dup_dict[dup_key][0]]

    
    def get_sorted_idx(self, keep_order: bool) -> list:
        """ Get index of sorted alleles """

        # keep input order
        if keep_order:
            return sorted([x[0] for _, x in self.dup_dict.items()])
        # sort by alleles
        else:
            sorted_keys = sorted(self.dup_dict.keys())
            return [self.dup_dict[k][0] for k in sorted_keys]



def get_duplicates(dup_dict: dict[str, list]) -> list:
    """ Get the index of first duplicated variants """

    for _, dup_var_idx in dup_dict.items():
        if len(dup_var_idx) > 1:
            return dup_var_idx
    
    return []


## functions to concatenate variants
def concat_variants(var_lst: list[pysam.VariantRecord], 
                    gt_mat: np.ndarray, 
                    hap_indexer: HapIndexer,
                    mis_as_ref: bool, 
                    track: str,
                    concat_id_start: int = 0,
                    prior_vars: list[pysam.VariantRecord] | None = None) -> tuple[list[pysam.VariantRecord], np.ndarray, np.ndarray]:
    """
    Concatenate selected variants and update genotypes
    Genotypes in var_lst are updated in-place

    prior_vars are concatenated variants already emitted at this position by an earlier call
    (only "repeat" mode makes more than one call per position). A concatenated REF must be
    compatible with those too, not just with var_lst.

    Return: 
        1. list of new variant
        2. genotype matrix of new variants
        3. genotype matrix of updated input variants
    """
    
    if prior_vars is None:
        prior_vars = []

    # gt_mat: n_var x n_hap
    alt_mat = gt_mat == 1

    if mis_as_ref:
        # any non-missing -> non-missing
        non_mis_hap_idx = np.any(gt_mat != -1, axis=0)
    else:
        non_mis_hap_idx = None   # if not mis_as_ref, this should not be used

    alt_sum_arr = alt_mat.sum(axis=0)
    alt_sum_arr_raw = alt_sum_arr.copy() # this save the original alt sum before merging
    ret_gt_lst = []
    ret_var_lst = []
    concat_n = concat_id_start
    while alt_sum_arr.max() > 1:
        # select the one with the most alt alleles to process
        # this ensure that, if other variants have all 1, no additional alt exist
        hap_idx = alt_sum_arr.argmax()
        # find variants with alt
        var_idx = np.where(alt_mat[:, hap_idx])[0]

        # check if alleles can be concatenated before consuming genotypes
        concat_var_lst = [var_lst[i] for i in var_idx]
        concat_result = concat_alleles(concat_var_lst)
        if concat_result is None:
            # concatenation failed — skip this haplotype, preserve original genotypes
            alt_sum_arr[hap_idx] = 0
            continue

        # validate concatenated REF against every other record that will share this position:
        # the inputs, and the concatenated variants already accepted here. a concatenated REF is
        # synthesised by joining indel sequences rather than read from the reference, so two
        # concatenations of different haplotypes can each agree with all the inputs and still
        # disagree with one another -- which downstream `bcftools norm -m +any` rejects outright
        # with "The REF prefixes differ", taking the whole pipe down with it
        concat_ref = concat_result[0]
        if not all(is_ref_compatible(concat_ref, v.ref) for v in var_lst + prior_vars + ret_var_lst):
            alt_sum_arr[hap_idx] = 0
            continue

        # concat genotypes
        new_gt = concat_gt_mat(gt_mat[var_idx], mis_as_ref, alt_sum_arr_raw)
        if mis_as_ref:
            force_ref_idx = (new_gt == -1) & non_mis_hap_idx
            new_gt[force_ref_idx] = 0

        # update genotypes of finished hap as they have been consumed
        reset_hap_idx = np.where(new_gt == 1)[0]
        alt_sum_arr[reset_hap_idx] = 0
        gt_mat[np.ix_(var_idx, reset_hap_idx)] = 0
        # in-place update VariantRecord
        for i in var_idx:
            update_gt_at(var_lst[i], reset_hap_idx.tolist(), hap_indexer,
                         [0] * reset_hap_idx.shape[0])

        # create new variant (concat_alleles already succeeded, so this only
        # returns None if alleles cancel out, which is correct)
        new_var = create_concat_var(concat_var_lst, new_gt.tolist(),
                                    concat_n, track)
        if new_var is not None:
            ret_var_lst.append(new_var)
            ret_gt_lst.append(new_gt)
            concat_n += 1
    
    return ret_var_lst, np.array(ret_gt_lst), gt_mat


def get_gt_mat(var_lst: list[pysam.VariantRecord]) -> np.ndarray:
    """ Save genotypes to a matrix """

    if FAST_GT:
        states = [_GT_STATE[id(variant)] for variant in var_lst]
        parse_gt_states(states)
        return np.array([state.row for state in states], dtype=np.int8)

    gt_mat_lst = []
    for variant in var_lst:
        gt_var_lst = []
        for sample in variant.samples.values():
            for x in sample['GT']:
                if x is None:
                    gt_var_lst.append(-1)
                else:
                    gt_var_lst.append(x)
        gt_mat_lst.append(gt_var_lst)

    return np.array(gt_mat_lst, dtype=np.int8)


def concat_gt_mat(gt_mat: np.ndarray, mis_as_ref: bool, alt_sum_arr_raw: np.ndarray) -> np.ndarray:
    """ Get concatenated genotypes from a matrix """

    # all 1 -> 1, any 0 -> 0
    # when include only 1 and -1, check the alt sum of the original gt_mat
    # if additional 1 included -> 0, else -1
    # If different combinations result in the same allele, this can still be correctly handle when merge_dup
    # Example:
    #       h1 h2 h3
    # v1    .  1  1
    # v2    1  1  .
    # v3    1  0  0
    # concat:
    # v1+v2 0  1  .
    # v2+v3 1  0  0
    gt_arr = np.empty(gt_mat.shape[1], dtype=np.int8)
    gt_arr.fill(-1)

    # all 1 -> 1
    is_alt = np.all(gt_mat == 1, axis=0)
    if not mis_as_ref:
        # any 0 -> 0
        is_ref = np.any(gt_mat == 0, axis=0)
    # if mis_as_ref, only all -1 -> -1
    else:
        is_ref = np.any(gt_mat != -1, axis=0)
        is_ref[is_alt] = False
    gt_arr[is_alt] = 1
    gt_arr[is_ref] = 0
    # if additional 1 included, always be 0
    alt_sum_arr_cur = (gt_mat == 1).sum(axis=0)
    gt_arr[alt_sum_arr_raw > alt_sum_arr_cur] = 0

    return gt_arr


def create_concat_var(var_lst: list[pysam.VariantRecord], gt_lst: list[int],
                      var_id_no: int, track: str) -> pysam.VariantRecord | None:
    """ Concatenate a list of variants to create a new one """

    result = concat_alleles(var_lst)
    if result is None:
        return None
    concat_ref, concat_alt = result
    # no variants after merging alleles
    if concat_ref == concat_alt:
        return None
    
    new_var = var_lst[-1].copy()
    copy_gt_state(var_lst[-1], new_var)
    new_var.id = f'{new_var.chrom}_{new_var.pos}_{var_id_no}'
    new_var.alleles = (concat_ref, concat_alt)

    new_var.info.clear()
    if track == "ID":
        new_var.info['CONCAT'] = ':'.join([var.id for var in var_lst if var.id is not None])
    elif track == "AT":
        ref_at = ':'.join([var.info['AT'][0] for var in var_lst])
        alt_at = ':'.join([var.info['AT'][1] for var in var_lst])
        new_var.info['CONCAT'] = ref_at + ',' + alt_at

    update_gt_all(new_var, gt_lst)

    return new_var


def concat_alleles(var_lst: list[pysam.VariantRecord]) -> tuple[str, str] | None:
    """ Concatenate alleles. Returns None if concatenation produces incompatible REF. """

    assert len(var_lst) > 1    # TEST ONLY, should always be true

    ref, alt = var_lst[0].alleles   # type: ignore
    ref0 = ref[0]
    ref_trim = ref[1:]

    # # TEST code
    # if len(ref) > 1 and len(alt) > 1:
    #     print(f'Found complex base variant at {var_lst[0].chrom}:{var_lst[0].pos}')

    # a duplicate INSERTION is legitimate: insertions consume no reference span, so one
    # haplotype really can carry several copies of the same inserted sequence here, and
    # skipping them would silently shorten the reconstructed haplotype.  a duplicate
    # DELETION is not: the same reference span cannot be deleted twice, and concatenating
    # it fabricates reference sequence the genome does not contain.
    seen_alleles = {var_lst[0].alleles}
    for i in range(1, len(var_lst)):
        add_ref, add_alt = var_lst[i].alleles  # type: ignore
        is_insertion = is_indel(add_ref, add_alt) and len(add_ref) == 1
        if (add_ref, add_alt) in seen_alleles and not is_insertion:
            continue
        seen_alleles.add((add_ref, add_alt))
        # process indels
        if is_indel(add_ref, add_alt):
            add_indel = get_indel_seq(add_ref, add_alt)
            if not check_indel(ref_trim, add_indel, var_lst[i]):
                return None

            # deletion
            if len(add_ref) > 1:
                ref_trim = add_indel + ref_trim
            # insertion
            else:
                n_shift = len(ref_trim)
                alt = alt + right_shift_indel(add_indel, n_shift)
        else:
            check_replacement(ref, alt, var_lst[i])
    
    # right-trim
    ref = ref0 + ref_trim
    ref, alt = right_trim_alleles((ref, alt))

    return ref, alt


def check_replacement(ref: str, alt: str, var_add: pysam.VariantRecord) -> None:
    """ Check SNP, MNP, and complex replacement variants """

    ref_add, alt_add = var_add.alleles # type: ignore
    if ref[:len(ref_add)] != ref_add or alt[:len(alt_add)] != alt_add:
        logger.warning("Identify haplotype conflict between:\n" + 
                       f"{var_add.chrom}:{var_add.pos}:{ref}_{alt}\n" +
                       f"{var_add.chrom}:{var_add.pos}:{var_add.ref}_{var_add.alts[0]} (force this to reference)") # type: ignore
    else:
        # here we assume all compatible replacements are just redundantly called
        logger.warning("Ignore redundant non-indel overlapping:\n" +
                       f"{var_add.chrom}:{var_add.pos}:{ref}_{alt}\n" +
                       f"{var_add.chrom}:{var_add.pos}:{var_add.ref}_{var_add.alts[0]}") # type: ignore


def check_indel(ref_trim: str, indel_seq: str, var_add: pysam.VariantRecord, ) -> bool:
    """ Check if a variant can be correctly concatenated with an INDEL. Returns False if incompatible. """

    # check if the second can be right-shifted to the end of base's ref
    indel_len = len(indel_seq)
    ref_trim_len = len(ref_trim)

    if ref_trim_len <= indel_len:
        expect_ref_trim = indel_seq[0:ref_trim_len]
    else:
        n_copy = ref_trim_len // indel_len
        n_shift = ref_trim_len % indel_len
        if n_shift == 0:
            expect_ref_trim = indel_seq * n_copy
        else:
            expect_ref_trim = indel_seq * n_copy + indel_seq[:n_shift]

    if expect_ref_trim != ref_trim:
        logger.warning(f"Cannot right shift {var_add.chrom}:{var_add.pos}:{var_add.ref}_{var_add.alts[0]} " +  # type: ignore
                       f"to the 3' end of ref allele {ref_trim}. Skipping concatenation for this variant.")
        return False

    return True


def right_shift_indel(seq: str, n: int) -> str:
    """ Right shift a sequence n bases """

    n = n % len(seq)
    return seq[n:] + seq[:n]


def right_trim_alleles(alleles: tuple[str, str]) -> tuple:
    """ Right-trim same bases """

    ref_trim = alleles[0]
    alt_trim = alleles[1]

    while len(ref_trim) > 1 and len(alt_trim) > 1 and ref_trim[-1] == alt_trim[-1]:
        ref_trim = ref_trim[:-1]
        alt_trim = alt_trim[:-1]
       
    return ref_trim, alt_trim


def get_indel_seq(ref: str, alt: str) -> str:
    """ Get indel sequence """

    if len(ref) == 1:
        return alt[1:]
    else:
        return ref[1:]


def update_gt_all(var: pysam.VariantRecord, gt_lst: list[int], phased: bool=True):
    """ In-place update genotypes from a list """

    if FAST_GT:
        state = gt_state(var)
        row = np.array(gt_lst, dtype=np.int8)
        if len(row) != state.layout.n_hap or np.any((row < -1) | (row > 1)) or not phased:
            raise FastGTUnsupported(f'Cannot set {len(gt_lst)} haplotypes of genotypes at {var.chrom}:{var.pos}')
        state.row = row
        state.touched = True
        return

    # update genotypes
    hap_idx = 0
    for sample in var.samples.values():
        ploidy = len(sample['GT'])
        new_gt = gt_lst[hap_idx: hap_idx + ploidy]
        new_gt = [GT_DICT[x] for x in new_gt]
        sample['GT'] = tuple(new_gt)
        sample.phased = phased
        hap_idx += ploidy

        
def update_gt_at(var: pysam.VariantRecord, idx_lst: list[int], hap_indexer: HapIndexer,
                 gt_lst: list[int], phased: bool=True):
    """ In-place update genotypes at a specific position """

    if FAST_GT:
        n = min(len(idx_lst), len(gt_lst))
        if n == 0:
            return
        state = gt_state(var)
        layout = state.layout
        idx = np.asarray(idx_lst[:n], dtype=np.intp)
        gts = np.asarray(gt_lst[:n], dtype=np.int8)
        if np.any(idx < 0) or np.any(idx >= len(hap_indexer.samp_arr)):
            raise FastGTUnsupported(f'Haplotype index out of range at {var.chrom}:{var.pos}')
        samp = hap_indexer.samp_arr[idx]
        nhap = hap_indexer.nhap_arr[idx]
        # the record's own layout, which is the first record's unless ploidies vary between records
        if np.any(samp >= layout.n_samples) or np.any(nhap >= layout.ploidy[np.minimum(samp, layout.n_samples - 1)]) or \
           np.any((gts < -1) | (gts > 1)) or not phased:
            raise FastGTUnsupported(f'Cannot set haplotypes of the genotypes at {var.chrom}:{var.pos}')
        state.row[layout.sample_start[samp] + nhap] = gts
        if state.touched is None:
            state.touched = np.zeros(layout.n_samples, dtype=bool)
        if state.touched is not True:
            state.touched[samp] = True
        return

    for i, gt in zip(idx_lst, gt_lst):

        samp_idx, ploidy, n_hap = hap_indexer[i]
        
        old_gt = var.samples[samp_idx]['GT']
        new_gt = list(old_gt)
        new_gt[n_hap] = GT_DICT[gt]
        var.samples[samp_idx]['GT'] = tuple(new_gt)
        var.samples[samp_idx].phased = phased


def is_indel(ref: str, alt: str) -> bool:
    """ Check if a variant is an indel """

    if ref[0] != alt[0]:
        return False

    return (len(ref) != 1) != (len(alt) != 1)
    

def is_ref_compatible(ref_a: str, ref_b: str) -> bool:
    """ Check if two REFs are compatible (one must be a prefix of the other). """
    shorter, longer = (ref_a, ref_b) if len(ref_a) <= len(ref_b) else (ref_b, ref_a)
    return longer.startswith(shorter)


## end of concat functions




## functions to merge identical variants

def merge_variants(var_lst: list[pysam.VariantRecord], gt_mat: np.ndarray, 
                   mis_as_ref: bool, merge_id: str) -> None:
    """ In-place merge identical variants """

    merged_var = var_lst[0]
    gt_merge = merge_gt_mat(gt_mat, mis_as_ref)
    update_gt_all(merged_var, gt_merge.tolist())

    dup_lst = []
    concat_lst = []

    for var in var_lst:
        if 'CONCAT' in var.info:
            concat_lst.append(var.info['CONCAT'][0])
        elif merge_id == "ID":
            dup_lst.append(var.id)
        elif merge_id == "AT":
            dup_lst.append(var.info['AT'][0] + ',' + var.info['AT'][1])

    if len(dup_lst) > 1:
        merged_var.info['DUP'] = dup_lst[1:]

    if len(concat_lst) > 0:
        merged_var.info['CONCAT'] = concat_lst

    # check if multiple alleles on the same haplotype:
    if np.any(np.sum(gt_mat==1, axis=0) > 1):
        logger.warning('More than 1 alleles on the same haplotype for variant: ' +
                       f'{merged_var.chrom}:{merged_var.pos}:{merged_var.ref}_{merged_var.alts[0]}') # type: ignore
            

def merge_gt_mat(gt_mat: np.ndarray, mis_as_ref: bool) -> np.ndarray:
    """ Merge genotype matrix """

    # initialize with all missing
    ret_gt = np.empty(gt_mat.shape[1], dtype=np.int8)
    ret_gt.fill(-1)

    # any 1 -> 1
    is_alt = np.any(gt_mat == 1, axis=0)
    # if mis_as_ref, any 0 -> 0 if not is_alt
    if mis_as_ref:
        is_ref = np.any(gt_mat != -1, axis=0)
        is_ref[is_alt] = False
    # otherwise, all 0 -> 0
    else:
        is_ref = np.all(gt_mat == 0, axis=0)
    ret_gt[is_alt] = 1
    ret_gt[is_ref] = 0

    return ret_gt

## end of merge functions


# O(n) algorithm from https://stackoverflow.com/questions/6021274
# TODO: should we use pytrf to allow repeat motif with mismatch?
# Since overlapping TRs must by exact matches, this only affect whether merge the first TR or not
# if really want to merge the first one, maybe -c position is the case?
def find_rep_motif(allele: str) -> str:
    
    # is_indel ensures there must be a str to check, we don't need to check again
    # if not allele:
    #     return allele

    nxt = [0]*len(allele)
    for i in range(1, len(nxt)):
        k = nxt[i - 1]
        while True:
            if allele[i] == allele[k]:
                nxt[i] = k + 1
                break
            elif k == 0:
                nxt[i] = 0
                break
            else:
                k = nxt[k - 1]

    rep_len = len(allele) - nxt[-1]
    if len(allele) % rep_len != 0:
        return allele

    return allele[0:rep_len]


def update_ac(variant: pysam.VariantRecord) -> pysam.VariantRecord:
    """ Update AC, AN, AF with new genotypes """

    ac = 0
    an = 0

    if FAST_GT:
        row = gt_state(variant).row
        ac = int(np.count_nonzero(row == 1))
        an = int(np.count_nonzero(row != -1))
    else:
        for sample in variant.samples.values():
            gt = sample['GT']
            for x in gt:
                if x is not None:
                    an += 1
                if x == 1:
                    ac += 1

    # for AC and AF, Number=A
    variant.info['AC'] = (ac,)
    variant.info['AN'] = an
    if an == 0:
        variant.info['AF'] = (0,)
    else:
        variant.info['AF'] = (ac / an,)
   
    return variant


def process_dups(outvcf: pysam.VariantFile, var_dict: DuplicatesDict, prev_var: pysam.VariantRecord, 
                 hap_indexer: HapIndexer, counter: VariantCounter, concat_method: str, 
                 mis_as_ref: bool, track: str, max_repeat: int, keep_order: bool,
                 prev_raw: bytes | None = None) -> None:
    """ Merge duplicated records and write to output VCF.  prev_raw is prev_var's sample columns
    as read, if FAST_GT """

    # only 1 variant at the previous position
    n_input = len(var_dict)
    if n_input == 0:
        if FAST_GT:
            outvcf.write(prev_var, prev_raw)
        else:
            outvcf.write(prev_var)
        counter.output += 1
        return None

    # merge if more than 1 varaints at the previous position
    n_concat = var_dict.concatenate(hap_indexer=hap_indexer, 
                                    method=concat_method,
                                    mis_as_ref=mis_as_ref,
                                    track=track,
                                    max_repeat=max_repeat)
    n_merge =var_dict.merge(mis_as_ref=mis_as_ref, 
                            track=track)
    logger.debug(f'{prev_var.chrom}:{prev_var.pos}: read {n_input}, concatenate {n_concat}, merge {n_merge}')

    counter.concat += n_concat
    counter.merge += n_merge


    for k in var_dict.get_sorted_idx(keep_order):
        out_var = var_dict.var_lst[k]
        out_var = update_ac(out_var)
        outvcf.write(out_var)
        counter.output += 1
    clear_gt_state()


def add_header(header: pysam.VariantHeader) -> pysam.VariantHeader:
    """ Add required headers """
    
    header.add_line('##INFO=<ID=DUP,Number=.,Type=String,Description="List of variant ID or allele traversal merged into this variant">')
    header.add_line('##INFO=<ID=CONCAT,Number=.,Type=String,Description="List of variant ID or allele traversal concatenated into this variant">')

    return header


def check_vcf(vcf: pysam.VariantFile, n: int) -> None:
    """ Check VCF format """

    for i, var in enumerate(vcf.fetch()):
        if i > n:
            return

        for sample in var.samples.values():
            ploidy = len(sample['GT'])
            if ploidy >= 2 and not sample.phased:
                raise ValueError('Unphased sample is not supported')


def main() -> None:

    args = parse_args()

    # setup logger
    if args.debug:
        log_level = logging.DEBUG
    else:
        log_level = logging.INFO
    logging.basicConfig(level=log_level,
                        format='[%(asctime)s] - [%(levelname)s]: %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S')

    try:
        merge_vcf(args, fast=True)
    except FastGTUnsupported as e:
        # the output so far is thrown away, and pysam reads and sets the genotypes as before
        logger.warning(f'{e}: starting again, reading the genotypes with pysam')
        merge_vcf(args, fast=False)


def merge_vcf(args: argparse.Namespace, fast: bool) -> None:
    """ Merge the duplicates of args.invcf into args.outvcf, with the genotypes as numpy rows if
    fast and fast_gt_ok() """

    # initialize
    invcf = pysam.VariantFile(args.invcf, 'rb')
    check_vcf(invcf, n=1000)
    if args.track is None:
        header = invcf.header
    else:
        header = add_header(invcf.header)
    global FAST_GT, N_SAMPLES
    clear_gt_state()
    _GT_LAYOUTS.clear()
    N_SAMPLES = len(invcf.header.samples)
    FAST_GT = fast and fast_gt_ok(invcf, args.outvcf, n=1000)
    if FAST_GT:
        # the header pysam's VariantFile would write is its copy of this one
        outvcf = VCFTextWriter(args.outvcf, header.copy())
    else:
        outvcf = pysam.VariantFile(args.outvcf, 'w', header=header)
    counter = VariantCounter()

    first_var = next(invcf.fetch(), None)
    if first_var is None:
        logger.info('No variants found in input VCF')
        invcf.close()
        outvcf.close()
        return
    hap_indexer = HapIndexer(first_var)

    logger.info(f'Merge duplicated variants from: {args.invcf}')
    if args.concat == "none":
        logger.info("Skip variant concatenation")
    else:
        logger.info(f'Concatenate variants with same {args.concat}')

    try:
        read_and_merge(args, invcf, outvcf, hap_indexer, counter)
    except FastGTUnsupported:
        if FAST_GT:
            outvcf.abort()
        invcf.close()
        clear_gt_state()
        raise

    logger.info(f'Read {counter.input} variants')
    logger.info(f'{counter.merge} variants are merged')
    logger.info(f'{counter.concat} variants are concatenated')
    # if counter.conflict_missing > 0:
    #     logger.info(f'{counter.conflict_missing} variants have non-missing genotypes merged with missing genotypes')

    logger.info(f'Write {counter.output} variants to {args.outvcf}')

    invcf.close()
    outvcf.close()


def read_and_merge(args: argparse.Namespace, invcf: pysam.VariantFile, outvcf, hap_indexer: HapIndexer,
                   counter: VariantCounter) -> None:
    """ Read the records, and merge and write those of each position """

    # to check duplicates, we always write variants after reading its next one
    # if cur_var.pos = prev_var.pos, save them to working_var
    # if cur_var.pos > prev_var.pos, write all variants in prev_var.pos
    working_var_dict = DuplicatesDict()
    # records with their sample columns as text, or with None if not FAST_GT
    if FAST_GT:
        # check_vcf() and fast_gt_ok() read the first 1001
        invcf_iter = fast_records(args.invcf, args.track is not None, 1001)
    else:
        invcf_iter = ((var, None) for var in invcf.fetch())
    prev_var, prev_raw = next(invcf_iter)
    counter.input += 1

    for cur_var, cur_raw in invcf_iter:
        counter.input += 1

        # same chromosome
        if prev_var.chrom == cur_var.chrom:
            # process all variants at the previous position
            if cur_var.pos > prev_var.pos:
                process_dups(outvcf, working_var_dict, prev_var, hap_indexer, counter,
                             args.concat, args.merge_mis_as_ref, args.track, 
                             args.max_repeat, args.keep_order, prev_raw)
                working_var_dict = DuplicatesDict()
            # store variants at the same position
            elif cur_var.pos == prev_var.pos:
                # for the first 2 variants, store both
                if len(working_var_dict) == 0:
                    if FAST_GT:
                        set_gt_text(prev_var, prev_raw)
                    working_var_dict.add_variant(prev_var)
                if FAST_GT:
                    set_gt_text(cur_var, cur_raw)
                working_var_dict.add_variant(cur_var)
            # only unsorted VCF will have cur_pos < prev_pos, report error and exit
            else:
                raise ValueError('Input VCF is not sorted')
        else:
            # end of the previous chromosome, write all variants on it
            process_dups(outvcf, working_var_dict, prev_var, hap_indexer, counter, 
                         args.concat, args.merge_mis_as_ref, args.track, 
                         args.max_repeat, args.keep_order, prev_raw)
            working_var_dict = DuplicatesDict()

        prev_var = cur_var.copy()
        prev_raw = cur_raw
                
    # process at the end of the VCF
    process_dups(outvcf, working_var_dict, prev_var, hap_indexer, counter, 
                 args.concat, args.merge_mis_as_ref, args.track, 
                 args.max_repeat, args.keep_order, prev_raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='merge_duplicates.py', description='Merge duplicated variants in phased VCF')
    parser.add_argument('-i', '--invcf', metavar='VCF', help='Input VCF, sorted and phased', required=True)
    parser.add_argument('-o', '--outvcf', metavar='VCF', help='Output VCF', required=True)
    parser.add_argument('-c', '--concat', choices=['position', 'repeat', 'none'], default='position',
                        help='Concatenate variants when they have identical "position" (default) or "repeat" motif, "none" to skip')
    parser.add_argument('-m', '--max-repeat', default=None, type=int,
                        help='Maximum size a variant to search for repeat motif (default: None)')
    parser.add_argument('-t', '--track', choices=['ID', 'AT'], default=None,
                        help='Track how variants are merged by "ID" or "AT" (default: None)')
    parser.add_argument('--merge-mis-as-ref', action='store_true', 
                        help='Convert missing to ref when merging missing genotypes with non-missing genotypes')
    parser.add_argument('--keep-order', action='store_true',
                        help='keep the order of variants in the input VCF (default: sort by chr, pos, alleles)')
    parser.add_argument('--debug', action='store_true', 
                        help='Debug mode')

    args = parser.parse_args()

    return args


if __name__ == '__main__':
    main()
