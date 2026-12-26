import copy
import io
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.textpath import TextPath, TextToPath
from matplotlib.transforms import Affine2D

from cdskit.aa_colors import CDSKIT, MUTED, get_aa_palette
from cdskit.codonarray import codon_states
from cdskit.codonutil import (
    analyze_codon,
    codon_has_missing,
    get_forward_table,
    get_stop_codons,
)
from cdskit.draw import (
    classify_codon,
    summarize_draw,
    nonnegative_int_arg as _nonnegative_int_arg,
)
from cdskit.trimcodon import (
    choose_kept_codon_sites,
    summarize_codon_site as summarize_codon_site,
    summarize_codon_sites,
    validate_fraction,
)
from cdskit.atomicio import atomic_output_path, atomic_text_writer
from cdskit.util import (
    parallel_map_ordered,
    read_seqs,
    resolve_threads,
    stop_if_invalid_codontable,
    stop_if_not_aligned,
    stop_if_not_dna,
    stop_if_not_multiple_of_three,
)
from cdskit.validate import sequence_ambiguous_codon_counts


DEFAULT_WIDTH = 1200
DEFAULT_HEIGHT = 720
DEFAULT_ROW_HEIGHT = 18
DEFAULT_LABEL_WIDTH = 180
DEFAULT_WRAP = 60
ROW_LABEL_LIMIT = 28
BAR_LABEL_LIMIT = 22
VALID_PLOT_MODES = frozenset(("summary", "map", "msa"))
VALID_PLOT_FORMATS = frozenset(("pdf", "svg", "png"))

COL_CLEAN = "#2e7d32"
COL_AMBIGUOUS = "#ef6c00"
COL_THRESHOLD = "#546e7a"
COL_STOP = "#c62828"
COL_KEEP = "#43a047"
COL_REMOVE = "#8d99a6"
COL_BAR = "#ffb74d"
COL_BAR_EDGE = "#ef6c00"
COL_COMPLETE = "#4e79a7"
COL_MISSING = "#d9d9d9"
COL_CONSERVATION = "#546e7a"
COL_CONSERVATION_BG = "#eef2f5"
COL_A = "#8ddf6f"
COL_C = "#72c7ff"
COL_G = "#ffd966"
COL_T = "#ff99c8"
COL_N = "#d5d9df"
COL_OTHER = "#d9c2ff"
COL_GAP = "#ffffff"
COL_MSA_BORDER = "#d7dde5"
COL_MSA_AA_BG = "#f3f6f8"
COL_MSA_LOGO_BG = "#f7f9fb"
COL_MSA_ROW_BG = "#fbfcfe"
COL_MSA_TEXT = "#263238"
COL_MSA_SUBTEXT = "#607d8b"

LOGO_FONT = FontProperties(family="DejaVu Sans", weight="bold")
NT_FONT_FAMILY = "DejaVu Sans Mono"
MSA_TICK_GAP_PX = 3

STATE_TO_INT = {
    "complete": 0,
    "missing": 1,
    "ambiguous": 2,
    "stop": 3,
}


def _int_arg(name, value, default):
    if value is None:
        value = default
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer. Exiting.\n") from None
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero. Exiting.\n")
    if value > 20_000:
        raise ValueError(f"{name} must be <= 20000 for resource safety. Exiting.\n")
    return value


def _normalize_mode(mode):
    mode_str = str(mode).lower()
    if mode_str not in VALID_PLOT_MODES:
        valid = ", ".join(sorted(VALID_PLOT_MODES))
        raise ValueError(f"Invalid --mode: {mode}. Choose from {valid}. Exiting.\n")
    return mode_str


def _normalize_plotformat(plotformat, outfile):
    plotformat_str = str(plotformat).lower()
    if plotformat_str == "auto":
        if outfile != "-":
            suffix = Path(outfile).suffix.lower().lstrip(".")
            if suffix in VALID_PLOT_FORMATS:
                return suffix
        return "pdf"
    if plotformat_str not in VALID_PLOT_FORMATS:
        valid = ", ".join(sorted(VALID_PLOT_FORMATS | {"auto"}))
        raise ValueError(
            f"Invalid --format: {plotformat}. Choose from {valid}. Exiting.\n"
        )
    return plotformat_str


def _fmt_count(value):
    return f"{int(value):,}"


def _truncate_text(text, limit=ROW_LABEL_LIMIT):
    text = str(text)
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1] + "…"


def _sequence_labels(records, *, with_bars=False) -> dict[str, str]:
    """Assign each distinct ID one row label, in input order before ranking."""
    # If labels are unique at the narrowest width, they are unique on both axes.
    limit = BAR_LABEL_LIMIT if with_bars else ROW_LABEL_LIMIT
    labels = {record.id: _truncate_text(record.id) for record in records}
    counts = Counter(_truncate_text(label, limit) for label in labels.values())
    number = 0
    for key, label in labels.items():
        short = _truncate_text(label, limit)
        if key == short or counts[short] == 1:
            continue
        # Never reuse a number or take an existing literal or abbreviated label.
        while short in counts:
            number += 1
            labels[key] = _truncate_text(f"{number} {label}")
            short = _truncate_text(labels[key], limit)
    return labels


def _draw_title(fig, title):
    fig.text(
        0.08,
        0.94,
        title,
        fontsize=18,
        fontweight="bold",
        ha="left",
        va="top",
        parse_math=False,
    )


def _compute_sequence_stats(records, threads):
    def worker(record):
        return {
            "seq_id": record.id,
            "ambiguous_codons": sequence_ambiguous_codon_counts(str(record.seq))[0],
        }

    return parallel_map_ordered(items=records, worker=worker, threads=threads)


def _build_summary_text(
    num_sequences, num_sites, kept_sites, removed_sites, min_clean_fraction
):
    return " | ".join(
        [
            f"{_fmt_count(num_sequences)} sequences",
            f"{_fmt_count(num_sites)} codon sites",
            f"{_fmt_count(kept_sites)} kept",
            f"{_fmt_count(removed_sites)} removed",
            f"clean fraction >= {min_clean_fraction:.2f}",
        ]
    )


def _make_site_ticks(num_sites):
    if num_sites <= 0:
        return list()
    if num_sites <= 12:
        return list(range(1, num_sites + 1))
    step = max(1, num_sites // 10)
    ticks = list(range(1, num_sites + 1, step))
    if ticks[-1] != num_sites:
        ticks.append(num_sites)
    return ticks


def _build_state_matrix(records, codontable):
    if len(records) == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    num_sites = len(records[0].seq) // 3
    matrix = np.empty((len(records), num_sites), dtype=np.uint8)
    for row_idx, record in enumerate(records):
        seq = str(record.seq)
        states = codon_states(seq, codontable)
        if states is not None and len(seq) == num_sites * 3:
            matrix[row_idx] = states
            continue
        for site_idx in range(num_sites):
            codon = seq[site_idx * 3 : site_idx * 3 + 3]
            matrix[row_idx, site_idx] = STATE_TO_INT[
                classify_codon(codon=codon, codontable=codontable)
            ]
    return matrix


def _msa_color_for_char(ch):
    ch_upper = str(ch).upper()
    if ch_upper == "A":
        return COL_A
    if ch_upper == "C":
        return COL_C
    if ch_upper == "G":
        return COL_G
    if ch_upper in ("T", "U"):
        return COL_T
    if ch_upper == "N":
        return COL_N
    if ch_upper in ("-", "?", "."):
        return COL_GAP
    return COL_OTHER


def _aa_color_for_char(ch, colors=MUTED):
    ch_upper = str(ch).upper()
    if ch_upper == "*":
        return "#212121"
    if ch_upper == "-":
        return "#b0bec5"
    return colors.get(ch_upper, "#9c89b8")


def _translate_codon_for_msa(codon, codontable, forward_table, stop_codons):
    codon_upper = str(codon).upper()
    if len(codon_upper) != 3:
        return "?"
    if codon_has_missing(codon_upper):
        return "-"
    if analyze_codon(codon_upper, codontable).definite_stop:
        return "*"
    if any(ch not in "ACGT" for ch in codon_upper):
        return "?"
    return forward_table.get(codon_upper, "*" if codon_upper in stop_codons else "?")


def _consensus_nt_for_codons(codons):
    out = list()
    for pos in range(3):
        chars = [codon[pos].upper() for codon in codons if len(codon) == 3]
        informative = [ch for ch in chars if ch not in ("-", "?", ".")]
        if len(informative) == 0:
            out.append("-")
            continue
        counts = Counter(informative)
        out.append(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0])
    return "".join(out)


def _build_msa_summary(records, codontable):
    seq_strings = [str(record.seq).upper() for record in records]
    num_codons = len(seq_strings[0]) // 3 if len(seq_strings) > 0 else 0
    forward_table = get_forward_table(codontable=codontable)
    stop_codons = get_stop_codons(codontable=codontable)
    seq_codons = [
        [seq[codon_idx * 3 : codon_idx * 3 + 3] for codon_idx in range(num_codons)]
        for seq in seq_strings
    ]
    # Resolve each distinct triplet once; rows and site logos share these values.
    translations = {
        codon: _translate_codon_for_msa(
            codon=codon,
            codontable=codontable,
            forward_table=forward_table,
            stop_codons=stop_codons,
        )
        for codon in {codon for row in seq_codons for codon in row}
    }
    concrete_codons = {
        codon
        for codon in translations
        if len(codon) == 3 and all(ch in "ACGT" for ch in codon)
    }
    seq_aas = [[translations[codon] for codon in row] for row in seq_codons]

    consensus_codons = list()
    consensus_aas = list()
    aa_logo_frequencies: list[list[tuple[str, float]]] = []

    for codon_idx in range(num_codons):
        codons = [row[codon_idx] for row in seq_codons]
        valid_codons = [codon for codon in codons if codon in concrete_codons]

        if len(valid_codons) > 0:
            codon_counts = Counter(valid_codons)
            consensus_codon = sorted(
                codon_counts.items(), key=lambda item: (-item[1], item[0])
            )[0][0]
            aa_counts: Counter[str] = Counter()
            for codon, count in codon_counts.items():
                aa_counts[translations[codon]] += count
        else:
            if len(codons) > 0 and all(
                (len(codon) == 3) and all(ch in "-?." for ch in codon.upper())
                for codon in codons
            ):
                consensus_codon = "---"
            else:
                consensus_codon = _consensus_nt_for_codons(codons=codons)
            aa_counts = Counter()

        consensus_codons.append(consensus_codon)
        consensus_aas.append(
            _translate_codon_for_msa(
                codon=consensus_codon,
                codontable=codontable,
                forward_table=forward_table,
                stop_codons=stop_codons,
            )
        )
        aa_total = sum(aa_counts.values())
        if aa_total <= 0:
            aa_logo_frequencies.append(list())
        else:
            aa_logo_frequencies.append(
                [
                    (aa, count / aa_total)
                    for aa, count in sorted(
                        aa_counts.items(), key=lambda item: (item[1], item[0])
                    )
                ]
            )

    return {
        "seq_strings": seq_strings,
        "seq_codons": seq_codons,
        "seq_aas": seq_aas,
        "consensus_codons": consensus_codons,
        "consensus_aas": consensus_aas,
        "aa_logo_frequencies": aa_logo_frequencies,
    }


def _draw_msa_rect(
    ax, x, y, width, height, facecolor, edgecolor="#ffffff", linewidth=0.6
):
    ax.add_patch(
        Rectangle(
            (x, y),
            width,
            height,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
        )
    )


def _draw_logo_letter(ax, letter, x, y, width, height, color):
    if height <= 0:
        return
    text_path = TextPath((0, 0), str(letter), size=1, prop=LOGO_FONT)
    bbox = text_path.get_extents()
    if (bbox.width <= 0) or (bbox.height <= 0):
        return
    width_factor = (1.0 / 3.0) if str(letter).upper() == "I" else 1.0
    usable_width = width * 0.82 * width_factor
    usable_height = height * 0.92
    scale_y = usable_height / bbox.height
    scale_x = usable_width / bbox.width
    draw_width = bbox.width * scale_x
    draw_height = bbox.height * scale_y
    x_left = x + (width - draw_width) / 2.0
    y_top = y + (height - draw_height) / 2.0
    transform = (
        Affine2D()
        .scale(scale_x, -scale_y)
        .translate(x_left - bbox.x0 * scale_x, y_top + bbox.y1 * scale_y)
        + ax.transData
    )
    ax.add_patch(
        PathPatch(
            text_path,
            transform=transform,
            facecolor=color,
            edgecolor="none",
        )
    )


def _draw_centered_box_text(
    ax,
    center_x,
    center_y,
    box_width,
    box_height,
    facecolor,
    text,
    fontsize,
    text_color,
    fontfamily=None,
    fontweight="normal",
    linewidth=0.45,
    ha="center",
):
    _draw_msa_rect(
        ax,
        center_x - (box_width / 2.0),
        center_y - (box_height / 2.0),
        box_width,
        box_height,
        facecolor,
        edgecolor=COL_MSA_BORDER,
        linewidth=linewidth,
    )
    ax.text(
        center_x,
        center_y,
        text,
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontfamily=fontfamily,
        fontweight=fontweight,
        color=text_color,
    )


def _draw_msa_ticks(ax, start, end, wrap, stride, y, layout):
    """Keep both ends, placing regular ticks only where their labels fit."""
    first, last = start // stride + 1, end // stride
    step = (9 if wrap > 18 else 3) // stride
    cell_px = ax.bbox.width * stride / wrap
    digit_px = layout["tick_digit_px"]
    first_half = len(str(first)) * digit_px / 2
    last_left = (last - first) * cell_px - len(str(last)) * digit_px / 2
    # A narrow canvas can cap the grid width even for a one-codon tail.
    # In that case keep the markers centered and face their labels outwards.
    crowded = first < last and round(last_left - first_half) < MSA_TICK_GAP_PX
    overhang = (2 if crowded else 1) * first_half - cell_px / 2
    ax.text(
        -max(0.02, (overhang + MSA_TICK_GAP_PX) / ax.bbox.width),
        y,
        "AA site" if stride == 3 else "NT site",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        fontsize=layout["tick_font_size"],
        color=COL_MSA_SUBTEXT,
    )

    right = 0.0
    for site in (*range(first, last, step), last):
        center = (site - first) * cell_px
        half = len(str(site)) * digit_px / 2
        if first < site < last and (
            round(center - half - right) < MSA_TICK_GAP_PX
            or round(last_left - center - half) < MSA_TICK_GAP_PX
        ):
            continue
        ha = "center"
        if crowded:
            ha = "right" if site == first else "left"
        _draw_centered_box_text(
            ax=ax,
            center_x=(site - first) * stride + (stride - 1) / 2,
            center_y=y,
            box_width=2.52 if stride == 3 else 0.76,
            box_height=layout["tick_box_height"],
            facecolor=COL_MSA_LOGO_BG,
            text=str(site),
            fontsize=layout["tick_font_size"],
            text_color=COL_MSA_SUBTEXT,
            fontfamily=NT_FONT_FAMILY,
            linewidth=0.5,
            ha=ha,
        )
        right = center + half


def _draw_aa_logo(ax, freqs, nt_start, y_top, logo_height, colors):
    logo_box_width = 2.52
    logo_box_left = nt_start + 1.0 - (logo_box_width / 2.0)
    _draw_msa_rect(
        ax,
        logo_box_left,
        y_top,
        logo_box_width,
        logo_height,
        COL_MSA_LOGO_BG,
        edgecolor=COL_MSA_BORDER,
        linewidth=0.6,
    )
    current_bottom = y_top + logo_height
    for aa, freq in freqs:
        letter_height = logo_height * float(freq)
        if letter_height <= 0.02:
            continue
        letter_top = current_bottom - letter_height
        _draw_logo_letter(
            ax,
            aa,
            logo_box_left + 0.10,
            letter_top,
            logo_box_width - 0.20,
            letter_height,
            _aa_color_for_char(aa, colors),
        )
        current_bottom = letter_top


def _draw_sequence_split_row(
    ax,
    codon,
    aa,
    nt_start,
    row_top,
    panel_height,
    aa_font_size,
    codon_font_size,
    colors,
    aa_alpha=0.16,
    draw_panel=True,
):
    panel_top = row_top
    content_top = panel_top + 0.005
    aa_height = 0.18
    codon_gap = 0.005
    codon_height = 0.055
    aa_center_y = content_top + (aa_height / 2.0)
    codon_center_y = content_top + aa_height + codon_gap + (codon_height / 2.0)

    if draw_panel:
        _draw_msa_rect(
            ax,
            nt_start - 0.5,
            panel_top,
            3.0,
            panel_height,
            COL_MSA_ROW_BG,
            edgecolor="none",
            linewidth=0.0,
        )

    color = _aa_color_for_char(aa, colors)
    if colors is CDSKIT or aa not in colors:
        background, foreground = to_rgba(color, alpha=aa_alpha), color
    else:
        background = color
        red, green, blue, _ = to_rgba(color)
        lightness = 0.299 * red + 0.587 * green + 0.114 * blue
        foreground = COL_MSA_TEXT if lightness >= 0.55 else "white"
    _draw_centered_box_text(
        ax=ax,
        center_x=nt_start + 1.0,
        center_y=aa_center_y,
        box_width=2.52,
        box_height=aa_height,
        facecolor=background,
        text=aa,
        fontsize=aa_font_size,
        text_color=foreground,
        fontweight="bold",
        linewidth=0.45,
    )

    codon_text = str(codon).upper()
    for nt_offset, ch in enumerate(codon_text[:3]):
        _draw_centered_box_text(
            ax=ax,
            center_x=nt_start + nt_offset,
            center_y=codon_center_y,
            box_width=0.76,
            box_height=codon_height,
            facecolor=_msa_color_for_char(ch),
            text=ch,
            fontsize=codon_font_size,
            text_color=COL_MSA_TEXT,
            fontfamily=NT_FONT_FAMILY,
            linewidth=0.35,
        )


def _get_msa_block_layout(num_records):
    top_gap = 0.02
    tick_box_height = 0.22
    tick_row_height = 0.23
    tick_gap = 0.012
    section_gap = 0.014
    logo_bottom_gap = 0.012
    consensus_panel_height = 0.245
    logo_height = 2.05 / 3.0
    row_panel_height = 0.24
    row_step = row_panel_height
    bottom_gap = 0.01
    aa_tick_top = top_gap
    nt_tick_top = aa_tick_top + tick_row_height + tick_gap
    consensus_top = nt_tick_top + tick_row_height + tick_gap
    logo_y_top = consensus_top + consensus_panel_height + section_gap
    seq_y_start = logo_y_top + logo_height + logo_bottom_gap
    content_bottom = seq_y_start + (num_records * row_step)
    return {
        "top_gap": top_gap,
        "tick_box_height": tick_box_height,
        "tick_row_height": tick_row_height,
        "tick_gap": tick_gap,
        "section_gap": section_gap,
        "logo_bottom_gap": logo_bottom_gap,
        "consensus_panel_height": consensus_panel_height,
        "logo_height": logo_height,
        "row_panel_height": row_panel_height,
        "row_step": row_step,
        "bottom_gap": bottom_gap,
        "aa_tick_top": aa_tick_top,
        "nt_tick_top": nt_tick_top,
        "consensus_top": consensus_top,
        "logo_y_top": logo_y_top,
        "seq_y_start": seq_y_start,
        "content_bottom": content_bottom,
        "total_height": content_bottom + bottom_gap,
    }


def _draw_msa_block(
    ax, labels, msa_summary, start, end, wrap, font_size, y_offset, layout, colors
):
    block_len = end - start
    block_codons = block_len // 3
    start_codon = start // 3
    tick_box_height = layout["tick_box_height"]
    consensus_panel_height = layout["consensus_panel_height"]
    logo_height = layout["logo_height"]
    row_panel_height = layout["row_panel_height"]
    row_step = layout["row_step"]
    aa_tick_y = y_offset + layout["aa_tick_top"] + (tick_box_height / 2.0)
    nt_tick_y = y_offset + layout["nt_tick_top"] + (tick_box_height / 2.0)
    consensus_top = y_offset + layout["consensus_top"]
    consensus_y_center = consensus_top + (consensus_panel_height / 2.0)
    logo_y_top = y_offset + layout["logo_y_top"]
    seq_y_start = y_offset + layout["seq_y_start"]
    block_bottom = y_offset + layout["content_bottom"]

    consensus_aa_font_size = max(font_size - 0.4, 5)
    consensus_codon_font_size = max(font_size * 0.46, 4)
    if block_codons > 0:
        _draw_msa_rect(
            ax,
            -0.5,
            consensus_top,
            float(block_len),
            consensus_panel_height,
            COL_MSA_ROW_BG,
            edgecolor="none",
            linewidth=0.0,
        )
    for codon_offset in range(block_codons):
        nt_start = codon_offset * 3
        abs_codon_idx = start_codon + codon_offset
        _draw_sequence_split_row(
            ax=ax,
            codon=msa_summary["consensus_codons"][abs_codon_idx],
            aa=msa_summary["consensus_aas"][abs_codon_idx],
            nt_start=nt_start,
            row_top=consensus_top,
            panel_height=consensus_panel_height,
            aa_font_size=consensus_aa_font_size,
            codon_font_size=consensus_codon_font_size,
            colors=colors,
            aa_alpha=0.18,
            draw_panel=False,
        )
        _draw_aa_logo(
            ax=ax,
            freqs=msa_summary["aa_logo_frequencies"][abs_codon_idx],
            nt_start=nt_start,
            y_top=logo_y_top,
            logo_height=logo_height,
            colors=colors,
        )

    aa_font_size = max(font_size - 0.6, 5)
    codon_font_size = max(font_size * 0.42, 4)
    for row_idx in range(len(labels)):
        row_top = seq_y_start + row_idx * row_step
        if block_codons > 0:
            _draw_msa_rect(
                ax,
                -0.5,
                row_top,
                float(block_len),
                row_panel_height,
                COL_MSA_ROW_BG,
                edgecolor="none",
                linewidth=0.0,
            )
        for codon_offset in range(block_codons):
            nt_start = codon_offset * 3
            abs_codon_idx = start_codon + codon_offset
            _draw_sequence_split_row(
                ax=ax,
                codon=msa_summary["seq_codons"][row_idx][abs_codon_idx],
                aa=msa_summary["seq_aas"][row_idx][abs_codon_idx],
                nt_start=nt_start,
                row_top=row_top,
                panel_height=row_panel_height,
                aa_font_size=aa_font_size,
                codon_font_size=codon_font_size,
                colors=colors,
                draw_panel=False,
            )

    for rel_idx in range(0, wrap + 1, 3):
        x_pos = rel_idx - 0.5
        ax.plot(
            [x_pos, x_pos],
            [y_offset + layout["aa_tick_top"], block_bottom],
            color=COL_MSA_BORDER,
            linewidth=1.1,
            zorder=0,
        )

    _draw_msa_ticks(ax, start, end, wrap, 3, aa_tick_y, layout)
    _draw_msa_ticks(ax, start, end, wrap, 1, nt_tick_y, layout)

    y_transform = ax.get_yaxis_transform()
    ax.text(
        -0.02,
        consensus_y_center,
        "Consensus",
        transform=y_transform,
        ha="right",
        va="center",
        fontsize=font_size,
        clip_on=False,
        color=COL_MSA_TEXT,
    )
    ax.text(
        -0.02,
        logo_y_top + (logo_height / 2.0),
        "AA frequency",
        transform=y_transform,
        ha="right",
        va="center",
        fontsize=font_size,
        clip_on=False,
        color=COL_MSA_TEXT,
    )
    for row_idx, label in enumerate(labels):
        ax.text(
            -0.02,
            seq_y_start + row_idx * row_step + (row_panel_height / 2.0),
            label,
            transform=y_transform,
            ha="right",
            va="center",
            fontsize=font_size,
            clip_on=False,
            parse_math=False,
        )


def _serialize_figure(fig, plotformat):
    if plotformat == "svg":
        FigureCanvasSVG(fig)
        text_buffer = io.StringIO()
        with matplotlib.rc_context({"svg.fonttype": "none"}):
            fig.savefig(text_buffer, format="svg", metadata={"Date": None})
        return text_buffer.getvalue()
    binary_buffer = io.BytesIO()
    fig.savefig(binary_buffer, format=plotformat, metadata={"Date": None})
    return binary_buffer.getvalue()


def _write_serialized_plot(payload, outfile, plotformat):
    if outfile == "-":
        if plotformat == "svg":
            sys.stdout.write(payload)
            if not payload.endswith("\n"):
                sys.stdout.write("\n")
        else:
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()
        return
    if plotformat == "svg":
        with atomic_text_writer(outfile, encoding="utf-8") as f:
            f.write(payload)
            if not payload.endswith("\n"):
                f.write("\n")
        return
    with atomic_output_path(outfile) as temporary:
        with open(temporary, "wb") as f:
            f.write(payload)


class _LabelMetrics(RendererAgg):
    """Measure labels without drawing the figure, allowing for PNG font hinting."""

    def __init__(self, figure):
        super().__init__(1, 1, figure.dpi)
        self.vector = TextToPath()

    def get_text_width_height_descent(self, s, prop, ismath):
        width, height, descent = super().get_text_width_height_descent(s, prop, ismath)
        points, _, _ = self.vector.get_text_width_height_descent(s, prop, ismath)
        return max(width, self.points_to_pixels(points)), height, descent


def _y_label_space(ax, renderer, available):
    """Include the tick padding and the vertical axis title in the margin."""
    box = ax.yaxis.get_tightbbox(renderer)
    if box is None:
        return 0
    space = ax.bbox.x0 - box.x0 + 8
    ticks = ax.get_yticklabels()
    if space > available and ticks:
        # On a narrow canvas, scale only the tick text, not the axis title.
        widest = max(t.get_window_extent(renderer).width for t in ticks)
        if widest:
            scale = 1 - (space - available) / widest
            # Round down to whole pixels before Agg applies font hinting.
            pixel = 72 / ax.figure.dpi
            size = ticks[0].get_fontsize() * scale
            ax.tick_params(axis="y", labelsize=max(1, (size // pixel) * pixel))
    return min(space, available)


def _fit_panel_labels(main_ax, strip_ax, bar_ax):
    # Keep the original panel positions whenever the labels already fit.
    width = main_ax.figure.bbox.width
    renderer = _LabelMetrics(main_ax.figure)
    left, right = main_ax.bbox.intervalx
    left = max(left, _y_label_space(main_ax, renderer, 0.42 * width))
    if bar_ax is not None:
        available = bar_ax.bbox.x0 - left
        gap = _y_label_space(bar_ax, renderer, 0.75 * available)
        right = min(right, bar_ax.bbox.x0 - gap)
    for ax in (main_ax, strip_ax):
        pos = ax.get_position()
        ax.set_position([left / width, pos.y0, (right - left) / width, pos.height])


def _plot_ambiguous_bar_chart(ax, records, top_n, title, labels):
    if (top_n <= 0) or (len(records) == 0):
        ax.axis("off")
        return
    top_records = sorted(
        records, key=lambda item: (-item["ambiguous_codons"], item["seq_id"])
    )[:top_n]
    if len(top_records) == 0:
        ax.axis("off")
        return
    counts = np.array(
        [record["ambiguous_codons"] for record in top_records], dtype=float
    )
    bar_labels = [
        _truncate_text(labels[record["seq_id"]], BAR_LABEL_LIMIT)
        for record in top_records
    ]
    ypos = np.arange(len(top_records))
    ax.barh(ypos, counts, color=COL_BAR, edgecolor=COL_BAR_EDGE, linewidth=1.0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(bar_labels, parse_math=False)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Ambiguous codons")
    ax.grid(axis="x", color="#dfe5ea", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    maximum = max(1.0, counts[0])
    offset = 0.03 * maximum
    for y, count in zip(ypos, counts, strict=False):
        ax.text(
            count + offset,
            y,
            str(int(count)),
            va="center",
            ha="left",
            fontsize=9,
        )
    # Reserve the width of the printed counts inside the right spine.
    renderer = _LabelMetrics(ax.figure)
    count_width = max(t.get_window_extent(renderer).width for t in ax.texts)
    fraction = max(0.5, 1 - (count_width + 6) / ax.bbox.width)
    ax.set_xlim(0, (maximum + offset) / fraction)


def _build_summary_figure(records, site_summaries, kept_sites, ambiguous_by_seq, args):
    width = _int_arg("--width", getattr(args, "width", DEFAULT_WIDTH), DEFAULT_WIDTH)
    height = _int_arg(
        "--height", getattr(args, "height", DEFAULT_HEIGHT), DEFAULT_HEIGHT
    )
    top_n = _nonnegative_int_arg("--top_n", getattr(args, "top_n", 0), 0)
    title = getattr(args, "title", "") or "cdskit plot"
    min_clean_fraction = validate_fraction(
        name="--min_clean_fraction",
        value=getattr(args, "min_clean_fraction", 0.5),
    )

    num_sequences = len(records)
    num_sites = len(site_summaries)
    removed_sites = num_sites - len(kept_sites)
    summary_text = _build_summary_text(
        num_sequences=num_sequences,
        num_sites=num_sites,
        kept_sites=len(kept_sites),
        removed_sites=removed_sites,
        min_clean_fraction=min_clean_fraction,
    )

    show_bar_chart = (top_n > 0) and (len(ambiguous_by_seq) > 0)
    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor="white")
    grid_kwargs = {
        "left": 0.08,
        "right": 0.97,
        "top": 0.84,
        "bottom": 0.12,
        "hspace": 0.12,
        "height_ratios": [4.0, 0.35],
    }
    if show_bar_chart:
        gs = fig.add_gridspec(2, 2, width_ratios=[3.8, 1.4], wspace=0.28, **grid_kwargs)
        bar_ax = fig.add_subplot(gs[:, 1])
    else:
        gs = fig.add_gridspec(2, 1, **grid_kwargs)
        bar_ax = None

    main_ax = fig.add_subplot(gs[0, 0])
    strip_ax = fig.add_subplot(gs[1, 0], sharex=main_ax)

    _draw_title(fig, title)
    fig.text(
        0.08, 0.90, summary_text, fontsize=10, ha="left", va="top", color="#607d8b"
    )

    legend_handles = [
        Line2D([0], [0], color=COL_CLEAN, linewidth=2.2, label="clean fraction"),
        Line2D(
            [0],
            [0],
            color=COL_THRESHOLD,
            linewidth=1.2,
            linestyle="--",
            label="threshold",
        ),
        Line2D(
            [0],
            [0],
            color=COL_STOP,
            marker="v",
            linestyle="None",
            markersize=6,
            label="stop codon",
        ),
        Patch(facecolor=COL_KEEP, edgecolor="none", label="kept"),
        Patch(facecolor=COL_REMOVE, edgecolor="none", label="removed"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.945),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    if num_sites == 0:
        main_ax.text(
            0.5,
            0.5,
            "No codon sites detected.",
            ha="center",
            va="center",
            transform=main_ax.transAxes,
        )
        main_ax.set_axis_off()
        strip_ax.set_axis_off()
    else:
        x = np.arange(1, num_sites + 1)
        clean_values = np.array(
            [site["clean_fraction"] for site in site_summaries], dtype=float
        )
        stop_positions = x[[site["stop_codons"] > 0 for site in site_summaries]]
        keep_mask = np.zeros((1, num_sites), dtype=np.uint8)
        keep_mask[0, kept_sites] = 1

        main_ax.plot(x, clean_values, color=COL_CLEAN, linewidth=2.2)
        main_ax.axhline(
            min_clean_fraction, color=COL_THRESHOLD, linewidth=1.2, linestyle="--"
        )
        if len(stop_positions) > 0:
            main_ax.scatter(
                stop_positions,
                np.full(len(stop_positions), 1.04),
                color=COL_STOP,
                marker="v",
                s=32,
                zorder=4,
            )
        main_ax.set_xlim(0.5, num_sites + 0.5)
        main_ax.set_ylim(-0.02, 1.08)
        main_ax.set_ylabel("Fraction")
        main_ax.set_title("Clean fraction by codon site", fontsize=12)
        main_ax.grid(color="#dfe5ea", linewidth=0.8, alpha=0.8)
        main_ax.set_axisbelow(True)
        main_ax.tick_params(axis="x", labelbottom=False)

        strip_ax.imshow(
            keep_mask,
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap([COL_REMOVE, COL_KEEP]),
            vmin=0,
            vmax=1,
            extent=(0.5, num_sites + 0.5, 0.0, 1.0),
        )
        strip_ax.set_yticks([])
        strip_ax.set_xlabel("Codon site")
        strip_ax.set_title("keep/remove strip", fontsize=10, pad=4)
        strip_ax.set_xlim(0.5, num_sites + 0.5)
        strip_ax.set_xticks(_make_site_ticks(num_sites))
        strip_ax.grid(False)

    if bar_ax is not None:
        _plot_ambiguous_bar_chart(
            bar_ax,
            ambiguous_by_seq,
            top_n,
            "Top ambiguous sequences",
            _sequence_labels(records, with_bars=True),
        )
        _fit_panel_labels(main_ax, strip_ax, bar_ax)

    return fig


def _build_map_figure(records, summary, args):
    width = _int_arg("--width", getattr(args, "width", DEFAULT_WIDTH), DEFAULT_WIDTH)
    base_height = _int_arg(
        "--height", getattr(args, "height", DEFAULT_HEIGHT), DEFAULT_HEIGHT
    )
    row_height = _int_arg(
        "--row_height",
        getattr(args, "row_height", DEFAULT_ROW_HEIGHT),
        DEFAULT_ROW_HEIGHT,
    )
    label_width = _int_arg(
        "--label_width",
        getattr(args, "label_width", DEFAULT_LABEL_WIDTH),
        DEFAULT_LABEL_WIDTH,
    )
    top_n = _nonnegative_int_arg("--top_n", getattr(args, "top_n", 0), 0)
    title = getattr(args, "title", "") or "cdskit plot (map)"

    num_records = len(records)
    num_sites = len(summary["site_summaries"])
    height = max(base_height, 180 + max(1, num_records) * row_height)
    if height > 20_000:
        raise ValueError("Rendered map height exceeds the 20,000 pixel safety limit.")
    left_margin = min(0.42, max(0.12, label_width / max(1.0, float(width))))
    show_bar_chart = (top_n > 0) and (len(summary["sequence_ambiguous_counts"]) > 0)
    labels = _sequence_labels(records, with_bars=show_bar_chart)

    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor="white")
    grid_kwargs = {
        "left": left_margin,
        "right": 0.97,
        "top": 0.82,
        "bottom": 0.10,
        "hspace": 0.10,
        "height_ratios": [4.0, 0.35],
    }
    if show_bar_chart:
        gs = fig.add_gridspec(
            2, 2, width_ratios=[4.0, 1.35], wspace=0.28, **grid_kwargs
        )
        bar_ax = fig.add_subplot(gs[:, 1])
    else:
        gs = fig.add_gridspec(2, 1, **grid_kwargs)
        bar_ax = None

    map_ax = fig.add_subplot(gs[0, 0])
    strip_ax = fig.add_subplot(gs[1, 0], sharex=map_ax)

    _draw_title(fig, title)
    fig.text(
        0.08,
        0.90,
        (
            f"Sequences: {num_records} | Codon sites: {num_sites} | "
            f"Kept sites: {len(summary['kept_sites'])} | Removed sites: {num_sites - len(summary['kept_sites'])}"
        ),
        fontsize=10,
        ha="left",
        va="top",
        color="#607d8b",
    )
    fig.text(
        0.08,
        0.87,
        f"Threshold: clean fraction >= {getattr(args, 'min_clean_fraction', 0.5):.2f}",
        fontsize=10,
        ha="left",
        va="top",
        color="#607d8b",
    )

    legend_handles = [
        Patch(facecolor=COL_COMPLETE, edgecolor="none", label="complete"),
        Patch(facecolor=COL_MISSING, edgecolor="none", label="missing"),
        Patch(facecolor=COL_AMBIGUOUS, edgecolor="none", label="ambiguous"),
        Patch(facecolor=COL_STOP, edgecolor="none", label="stop"),
        Patch(facecolor=COL_KEEP, edgecolor="none", label="keep"),
        Patch(facecolor=COL_REMOVE, edgecolor="none", label="remove"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.945),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    if (num_records == 0) or (num_sites == 0):
        map_ax.text(
            0.5,
            0.5,
            "No sequences to draw",
            ha="center",
            va="center",
            transform=map_ax.transAxes,
        )
        map_ax.set_axis_off()
        strip_ax.set_axis_off()
    else:
        state_matrix = _build_state_matrix(records=records, codontable=args.codontable)
        keep_mask = np.zeros((1, num_sites), dtype=np.uint8)
        keep_mask[0, summary["kept_sites"]] = 1
        site_ticks = _make_site_ticks(num_sites)
        tick_positions = [tick - 1 for tick in site_ticks]
        cmap = ListedColormap([COL_COMPLETE, COL_MISSING, COL_AMBIGUOUS, COL_STOP])
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

        map_ax.imshow(
            state_matrix, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm
        )
        map_ax.set_xlim(-0.5, num_sites - 0.5)
        map_ax.set_ylabel("Sequence")
        map_ax.set_yticks(np.arange(num_records))
        map_ax.set_yticklabels([labels[r.id] for r in records], parse_math=False)
        map_ax.set_title("Codon-state alignment map", fontsize=12)
        map_ax.tick_params(axis="x", labelbottom=False)

        strip_ax.imshow(
            keep_mask,
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap([COL_REMOVE, COL_KEEP]),
            vmin=0,
            vmax=1,
            extent=(-0.5, num_sites - 0.5, 0.0, 1.0),
        )
        strip_ax.set_yticks([])
        strip_ax.set_xlabel("Codon site")
        strip_ax.set_title("keep/remove strip", fontsize=10, pad=4)
        strip_ax.set_xlim(-0.5, num_sites - 0.5)
        strip_ax.set_xticks(tick_positions)
        strip_ax.set_xticklabels([str(tick) for tick in site_ticks])

    if bar_ax is not None:
        top_records = [
            {"seq_id": seq_id, "ambiguous_codons": count}
            for seq_id, count in summary["sequence_ambiguous_counts"]
        ]
        _plot_ambiguous_bar_chart(
            bar_ax, top_records, top_n, "Top ambiguous codon counts", labels
        )
    _fit_panel_labels(map_ax, strip_ax, bar_ax)

    return fig


def _build_msa_figure(records, args):
    colors = get_aa_palette(getattr(args, "aa_palette", None))
    width = _int_arg("--width", getattr(args, "width", DEFAULT_WIDTH), DEFAULT_WIDTH)
    base_height = _int_arg(
        "--height", getattr(args, "height", DEFAULT_HEIGHT), DEFAULT_HEIGHT
    )
    row_height = _int_arg(
        "--row_height",
        getattr(args, "row_height", DEFAULT_ROW_HEIGHT),
        DEFAULT_ROW_HEIGHT,
    )
    label_width = _int_arg(
        "--label_width",
        getattr(args, "label_width", DEFAULT_LABEL_WIDTH),
        DEFAULT_LABEL_WIDTH,
    )
    wrap = _int_arg("--wrap", getattr(args, "wrap", DEFAULT_WRAP), DEFAULT_WRAP)
    title = getattr(args, "title", "") or "cdskit plot (msa)"
    if wrap % 3 != 0:
        raise ValueError(
            "--wrap must be a multiple of three when --mode=msa. Exiting.\n"
        )

    num_records = len(records)
    num_sites = len(records[0].seq) if len(records) > 0 else 0
    msa_summary = _build_msa_summary(records=records, codontable=args.codontable)
    num_blocks = max(1, (num_sites + wrap - 1) // wrap) if num_sites > 0 else 1
    font_size = max(5, min(11, row_height * 0.48))
    block_layout = _get_msa_block_layout(num_records=num_records)
    block_gap = 0.14
    total_msa_height = (num_blocks * block_layout["total_height"]) + (
        max(0, num_blocks - 1) * block_gap
    )
    unit_px = max(
        38.0, (float(row_height) / max(0.01, block_layout["row_panel_height"])) * 0.56
    )
    height = max(base_height, 130 + int(total_msa_height * unit_px))
    if height > 20_000:
        raise ValueError("Rendered MSA height exceeds the 20,000 pixel safety limit.")
    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor="white")
    labels = _sequence_labels(records)
    renderer = _LabelMetrics(fig)
    font = FontProperties(size=font_size)
    widest = max(
        renderer.get_text_width_height_descent(text, font, False)[0]
        for text in ("AA frequency", *labels.values())
    )
    # Repeated blocks can leave less than a full line of text per tick row.
    grid_height = 0.77
    tick_height_px = (
        height * grid_height * block_layout["tick_box_height"] / total_msa_height
    )
    tick_size = max(5, min(font_size - 1, tick_height_px * 72 / fig.dpi))
    tick_font = FontProperties(family=NT_FONT_FAMILY, size=tick_size)
    digit_px = renderer.get_text_width_height_descent("0", tick_font, False)[0]
    block_layout.update(tick_font_size=tick_size, tick_digit_px=digit_px)

    # Preserve the last two NT ticks on short wraps. Otherwise only the
    # endpoints of the shortest block need to fit at the same cell scale.
    tail = num_sites % wrap or wrap
    nt_span = 2 if wrap <= 18 else tail - 1
    tick_px = len(str(num_sites)) * digit_px
    cell_width = max(6.0, font_size * 0.58, (tick_px + MSA_TICK_GAP_PX) / nt_span)
    if tail > 3:
        aa_tick_px = len(str(num_sites // 3)) * digit_px
        cell_width = max(cell_width, (aa_tick_px + MSA_TICK_GAP_PX) / (tail - 3))
    desired_width = wrap * cell_width

    right_margin = min(0.1, max(0.02, (tick_px / 2 + MSA_TICK_GAP_PX) / width))
    left_margin = min(0.42, max(0.14, label_width / width))
    # The right-aligned labels sit 2% of the block width before its first cell.
    label_gap = 0.02 * min(desired_width, width * (1 - right_margin - left_margin))
    left_margin = max(left_margin, min(0.8, (widest + label_gap + 8) / width))
    grid_width = min(1 - right_margin - left_margin, desired_width / width)
    msa_ax = fig.add_axes((left_margin, 0.06, grid_width, grid_height))

    _draw_title(fig, title)
    fig.text(
        0.08,
        0.90,
        f"{_fmt_count(num_records)} sequences | {_fmt_count(num_sites)} sites | wrap {wrap}",
        fontsize=10,
        ha="left",
        va="top",
        color="#607d8b",
    )
    fig.text(
        0.08,
        0.87,
        "Consensus codon and amino acid plus per-codon amino-acid frequency logo.",
        fontsize=10,
        ha="left",
        va="top",
        color="#607d8b",
    )

    legend_handles = [
        Patch(facecolor=COL_A, edgecolor="none", label="A"),
        Patch(facecolor=COL_C, edgecolor="none", label="C"),
        Patch(facecolor=COL_G, edgecolor="none", label="G"),
        Patch(facecolor=COL_T, edgecolor="none", label="T"),
        Patch(facecolor=COL_N, edgecolor="none", label="N"),
        Patch(facecolor=COL_GAP, edgecolor="#d0d7de", label="gap/missing"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.945),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    if (num_records == 0) or (num_sites == 0):
        msa_ax.text(
            0.5,
            0.5,
            "No sequences to draw",
            ha="center",
            va="center",
            transform=msa_ax.transAxes,
        )
        msa_ax.set_axis_off()
        return fig

    msa_ax.set_xlim(-0.5, wrap - 0.5)
    msa_ax.set_ylim(total_msa_height, 0.0)
    msa_ax.set_xticks([])
    msa_ax.set_yticks([])
    msa_ax.set_frame_on(False)

    row_labels = [labels[record.id] for record in records]
    for block_idx in range(num_blocks):
        start = block_idx * wrap
        end = min(num_sites, start + wrap)
        _draw_msa_block(
            ax=msa_ax,
            labels=row_labels,
            msa_summary=msa_summary,
            start=start,
            end=end,
            wrap=wrap,
            font_size=font_size,
            y_offset=block_idx * (block_layout["total_height"] + block_gap),
            layout=block_layout,
            colors=colors,
        )

    return fig


def plot_main(args):
    mode = _normalize_mode(getattr(args, "mode", "summary"))
    outfile = getattr(args, "outfile", "-")
    plotformat = _normalize_plotformat(
        getattr(args, "plotformat", "auto"), outfile=outfile
    )
    records = read_seqs(seqfile=args.seqfile, seqformat=args.inseqformat)
    threads = resolve_threads(getattr(args, "threads", 1))
    protein = getattr(args, "seq_type", "dna") in ("aa", "protein")
    if protein and mode == "msa":
        from cdskit.protein_plot import protein_msa

        stop_if_not_aligned(records)
        dimensions = {
            key: _int_arg("--" + key, getattr(args, key, None), default)
            for key, default in (
                ("width", DEFAULT_WIDTH),
                ("height", DEFAULT_HEIGHT),
                ("label_width", DEFAULT_LABEL_WIDTH),
                ("row_height", 14),
                ("wrap", DEFAULT_WRAP),
            )
        }
        payload = protein_msa(
            records, args, plotformat, _serialize_figure, **dimensions
        )
        _write_serialized_plot(payload, outfile, plotformat)
        return payload
    if mode != "msa" and getattr(args, "aa_palette", None) is not None:
        raise ValueError("--aa_palette requires --mode msa.")
    if protein or any(
        getattr(args, name, None)
        for name in (
            "posterior_file",
            "reference",
            "highlight_sites",
            "hide_all_gap",
        )
    ):
        raise ValueError(
            "Protein alignment options require --mode msa --seq_type protein."
        )
    stop_if_not_dna(records=records, label="--seq_file")
    stop_if_not_aligned(records=records)
    stop_if_not_multiple_of_three(records=records)
    stop_if_invalid_codontable(args.codontable)
    min_clean_fraction = validate_fraction(
        name="--min_clean_fraction",
        value=getattr(args, "min_clean_fraction", 0.5),
    )
    _ = _nonnegative_int_arg("--top_n", getattr(args, "top_n", 0), 0)

    if mode == "map":
        map_args = copy.copy(args)
        if getattr(map_args, "title", "") in ("", None):
            map_args.title = "cdskit plot (map)"
        summary = summarize_draw(
            records=records,
            codontable=args.codontable,
            min_clean_fraction=min_clean_fraction,
        )
        fig = _build_map_figure(records=records, summary=summary, args=map_args)
        payload = _serialize_figure(fig=fig, plotformat=plotformat)
        _write_serialized_plot(payload=payload, outfile=outfile, plotformat=plotformat)
        return payload

    if mode == "msa":
        msa_args = copy.copy(args)
        if getattr(msa_args, "title", "") in ("", None):
            msa_args.title = "cdskit plot (msa)"
        fig = _build_msa_figure(records=records, args=msa_args)
        payload = _serialize_figure(fig=fig, plotformat=plotformat)
        _write_serialized_plot(payload=payload, outfile=outfile, plotformat=plotformat)
        return payload

    seq_strings = [str(record.seq) for record in records]
    site_summaries = summarize_codon_sites(seq_strings, args.codontable)
    kept_sites = choose_kept_codon_sites(
        site_summaries=site_summaries,
        num_sequences=len(records),
        min_clean_fraction=min_clean_fraction,
    )
    ambiguous_by_seq = _compute_sequence_stats(records=records, threads=threads)
    fig = _build_summary_figure(
        records=records,
        site_summaries=site_summaries,
        kept_sites=kept_sites,
        ambiguous_by_seq=ambiguous_by_seq,
        args=args,
    )
    payload = _serialize_figure(fig=fig, plotformat=plotformat)
    _write_serialized_plot(payload=payload, outfile=outfile, plotformat=plotformat)
    return payload
