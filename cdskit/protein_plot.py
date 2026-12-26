"""Protein MSA with per-residue marginal posterior bars."""

from collections import Counter
import csv
import io
import math
from typing import NamedTuple

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import matplotlib.patheffects as effects
from matplotlib.textpath import TextToPath

from cdskit.aa_colors import CDSKIT, MUTED, VIVID, get_aa_palette
from cdskit.alignment_io import GAPS, validate_alphabet
from cdskit.asr import AA, PP
from cdskit.sequence_io import open_text
from cdskit.tsvio import validate_fieldnames

OTHER = "#c9d0da"
INK = "#16273b"
ACCENT = "#a33a00"
FONT = "DejaVu Sans Mono"
DPI = 100


def _cell_metrics(row_height):
    """Fit the monospaced glyph and a little space on either side."""
    size = 9 * row_height / 14
    font = FontProperties(family=FONT, weight="bold", size=size)
    advance, _, _ = TextToPath().get_text_width_height_descent("M", font, False)
    return size, round(advance * DPI / 72 + 0.18 * row_height)


def _outline(colors):
    width = 1.5 if colors is VIVID else 0.55
    return [effects.withStroke(linewidth=width, foreground="white")]


def _fill_alpha(colors):
    return 0.32 if colors is CDSKIT else 1


def _display_names(sequences):
    labels = [k if len(k) <= 24 else k[:13] + "…" + k[-8:] for k in sequences]
    counts = Counter(labels)
    for i, key in enumerate(sequences):
        # Only number shortened IDs that collide. Keep short IDs literal.
        if labels[i] != key and counts[labels[i]] > 1:
            labels[i] = f"{i + 1} {labels[i][:17]}"
            while labels[i] in counts:
                labels[i] = "#" + labels[i]
    return labels


def _posteriors(path, sequences):
    if not path:
        return {}
    width = len(next(iter(sequences.values())))
    matrices = {}
    with open_text(path, newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader, [])
        validate_fieldnames(
            header, path, ["sequence", "site", "residue", "mask_reason", *PP]
        )
        seq_idx, site_idx, aa_idx, mask_idx = (
            header.index(k) for k in ("sequence", "site", "residue", "mask_reason")
        )
        indices = [header.index(k) for k in PP]
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"Wrong number of posterior fields on line {reader.line_num}."
                )
            key = row[seq_idx]
            if key not in sequences:
                raise ValueError(f"Posterior ID absent from alignment: {key}")
            if key not in matrices:
                matrices[key] = np.full((width, 20), np.nan)
            column = int(row[site_idx]) - 1
            if not 0 <= column < width or not np.isnan(matrices[key][column, 0]):
                raise ValueError(f"Invalid or duplicate posterior site for {key}.")
            pp = matrices[key][column]
            pp[:] = [row[i] for i in indices]
            residue = sequences[key][column]
            masked = bool(row[mask_idx])
            if np.isnan(pp[0]):
                raise ValueError(f"Invalid posterior for {key} at site {column + 1}.")
            if (
                row[aa_idx] != residue
                or masked != (residue == "-")
                or (not masked and residue != AA[pp.argmax()])
            ):
                raise ValueError(
                    f"Posterior and alignment disagree for {key} at site {column + 1}."
                )
    if not matrices or any(np.isnan(p).any() for p in matrices.values()):
        raise ValueError("Incomplete posterior site coverage.")
    for key, matrix in matrices.items():
        totals = matrix.sum(axis=1)
        gaps = np.frombuffer(sequences[key].encode("ascii"), dtype="S1") == b"-"
        invalid = ((matrix < 0) | (matrix > 1)).any(axis=1)
        invalid |= (abs(totals - 1) > 0.001) & ~(gaps & (totals == 0))
        if invalid.any():
            raise ValueError(
                f"Invalid posterior for {key} at site {np.flatnonzero(invalid)[0] + 1}."
            )
        np.divide(matrix, totals[:, None], out=matrix, where=totals[:, None] != 0)
    return matrices


def _coordinates(sequences, args):
    width = len(next(iter(sequences.values())))
    if args.reference and args.reference not in sequences:
        raise ValueError(f"Missing reference ID: {args.reference}")
    ref = sequences[args.reference] if args.reference else "X" * width
    coords = {
        i: p for p, i in enumerate((i for i, c in enumerate(ref) if c not in "-."), 1)
    }
    targets = (
        {int(v) for v in args.highlight_sites.split(",")}
        if args.highlight_sites
        else set()
    )
    if targets.difference(coords.values()):
        raise ValueError("Highlight position outside reference sequence.")
    columns = [
        i
        for i in range(width)
        if not args.hide_all_gap or any(s[i] not in "-." for s in sequences.values())
    ]
    if not columns:
        raise ValueError("No visible protein columns.")
    if targets.difference(coords.get(i) for i in columns):
        raise ValueError("A highlighted column would be hidden.")
    return coords, targets, columns


class _Tick(NamedTuple):
    x: int
    level: int
    marked: bool
    half_width: float


def _text_width(text, size, weight="bold"):
    font = FontProperties(weight=weight, size=size)
    advance, _, _ = TextToPath().get_text_width_height_descent(text, font, False)
    return advance * DPI / 72


def _ticks(columns, previous, coords, targets, digit_width):
    marked = {x for x, i in enumerate(columns) if coords.get(i) in targets}
    ticks = marked | {
        x for x in range(0, len(columns), 10) if marked.isdisjoint(range(x - 3, x + 4))
    }
    # A highlight can displace a regular tick, but a jump needs its own label.
    for x, i in enumerate(columns):
        if i != previous + 1:
            ticks.update((0, x))
        previous = i
    if not any(columns[x] in coords for x in ticks):
        # All regular ticks can land in gaps of the reference.
        for x, i in enumerate(columns):
            if i in coords:
                ticks.add(x)
                break

    # Place each label on the first free line, in cell units. The MSA
    # coordinate has at least as many digits as its reference coordinate.
    edges: list[float] = []
    for x in sorted(ticks):
        half = len(str(columns[x] + 1)) * digit_width / 2
        level = next((j for j, edge in enumerate(edges) if edge < x - half), len(edges))
        if level == len(edges):
            edges.append(0)
        edges[level] = x + half
        yield _Tick(x, level, x in marked, half)


def _segments(pp, colors=MUTED):
    order = np.argsort(-pp, kind="stable")
    keep = [i for i in order if pp[i] >= 0.02]
    for i in keep:
        yield colors[AA[i]], float(pp[i])
    other = pp[pp < 0.02].sum()
    if other > 0:
        yield OTHER, float(other)


def _cell(ax, x, y, residue, pp, size, colors, bars, fills):
    if residue in "-.":
        if pp is not None:
            ax.add_patch(
                Rectangle(
                    (x, y),
                    1,
                    1,
                    facecolor="#f0f3f6",
                    edgecolor="#cbd3db",
                    lw=0,
                    hatch="///",
                )
            )
        ax.text(
            x + 0.5,
            y + 0.5,
            "-",
            ha="center",
            va="center",
            color="#657384",
            fontsize=size,
        )
        return
    segments = (
        _segments(pp, colors) if pp is not None else [(colors.get(residue, OTHER), 1)]
    )
    bottom = y + 1
    previous = None
    for color, fraction in segments:
        # Keep adjacent probabilities distinct even in the eight-color palette.
        if color == previous:
            ax.plot([x + 0.03, x + 0.97], [bottom, bottom], color="white", lw=0.25)
        previous = color
        bottom -= fraction
        left, right = x + 0.025, x + 0.975
        bars.append(
            [
                (left, bottom),
                (right, bottom),
                (right, bottom + fraction),
                (left, bottom + fraction),
            ]
        )
        fills.append(color)
    ax.text(
        x + 0.5,
        y + 0.5,
        residue,
        ha="center",
        va="center",
        fontsize=size,
        family=FONT,
        weight="bold",
        color=INK,
        path_effects=_outline(colors),
    )


def _block(ax, columns, seqs, names, pp, coords, ticks, reference, size, colors):
    ax.set_axis_off()
    levels = 1 + max(t.level for t in ticks)
    ax.set_ylim(len(seqs), -2 * levels if reference else -levels)

    def label(x, y, text, color=INK, **kwargs):
        ax.text(x, y, text, color=color, va="center", fontsize=size * 0.83, **kwargs)

    msa_y = -levels - 0.5 if reference else -0.5
    label_x = min(-1.5, min(t.x - t.half_width for t in ticks))
    label(label_x, msa_y, "MSA", ha="right")
    if reference:
        label(label_x, -0.55, "Reference", ha="right")
    bars: list[list[tuple[float, float]]] = []
    fills: list[str] = []
    for row, (key, seq) in enumerate(seqs.items()):
        name = names[row]
        label(-0.45, row + 0.5, name, ha="right", weight="bold", parse_math=False)
        matrix = pp.get(key)
        for x, i in enumerate(columns):
            _cell(
                ax,
                x,
                row,
                seq[i],
                None if matrix is None else matrix[i],
                size,
                colors,
                bars,
                fills,
            )
    if bars:
        # Batch the stack segments without rasterizing the PDF or SVG.
        ax.add_collection(
            PolyCollection(
                bars,
                facecolors=fills,
                edgecolors="none",
                linewidths=0,
                alpha=_fill_alpha(colors),
            ),
            autolim=False,
        )
    for x, level, marked, _ in ticks:
        i = columns[x]
        color = ACCENT if marked else "#526980"
        label(x + 0.5, msa_y - level, str(i + 1), color, ha="center")
        if reference and i in coords:
            ref_y = -0.55 - level
            label(x + 0.5, ref_y, str(coords[i]), color, ha="center", weight="bold")
        if marked:
            ax.add_patch(
                Rectangle(
                    (x, 0),
                    1,
                    len(seqs),
                    facecolor="none",
                    edgecolor=ACCENT,
                    lw=1.1,
                    zorder=5,
                )
            )


def protein_msa(
    records,
    args,
    plotformat,
    serialize,
    *,
    width,
    height,
    row_height,
    label_width,
    wrap,
):
    seqs = {record.id: str(record.seq).upper() for record in records}
    if not seqs or len(seqs) != len(records) or not all(seqs.values()):
        raise ValueError("Expected nonempty proteins with unique IDs.")
    validate_alphabet({key: seq.translate(GAPS) for key, seq in seqs.items()}, "aa")
    pp = _posteriors(args.posterior_file, seqs)
    coords, targets, columns = _coordinates(seqs, args)
    colors = get_aa_palette(getattr(args, "aa_palette", None))
    size, cell_width = _cell_metrics(row_height)
    names = _display_names(seqs)
    widest = max(_text_width(name, size * 0.83) for name in names)
    label_width = max(
        round(185 * size / 9), label_width, math.ceil(widest + cell_width)
    )
    block_width = min(wrap, len(columns)) * cell_width
    width = max(845, width, label_width + 24 + block_width)
    digit_width = _text_width("0", size * 0.83) / cell_width
    title = args.title or "Protein alignment"
    extra = 24 * title.count("\n")
    pages: list[list] = [[]]
    top = header = 93 + extra
    for start in range(0, len(columns), wrap):
        subset = columns[start : start + wrap]
        previous = columns[start - 1] if start else -1
        ticks = list(_ticks(subset, previous, coords, targets, digit_width))
        levels = 1 + max(t.level for t in ticks)
        block_height = (len(seqs) + levels * (2 if args.reference else 1)) * row_height
        stride = block_height + row_height
        if plotformat == "pdf" and pages[-1] and top + stride > height:
            pages.append([])
            top = header
        pages[-1].append((top, block_height, subset, ticks))
        top += stride
        height = max(height, top)
        edge = max(t.x + 0.5 + t.half_width for t in ticks)
        width = max(width, label_width + math.ceil(edge * cell_width))

    count = len(pages)
    subtitle = f"Reference  {args.reference}     " if args.reference else ""
    subtitle += (
        "Letters show the highest PP. Bars show posterior shares."
        if pp
        else "Observed amino acids"
    )
    title_width = max(_text_width(line, 13) for line in title.split("\n"))
    if count > 1:
        title_width += 22 + _text_width(f"{count} / {count}", 9, "normal")
    width = max(
        width, 44 + math.ceil(max(title_width, _text_width(subtitle, 8, "normal")))
    )
    if max(width, height) > 20000:
        raise ValueError(
            "Protein plot exceeds 20,000 pixels. Reduce rows or wrap, or use PDF."
        )

    def page(index):
        fig = Figure(figsize=(width / DPI, height / DPI), dpi=DPI)

        def heading(x, y, txt, **kwargs):
            fig.text(x / width, 1 - y / height, txt, va="top", color=INK, **kwargs)

        heading(22, 13, title, fontsize=13, weight="bold", parse_math=False)
        heading(
            width - 22,
            17,
            f"{index + 1} / {count}" if count > 1 else "",
            ha="right",
            fontsize=9,
        )
        heading(22, 40 + extra, subtitle, fontsize=8, parse_math=False)
        legend_x, spacing = 28, 26
        for j, aa in enumerate(AA):
            heading(
                legend_x + j * spacing,
                66 + extra,
                aa,
                fontsize=8,
                weight="bold",
                bbox={
                    "facecolor": colors[aa],
                    "edgecolor": "none",
                    "pad": 2,
                    "alpha": _fill_alpha(colors),
                },
                path_effects=_outline(colors),
            )
        if pp:
            # Match the padded 8 pt letter boxes in the next legend slot.
            x = legend_x + len(AA) * spacing
            fig.add_artist(
                Rectangle(
                    ((x - 2) / width, 1 - (80 + extra) / height),
                    14 / width,
                    17 / height,
                    facecolor=OTHER,
                    edgecolor="none",
                    alpha=_fill_alpha(colors),
                )
            )
            heading(
                x + 18, 66 + extra, "= other (<2% each)     /// = masked", fontsize=8
            )
        for top, block_height, subset, ticks in pages[index]:
            ax = fig.add_axes(
                (
                    label_width / width,
                    1 - (top + block_height) / height,
                    block_width / width,
                    block_height / height,
                )
            )
            ax.set_xlim(0, min(wrap, len(columns)))
            _block(
                ax, subset, seqs, names, pp, coords, ticks, args.reference, size, colors
            )
        return fig

    if plotformat != "pdf":
        return serialize(page(0), plotformat)
    result = io.BytesIO()
    with PdfPages(result) as pdf:
        for index in range(len(pages)):
            fig = page(index)
            pdf.savefig(fig)
            fig.clear()
    return result.getvalue()
