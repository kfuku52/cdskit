"""
Tests for cdskit plot command.
"""

from itertools import pairwise
from xml.etree import ElementTree

import Bio.SeqIO
import matplotlib
import pytest
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cdskit import plot
from cdskit.aa_colors import CDSKIT, MUTED, VIVID
from cdskit.cli import main
from cdskit.plot import plot_main


@pytest.mark.parametrize("seq_type,sequence", [("dna", "ATGTTT"), ("protein", "MF")])
def test_msa_palette_default_and_overrides(tmp_path, seq_type, sequence):
    source = tmp_path / "input.fa"
    source.write_text(f">one\n{sequence}\n>two\n{sequence}\n")
    output = tmp_path / "output.svg"
    args = [
        "plot",
        "--mode",
        "msa",
        "--seq_type",
        seq_type,
        "-s",
        str(source),
        "-o",
        str(output),
    ]
    for name, colors in [
        (None, MUTED),
        ("vivid", VIVID),
        ("cdskit", CDSKIT),
        ("muted", MUTED),
    ]:
        options = ["--aa_palette", name] if name else []
        assert main([*args, *options]) == 0
        svg = output.read_text().lower()
        for aa in "MF":
            # Two observations and either a legend key or consensus and logo.
            expected = 3 if seq_type == "protein" else 4
            assert svg.count("fill: " + colors[aa].lower()) >= expected
        if colors is not MUTED:
            assert MUTED["M"] not in svg


class TestPlotMain:
    """Tests for plot_main function."""

    def test_plot_writes_svg_file_with_expected_sections(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.svg"

        records = [
            SeqRecord(Seq("ATGAAATGA"), id="seq1", description=""),
            SeqRecord(Seq("ATGNNNCCC"), id="seq2", description=""),
            SeqRecord(Seq("ATG---CCC"), id="seq3", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            mode="summary",
            plotformat="svg",
            width=1100,
            height=680,
            min_clean_fraction=0.8,
            title="My Plot",
            top_n=3,
        )

        svg = plot_main(args)
        assert isinstance(svg, str)
        assert "<svg" in svg

        txt = output_path.read_text()
        assert "<svg" in txt
        assert "My Plot" in txt
        assert "clean fraction" in txt
        assert "threshold" in txt
        assert "keep/remove strip" in txt
        assert "Top ambiguous sequences" in txt
        assert "seq1" in txt
        assert "seq2" in txt
        assert "seq3" in txt
        assert "stop" in txt

    def test_plot_writes_svg_to_stdout(self, temp_dir, mock_args, capsys):
        input_path = temp_dir / "input.fasta"

        records = [
            SeqRecord(Seq("ATGAAATGA"), id="seq1", description=""),
            SeqRecord(Seq("ATGNNNCCC"), id="seq2", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile="-",
            mode="summary",
            plotformat="svg",
            width=900,
            height=620,
            min_clean_fraction=0.5,
            title="Stdout Plot",
            top_n=2,
        )

        svg = plot_main(args)
        captured = capsys.readouterr()
        assert isinstance(svg, str)
        assert "<svg" in captured.out
        assert "<svg" in svg
        assert "Stdout Plot" in captured.out

    def test_plot_defaults_to_pdf_file_output(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.pdf"

        records = [
            SeqRecord(Seq("ATGAAATGA"), id="seq1", description=""),
            SeqRecord(Seq("ATGNNNCCC"), id="seq2", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            mode="summary",
            width=900,
            height=620,
            min_clean_fraction=0.5,
            title="PDF Plot",
            top_n=2,
        )

        payload = plot_main(args)
        pdf_bytes = output_path.read_bytes()
        assert isinstance(payload, bytes)
        assert payload.startswith(b"%PDF")
        assert pdf_bytes.startswith(b"%PDF")

    def test_plot_rejects_unaligned_input(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"

        records = [
            SeqRecord(Seq("ATGAAA"), id="seq1", description=""),
            SeqRecord(Seq("ATGAAATGA"), id="seq2", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(temp_dir / "output.svg"),
            mode="summary",
            width=900,
            height=620,
            min_clean_fraction=0.5,
            title="Broken",
            top_n=1,
        )

        with pytest.raises(ValueError) as exc_info:
            plot_main(args)
        assert "correctly aligned" in str(exc_info.value)

    def test_plot_rejects_invalid_fraction(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"

        records = [SeqRecord(Seq("ATGAAATGA"), id="seq1", description="")]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(temp_dir / "output.svg"),
            mode="summary",
            width=900,
            height=620,
            min_clean_fraction=1.2,
            title="Broken",
            top_n=1,
        )

        with pytest.raises(ValueError) as exc_info:
            plot_main(args)
        assert "between 0 and 1 inclusive" in str(exc_info.value)

    def test_plot_map_mode_writes_svg_to_stdout(self, temp_dir, mock_args, capsys):
        input_path = temp_dir / "input.fasta"
        records = [
            SeqRecord(Seq("ATGAAATAA---"), id="beta", description=""),
            SeqRecord(Seq("ATGAANTAA---"), id="alpha", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile="-",
            mode="map",
            plotformat="svg",
            width=1000,
            height=420,
            row_height=26,
            label_width=120,
            title="Example map",
            top_n=2,
            min_clean_fraction=0.75,
        )

        svg = plot_main(args)
        captured = capsys.readouterr()
        assert isinstance(svg, str)
        assert "<svg" in svg
        assert "<svg" in captured.out
        assert "Example map" in captured.out
        assert "complete" in captured.out
        assert "ambiguous" in captured.out
        assert "stop" in captured.out
        assert "missing" in captured.out
        assert "keep" in captured.out
        assert "remove" in captured.out
        assert "Top ambiguous codon counts" in captured.out

    def test_plot_map_mode_writes_file_and_preserves_order(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "out.svg"
        records = [
            SeqRecord(Seq("ATGAAATAA---"), id="zeta", description=""),
            SeqRecord(Seq("ATGAANTAA---"), id="alpha", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            mode="map",
            plotformat="svg",
            width=900,
            height=360,
            row_height=24,
            label_width=140,
            title="File output",
            top_n=0,
            min_clean_fraction=0.5,
        )

        plot_main(args)
        svg = output_path.read_text()
        assert "<svg" in svg
        assert "zeta" in svg
        assert "alpha" in svg

    def test_plot_msa_mode_writes_svg_to_stdout(self, temp_dir, mock_args, capsys):
        input_path = temp_dir / "input.fasta"
        records = [
            SeqRecord(Seq("ATGAAATGA---CCCGGG"), id="beta", description=""),
            SeqRecord(Seq("ATGAANTGA---CCCGGG"), id="alpha", description=""),
            SeqRecord(Seq("ATG---TAA---CCCNNN"), id="gamma", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile="-",
            mode="msa",
            plotformat="svg",
            width=1200,
            height=500,
            row_height=24,
            label_width=150,
            wrap=12,
            title="Example msa",
            top_n=2,
        )

        svg = plot_main(args)
        captured = capsys.readouterr()
        assert isinstance(svg, str)
        assert "<svg" in svg
        assert "<svg" in captured.out
        assert "Example msa" in captured.out
        assert "AA site" in captured.out
        assert "NT site" in captured.out
        assert "Consensus" in captured.out
        assert "AA frequency" in captured.out
        assert "beta" in captured.out
        assert "alpha" in captured.out
        assert "gamma" in captured.out
        assert "Top ambiguous sequences" not in captured.out

    def test_plot_msa_mode_writes_svg_file(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "msa.svg"
        records = [
            SeqRecord(Seq("ATGAAATGA---CCCGGG"), id="zeta", description=""),
            SeqRecord(Seq("ATGAANTGA---CCCGGG"), id="alpha", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            mode="msa",
            plotformat="svg",
            width=1000,
            height=420,
            row_height=22,
            label_width=140,
            wrap=9,
            title="MSA file",
            top_n=0,
        )

        plot_main(args)
        svg = output_path.read_text()
        assert "<svg" in svg
        assert "MSA file" in svg
        assert "AA site" in svg
        assert "NT site" in svg
        assert "Consensus" in svg
        assert "AA frequency" in svg
        assert "zeta" in svg
        assert "alpha" in svg
        assert "Top ambiguous sequences" not in svg

    def test_plot_msa_mode_rejects_wrap_not_multiple_of_three(
        self, temp_dir, mock_args
    ):
        input_path = temp_dir / "input.fasta"
        records = [
            SeqRecord(Seq("ATGAAATGA---"), id="seq1", description=""),
            SeqRecord(Seq("ATGAANTGA---"), id="seq2", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile="-",
            mode="msa",
            plotformat="svg",
            wrap=10,
        )

        with pytest.raises(ValueError) as excinfo:
            plot_main(args)
        assert "multiple of three" in str(excinfo.value)

    @pytest.mark.parametrize(
        "records, message",
        [
            (
                [SeqRecord(Seq("ATGAAAT"), id="short", description="")],
                "multiple of three",
            ),
            (
                [
                    SeqRecord(Seq("ATGAAA"), id="seq1", description=""),
                    SeqRecord(Seq("ATGAAATGA"), id="seq2", description=""),
                ],
                "identical",
            ),
            ([SeqRecord(Seq("ATGAAAUAA"), id="rna", description="")], "DNA-only input"),
        ],
    )
    def test_plot_map_mode_validates_input(self, temp_dir, mock_args, records, message):
        input_path = temp_dir / "input.fasta"
        Bio.SeqIO.write(records, str(input_path), "fasta")
        args = mock_args(
            seqfile=str(input_path), outfile="-", mode="map", plotformat="svg"
        )

        with pytest.raises(ValueError) as excinfo:
            plot_main(args)
        assert message in str(excinfo.value)

    def test_plot_rejects_invalid_mode(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"
        records = [SeqRecord(Seq("ATGAAATGA"), id="seq1", description="")]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile="-",
            mode="weird",
        )

        with pytest.raises(ValueError) as exc_info:
            plot_main(args)
        assert "Invalid --mode" in str(exc_info.value)


def _dna_texts(tmp_path, mode, ids, *options, sequences=None):
    source = tmp_path / "in.tab"
    if sequences is None:
        sequences = ["NNNATG"] * len(ids)
    source.write_text(
        "".join(f"{key}\t{seq}\n" for key, seq in zip(ids, sequences, strict=True))
    )
    output = tmp_path / "out.svg"
    args = ["plot", "--mode", mode, "-s", str(source), "--in_seq_format", "tab"]
    assert main([*args, *options, "-o", str(output)]) == 0
    return [t.text for t in ElementTree.parse(output).findall(".//{*}text")]


@pytest.mark.parametrize("mode,copies", [("summary", 1), ("map", 2), ("msa", 2)])
def test_dna_literal_title_and_ids(tmp_path, mode, copies):
    title = r"Samples $\notmath$ & <controls> \$5"
    ids = ["$x_1$", r"\$tip", r"tip\A<&>"]
    with matplotlib.rc_context({"svg.fonttype": "path", "text.parse_math": True}):
        texts = _dna_texts(
            tmp_path, mode, ids, "--title", title, "--top_n", "3", "--wrap", "3"
        )
        assert matplotlib.rcParams["svg.fonttype"] == "path"
        assert matplotlib.rcParams["text.parse_math"]
    assert texts.count(title) == 1
    # The map shows both its rows and side chart. The MSA has two blocks.
    for key in ids:
        assert texts.count(key) == copies


@pytest.mark.parametrize("mode,limit", [("summary", 22), ("map", 28), ("msa", 28)])
def test_dna_shortening_collisions(tmp_path, mode, limit):
    prefix = "sample_" + "x" * (limit - 8)
    literal = prefix + "…"
    numbered = "1 " + prefix[:-2] + "…"
    ordinary = "sample_ordinary" * 3
    first, second = prefix + "_b", prefix + "_a"
    ids = [first, second, first, literal, numbered, ordinary, ordinary]
    options = ["--top_n", str(len(ids))] if mode == "summary" else ["--wrap", "3"]
    texts = _dna_texts(tmp_path, mode, ids, *options)
    rows = [text for text in texts if text and "sample_" in text]

    # Equal ambiguity counts are sorted by ID only in the side chart.
    order = sorted(ids) if mode == "summary" else ids
    labels = dict(zip(order, rows[: len(ids)], strict=True))
    assert rows == [labels[key] for key in order] * (2 if mode == "msa" else 1)
    assert len(set(rows)) == len(set(ids))
    assert all(len(row) <= limit for row in rows)
    assert labels[literal] == literal
    assert labels[numbered] == numbered
    assert labels[ordinary] == ordinary[: limit - 1] + "…"


@pytest.mark.parametrize("top_n", [1, 2])
@pytest.mark.parametrize("mode,shared", [("map", 27), ("map", 21), ("summary", 21)])
def test_dna_bar_labels_follow_input_ids_before_ranking(tmp_path, mode, shared, top_n):
    prefix = "sample_" + "x" * (shared - 7)
    first, second = prefix + "_a", prefix + "_b"
    texts = _dna_texts(
        tmp_path,
        mode,
        [first, second],
        "--top_n",
        str(top_n),
        sequences=["NNNATG", "NNNNNN"],
    )
    samples = [text for text in texts if text and "sample_" in text]
    # The second input ranks first, even when the first is absent from the bars.
    bars = [f"{n} {prefix[:19]}…" for n in (2, 1)]
    assert [label for label in samples if len(label) == 22] == bars[:top_n]
    if mode == "map":
        # With only 21 shared characters the full IDs fit on the map.
        rows = [f"1 {first}", f"2 {second}"]
        if shared == 27:
            rows = [f"{n} {prefix[:25]}…" for n in (1, 2)]
        assert [label for label in samples if len(label) > 22] == rows


def test_dna_map_reserves_numbered_labels_outside_top_n(tmp_path):
    prefix = "sample_" + "x" * 20
    short = "1 " + prefix[:19] + "…"
    wide = "2 " + prefix[:25] + "…"
    texts = _dna_texts(
        tmp_path,
        "map",
        [prefix + "_a", prefix + "_b", short, wide],
        "--top_n",
        "1",
        sequences=["NNNATG", "NNNNNN", "ATGATG", "ATGATG"],
    )
    assert texts.count(short) == texts.count(wide) == 1
    assert f"3 {prefix[:25]}…" in texts
    assert f"4 {prefix[:25]}…" in texts
    assert f"4 {prefix[:19]}…" in texts


def _dna_png(tmp_path, monkeypatch, mode, top_n, records, width=1100, wrap=9):
    source = tmp_path / "in.fa"
    source.write_text("".join(f">{key}\n{seq}\n" for key, seq in records))
    output = tmp_path / "out.png"
    canvases = []
    serialize = plot._serialize_figure

    def capture(fig, plotformat):
        canvases.append(FigureCanvasAgg(fig))
        return serialize(fig, plotformat)

    args = ["plot", "--mode", mode, "-s", str(source), "-o", str(output)]
    if width != 1100:
        args.extend(["--width", str(width)])
    with monkeypatch.context() as patch:
        patch.setattr(plot, "_serialize_figure", capture)
        assert main([*args, "--top_n", str(top_n), "--wrap", str(wrap)]) == 0
    (canvas,) = canvases
    assert canvas.get_width_height() == (width, 780)
    return canvas.figure, canvas.get_renderer()


@pytest.mark.parametrize(
    "prefix,width",
    [
        ("prefix_foo_bar_baz_sample_shared_long_id_", 1100),
        ("W" * 32, 1100),
        ("W" * 32, 720),
    ],
)
@pytest.mark.parametrize(
    "mode,top_n", [("summary", 4), ("map", 4), ("map", 0), ("msa", 4)]
)
def test_dna_labels_fit_rendered_panels(
    tmp_path, monkeypatch, prefix, width, mode, top_n
):
    records = [
        ("$x_1$", "ATGAAACCCGGGTTTAAG"),
        (r"\$12", "NNNCCCAAATTTGGGTAC"),
        (prefix + "1", "ATG------NGTACCAAA"),
        (prefix + "2", "NACAAATAACNT---TTT"),
    ]
    fig, renderer = _dna_png(tmp_path, monkeypatch, mode, top_n, records, width)
    if mode == "msa":
        (ax,) = fig.axes
        rows = [t for t in ax.texts if t.get_text().startswith(("1 ", "2 "))]
        assert [t.get_text() for t in rows] == [
            f"{n} {prefix[:25]}…" for n in (1, 2)
        ] * 2
        for row in rows:
            box = row.get_window_extent(renderer)
            assert 0 < box.x0 < box.x1 < ax.bbox.x0
        return

    main_ax, strip_ax = fig.axes[-2:]
    assert main_ax.bbox.intervalx == pytest.approx(strip_ax.bbox.intervalx)
    if mode == "map":
        for label in [*main_ax.get_yticklabels(), main_ax.yaxis.label]:
            assert label.get_window_extent(renderer).x0 > 0
    if top_n:
        bar_ax = fig.axes[0]
        for label in bar_ax.get_yticklabels():
            box = label.get_window_extent(renderer)
            assert main_ax.bbox.x1 < box.x0 < box.x1 < bar_ax.bbox.x0
        assert [t.get_text() for t in bar_ax.texts] == ["2", "1", "1", "0"]
        for bar, count in zip(bar_ax.patches, bar_ax.texts, strict=True):
            box = count.get_window_extent(renderer)
            assert bar.get_window_extent(renderer).x1 < box.x0 < box.x1 < bar_ax.bbox.x1


@pytest.mark.parametrize("mode", ["summary", "map"])
def test_dna_top_bar_fits_multiple_digits(tmp_path, monkeypatch, mode):
    records = [("short", "NNN" * 123), ("W" * 32, "ATG" * 123)]
    fig, renderer = _dna_png(tmp_path, monkeypatch, mode, 1, records)
    bar_ax, main_ax, _ = fig.axes
    # A long ID outside the ranking needs no extra space between the panels.
    ordinary, _ = _dna_png(tmp_path, monkeypatch, mode, 1, records[:1])
    assert main_ax.bbox.x1 == pytest.approx(ordinary.axes[1].bbox.x1)
    (count,) = bar_ax.texts
    assert count.get_text() == "123"
    assert count.get_window_extent(renderer).x1 < bar_ax.bbox.x1


@pytest.mark.parametrize(
    "wrap,length,width",
    [(3, 18, 1100), (9, 18, 1100), (60, 123, 1100), (60, 132, 1100), (60, 123, 720)],
)
def test_dna_msa_site_ticks_fit_each_block(tmp_path, monkeypatch, wrap, length, width):
    records = [(name, "ATG" * (length // 3)) for name in ("beta", "alpha", "c", "d")]
    fig, renderer = _dna_png(tmp_path, monkeypatch, "msa", 0, records, width, wrap)
    (ax,) = fig.axes
    assert ax.get_xlim() == (-0.5, wrap - 0.5)
    aa = [t for t in ax.texts if t.get_text() == "AA site"]
    nt = [t for t in ax.texts if t.get_text() == "NT site"]
    bottom = fig.bbox.y1
    for start, aa_site, nt_site in zip(range(0, length, wrap), aa, nt, strict=True):
        for caption, stride in [(aa_site, 3), (nt_site, 1)]:
            y = caption.get_position()[1]
            ticks = [
                t for t in ax.texts if t.get_position()[1] == y and t is not caption
            ]
            sites = [int(t.get_text()) for t in ticks]
            first = start // stride + 1
            last = min(start + wrap, length) // stride
            assert sites == sorted(set(sites))
            assert (sites[0], sites[-1]) == (first, last)
            if wrap == 9 or (wrap == 60 and start == 0):
                step = (3 if wrap == 9 else 9) // stride
                assert sites == [*range(first, last, step), last]

            boxes = [t.get_window_extent(renderer) for t in [caption, *ticks]]
            assert 0 < boxes[0].x0 and boxes[-1].x1 < fig.bbox.x1
            assert all(left.x1 < right.x0 for left, right in pairwise(boxes))
            assert max(box.y1 for box in boxes) < bottom
            bottom = min(box.y0 for box in boxes)
            for tick, site, box in zip(ticks, sites, boxes[1:], strict=True):
                x = (site - first) * stride + (stride - 1) / 2
                assert tick.get_position()[0] == x
                if width == 1100:
                    assert (box.x0 + box.x1) / 2 == pytest.approx(
                        ax.transData.transform((x, y))[0]
                    )


def test_dna_msa_svg_uses_vector_label_width(tmp_path, monkeypatch):
    # At 11 pt this string is wider in SVG than in the hinted PNG font.
    ids = ["C" * 32 + suffix for suffix in ("1", "2")]
    left_edges = []
    draw = Figure.draw

    def measure(fig, renderer):
        draw(fig, renderer)
        # SVG uses a different DPI during drawing, restored after savefig.
        left_edges.extend(
            text.get_window_extent(renderer).x0
            for text in fig.axes[0].texts
            if text.get_text().startswith(("1 C", "2 C"))
        )

    monkeypatch.setattr(Figure, "draw", measure)
    _dna_texts(tmp_path, "msa", ids, "--wrap", "3", "--row_height", "26")
    assert len(left_edges) == 4
    assert min(left_edges) > 0


def _protein_labels(source, *options):
    output = source.with_suffix(".svg")
    args = ["plot", "--mode", "msa", "--seq_type", "protein", "-s", str(source)]
    assert main([*args, *options, "-o", str(output)]) == 0
    return ElementTree.parse(output).findall(".//{*}text")


def test_protein_literal_labels_and_shortening_collisions(tmp_path):
    ref = "$x_1$"
    title = r"Samples $\notmath$ & <controls>"
    # Tab format allows a literal ID to match even a numbered abbreviation.
    short = [ref, r"\$tip", "shared_prefix…same_end", "1 shared_prefix…sam"]
    long = [f"shared_prefix_ancestor_{i}_same_end" for i in (1, 2)]
    source = tmp_path / "in.tab"
    source.write_text("".join(f"{key}\tA\n" for key in [*long, *short]))
    labels = _protein_labels(
        source, "--in_seq_format", "tab", "--reference", ref, "--title", title
    )
    texts = [t.text for t in labels]
    assert title in texts
    assert any(text and text.startswith(f"Reference  {ref} ") for text in texts)
    assert all(texts.count(key) == 1 for key in short)
    assert len({text for text in texts if text and "shared_prefix" in text}) == 4


def test_protein_adjacent_highlights_do_not_overlap(tmp_path, write_fasta):
    source = write_fasta(tmp_path / "in.fa", [("a", "-" * 998 + "AAA")])
    labels = _protein_labels(
        source, "--hide_all_gap", "--highlight_sites", "999,1000,1001"
    )
    ticks = [t for t in labels if t.text and t.text.isdigit()]
    assert [t.text for t in ticks] == ["999", "1000", "1001"]
    assert len({t.get("x") for t in ticks}) == 3
    # At the default cell width all three numbers intersect on a single line.
    assert len({t.get("y") for t in ticks}) == 3


def test_protein_wrapped_coordinates_with_gaps(tmp_path, write_fasta):
    source = write_fasta(
        tmp_path / "in.fa", [("ref", "-A-.C-D--.F"), ("tip", "XA--C---G-F")]
    )
    options = ["--reference", "ref", "--highlight_sites", "3,4"]
    labels = _protein_labels(source, "--hide_all_gap", "--wrap", "2", *options)
    ticks = [t for t in labels if t.text and t.text.isdigit()]
    # Each block has two visible columns. Only the second has a reference
    # residue in blocks one and three.
    left, right = sorted({t.get("x") for t in ticks}, key=float)
    assert [t.text for t in ticks if t.get("x") == left] == ["1", "5", "2", "9"]
    assert [t.text for t in ticks if t.get("x") == right] == [
        "2",
        "1",
        "7",
        "3",
        "11",
        "4",
    ]
