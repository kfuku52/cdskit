"""
Tests for cdskit plot command.
"""

from xml.etree import ElementTree

import Bio.SeqIO
import pytest
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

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
