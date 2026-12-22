import csv
import gzip
from io import StringIO

import numpy as np
import pytest

from cdskit.aa_colors import CDSKIT, MUTED, PALETTES, VIVID
from cdskit.asr import AA
from cdskit.cli import main
from cdskit.codonutil import get_forward_table
from cdskit.protein_plot import OTHER, _display_names, _posteriors, _segments


def state_text(columns, rows):
    text = StringIO()
    text.write("# IQ-TREE\n")
    writer = csv.writer(text, delimiter="\t", lineterminator="\n")
    writer.writerow(["Node", "Site", "State", *["p_" + c for c in columns]])
    for name, site, call, probs in rows:
        writer.writerow([name, site, call, *[probs.get(c, 0) for c in columns]])
    return text.getvalue()


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.fa").write_text(">a\nA-AAA\n>b\nA----\n>c\nAAA--\n>d\n--A-A\n")
    (tmp_path / "fit").write_text("(d,c,(a,b)X)Y;")
    (tmp_path / "root").write_text("((c,d)r1,(b,a)r2);")
    rows = [
        (name, i, "M", {"M": 0.42, "C": 0.33, "F": 0.25})
        for i in range(5, 0, -1)
        for name in ("Y", "X")
    ]
    (tmp_path / "s").write_text(state_text(AA[::-1], rows))
    return [
        "asr",
        "-s",
        "a.fa",
        "--state",
        "s",
        "--treefile",
        "fit",
        "--rooted_tree",
        "root",
        "-o",
        "export",
    ]


def read_rows(path):
    with gzip.open(path, "rt") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_asr_root_transfer_csubst_mask_and_plot(tmp_path, example):
    assert (
        main([*example, "--branches", "2", "--mask", "csubst", "--include_tips", "a"])
        == 0
    )
    folder = tmp_path / "export"
    assert (folder / "alignment.fa").read_text() == ">a\nA-AAA\n>nl2\nM-M-M\n"
    assert (folder / "ancestors.fa").read_text() == ">nl2\nMMM\n"
    path = folder / "posterior.tsv.gz"
    rows = read_rows(path)
    assert [r["groups"] for r in rows] == ["3", "1", "2", "1", "2"]
    assert [r["position"] for r in rows] == ["1", "NA", "2", "NA", "3"]
    assert rows[1]["mask_reason"] == "insufficient_groups"
    assert rows[1]["node"] == "X"
    assert rows[1]["p_M"] == "0.42"
    assert rows[1]["second"] == "C"
    assert (
        (folder / "summary.tsv")
        .read_text()
        .splitlines()[1]
        .startswith("nl2\tX\t3\t2\t")
    )
    options = [
        "plot",
        "-s",
        "export/alignment.fa",
        "--mode",
        "msa",
        "--seq_type",
        "protein",
        "--posterior_file",
        str(path),
        "--reference",
        "a",
        "--highlight_sites",
        "3",
        "--hide_all_gap",
        "--wrap",
        "5",
    ]
    assert main([*options, "-o", "a.svg"]) == 0
    svg = (tmp_path / "a.svg").read_text()
    assert all(MUTED[a].lower() in svg for a in "MCF")
    assert "nl2" in svg
    assert main([*options, "-o", "a.pdf"]) == 0
    assert (tmp_path / "a.pdf").read_bytes().startswith(b"%PDF")
    assert main([*options, "-o", str(path)]) == 1
    assert read_rows(path) == rows
    (folder / "alignment.fa").write_text(">a\nA-AAA\n>nl2\nF-M-M\n")
    assert main([*options, "-o", "a.svg"]) == 1
    assert (tmp_path / "a.svg").read_text() == svg


def test_posterior_bar_area():
    pp = np.zeros(20)
    pp[[AA.index(c) for c in "MCFAG"]] = [0.42, 0.33, 0.22, 0.015, 0.015]
    assert list(_segments(pp)) == [
        (MUTED["M"], 0.42),
        (MUTED["C"], 0.33),
        (MUTED["F"], 0.22),
        (OTHER, 0.03),
    ]


@pytest.mark.parametrize("palette", PALETTES)
def test_protein_palette_applies_to_cells_and_legend(tmp_path, example, palette):
    assert main([*example, "--nodes", "X", "--include_tips", "a"]) == 0
    protein = ["plot", "--mode", "msa", "--seq_type", "aa"]
    options = [
        *protein,
        "-s",
        "export/alignment.fa",
        "--posterior_file",
        "export/posterior.tsv.gz",
        "-o",
        "plot.svg",
    ]
    assert main([*options, "--aa_palette", palette]) == 0
    svg = (tmp_path / "plot.svg").read_text()
    colors = PALETTES[palette]
    assert set(colors) == set(AA)
    assert len(set(colors.values())) == (8 if palette == "cdskit" else 20)
    # One legend entry plus observed A and each of the three PP segments.
    for aa in "AMCF":
        assert svg.count(colors[aa].lower()) >= 2
    # All fixture probabilities are zero or >= 2%, so only the key uses grey.
    assert svg.count(OTHER) == 1
    if palette == "muted":
        assert main(options) == 0
        assert VIVID["F"].lower() not in (tmp_path / "plot.svg").read_text()
        assert main([*protein, "-s", "a.fa", "-o", "tips.svg"]) == 0
        assert OTHER not in (tmp_path / "tips.svg").read_text()
    assert main(["plot", "-s", "a.fa", "--aa_palette", palette, "-o", "no.svg"]) == 1
    assert not (tmp_path / "no.svg").exists()


def test_compact_cells_scale_with_font_and_ignore_canvas_width(
    tmp_path, example, monkeypatch
):
    from cdskit import plot

    assert main([*example, "--nodes", "X"]) == 0
    rendered = []

    def measure(fig, plotformat):
        ax = fig.axes[0]
        x, y = ax.transData.transform((0, 0))
        right, bottom = ax.transData.transform((1, 1))
        letter = next(t for t in ax.texts if t.get_text() == "M")
        rendered.append((right - x, y - bottom, letter.get_fontsize()))
        return "<svg/>"

    monkeypatch.setattr(plot, "_serialize_figure", measure)
    options = [
        "plot",
        "--mode",
        "msa",
        "--seq_type",
        "protein",
        "-s",
        "export/alignment.fa",
        "-o",
        "plot.svg",
    ]
    assert main(options) == 0
    assert main([*options, "--width", "2000"]) == 0
    assert main([*options, "--row_height", "28"]) == 0
    np.testing.assert_allclose(rendered, [(10, 14, 9), (10, 14, 9), (20, 28, 18)])


def test_shared_color_groups_keep_individual_probabilities():
    pp = np.zeros(20)
    pp[AA.index("V")], pp[AA.index("L")] = 0.55, 0.45
    assert CDSKIT["V"] == CDSKIT["L"] == "#66bd63"
    assert list(_segments(pp, CDSKIT)) == [(CDSKIT["V"], 0.55), (CDSKIT["L"], 0.45)]


def test_asr_occupancy_threshold(tmp_path, example):
    assert (
        main(
            [*example, "--mask", "occupancy", "--min_occupancy", "0.8", "--nodes", "X"]
        )
        == 0
    )
    assert (tmp_path / "export/alignment.fa").read_text() == ">X\nM----\n"
    assert (
        (tmp_path / "export/summary.tsv").read_text().endswith("\toccupancy\t0.8\tNA\n")
    )


@pytest.mark.parametrize(
    ("terminal", "expected"), [("gap", "M-M--"), ("missing", "M-M-M")]
)
def test_asr_indel_parsimony(tmp_path, example, terminal, expected):
    assert (
        main([*example, "--mask", "indel", "--terminal_gaps", terminal, "--nodes", "X"])
        == 0
    )
    assert (tmp_path / "export/alignment.fa").read_text() == f">X\n{expected}\n"
    assert (
        (tmp_path / "export/summary.tsv")
        .read_text()
        .endswith(f"\tindel\tNA\t{terminal}\n")
    )
    if terminal == "missing":
        # Column 4 has one observed A and one internal gap in d.
        # Both other tips have unobserved tails, so each state costs one change.
        rows = read_rows(tmp_path / "export/posterior.tsv.gz")
        assert rows[3]["indel_margin"] == "0"
        assert rows[3]["mask_reason"] == "indel_tie"


def test_asr_codon_marginalizes_before_calling(tmp_path, example):
    (tmp_path / "a.fa").write_text(">a\nTTT\n>b\nNNN\n>c\nATN\n>d\n---\n")
    (tmp_path / "s").write_text(
        state_text(
            list(get_forward_table(1)),
            [("X", 1, "ATG", {"ATG": 0.4, "TTT": 0.3, "TTC": 0.3})],
        )
    )
    assert (
        main(
            [*example, "--nodes", "X", "--mask", "csubst", "--include_tips", "a,b,c,d"]
        )
        == 0
    )
    assert (
        tmp_path / "export/alignment.fa"
    ).read_text() == ">a\nF\n>b\nX\n>c\nX\n>d\n-\n>X\nF\n"
    row = read_rows(tmp_path / "export/posterior.tsv.gz")[0]
    assert row["p_F"] == "0.6"
    assert row["groups"] == "2"


def test_asr_unnamed_display_root_and_numeric_names(tmp_path, example):
    (tmp_path / "fit").write_text("(d,c,(a,b)001)002;")
    rows = [
        (name, i, "-" if i == 2 else "C", {"C": 1})
        for name in ("001", "002")
        for i in range(1, 6)
    ]
    with gzip.open(tmp_path / "s", "wt") as out:
        out.write(state_text(AA, rows))
    assert main(example) == 0
    assert set((tmp_path / "export/alignment.fa").read_text().splitlines()) == {
        ">001",
        ">002",
        "C-CCC",
    }
    assert read_rows(tmp_path / "export/posterior.tsv.gz")[1]["p_C"] == "1.0"


def test_asr_rounded_synonymous_pp(tmp_path, example):
    (tmp_path / "a.fa").write_text(">a\nTTT\n>b\nTTT\n>c\nTTC\n>d\nTTC\n")
    (tmp_path / "s").write_text(
        state_text(
            list(get_forward_table(1)),
            [("X", 1, "TTT", {"TTT": 0.50001, "TTC": 0.5})],
        )
    )
    assert main([*example, "--nodes", "X"]) == 0
    assert read_rows(tmp_path / "export/posterior.tsv.gz")[0]["p_F"] == "1.0"


def test_uninformative_codon_aliases_do_not_support_presence(tmp_path, example):
    (tmp_path / "a.fa").write_text(">a\nTTT\n>b\nXXX\n>c\nNXN\n>d\n---\n")
    (tmp_path / "s").write_text(
        state_text(list(get_forward_table(1)), [("X", 1, "TTT", {"TTT": 1})])
    )
    assert main([*example, "--nodes", "X", "--mask", "csubst"]) == 0
    row = read_rows(tmp_path / "export/posterior.tsv.gz")[0]
    assert (row["groups"], row["occupancy"], row["residue"]) == ("1", "0.5", "-")


def test_skipping_iqtree_rows_still_checks_node_boundaries(example, tmp_path):
    rows = [("N1", i, "M", {"M": 1}) for i in range(1, 6)]
    rows += [("N10", i, "C", {"C": 1}) for i in range(1, 6)]
    (tmp_path / "fit").write_text("(d,c,(a,b)N1)N10;")
    (tmp_path / "s").write_text(state_text(AA, rows))
    assert main([*example, "--nodes", "N10"]) == 0
    assert (tmp_path / "export/ancestors.fa").read_text() == ">N10\nCCCCC\n"
    (tmp_path / "s").write_text(state_text(AA, [*rows, ("N11", 1, "M", {"M": 1})]))
    assert main([*example[:-1], "bad", "--nodes", "N10"]) == 1
    assert not (tmp_path / "bad").exists()


def test_display_names_do_not_collapse_distinct_rows():
    ids = ["common_prefix_ancestor_1_same_end", "common_prefix_ancestor_2_same_end"]
    assert len(set(_display_names(ids))) == len(ids)


@pytest.mark.parametrize(
    "fault", ["extra", "short", "negative", "nan", "zero", "duplicate"]
)
def test_bad_plot_posteriors_fail_cleanly(tmp_path, example, fault):
    assert main([*example, "--nodes", "X"]) == 0
    with gzip.open(tmp_path / "export/posterior.tsv.gz", "rt") as src:
        rows = list(csv.reader(src, delimiter="\t"))
    if fault == "extra":
        rows[1].append("extra")
    elif fault == "short":
        rows[1].pop()
    elif fault == "duplicate":
        rows.append(rows[1])
    elif fault == "zero":
        rows[1][-20:] = ["0"] * 20
    else:
        rows[1][rows[0].index("p_Y")] = "nan" if fault == "nan" else "-0.00001"
    path = tmp_path / "post.tsv"
    with path.open("w") as f:
        csv.writer(f, delimiter="\t").writerows(rows)
    with pytest.raises(ValueError):
        _posteriors(path, {"X": "MMMMM"})


@pytest.mark.parametrize(
    "error",
    [
        "leaf",
        "topology",
        "duplicate",
        "missing",
        "nan",
        "sum",
        "column",
        "unrooted",
        "trifurcating",
        "id",
    ],
)
def test_asr_rejects_inconsistent_data_atomically(tmp_path, example, error):
    state = tmp_path / "s"
    lines = state.read_text().splitlines(keepends=True)
    if error == "leaf":
        (tmp_path / "fit").write_text("(z,c,(a,b)X)Y;")
    if error == "topology":
        (tmp_path / "root").write_text("((a,d),(b,c));")
    if error == "duplicate":
        lines.append(lines[-1])
    if error == "missing":
        lines.pop()
    if error in ("nan", "sum"):
        lines[-1] = lines[-1].replace("0.42", "nan" if error == "nan" else "0.12")
    if error == "column":
        lines[1] = lines[1].replace("p_A", "p_C")
    if error == "unrooted":
        example.remove("--rooted_tree")
        example.remove("root")
        example.extend(["--mask", "csubst"])
    if error == "id":
        example.extend(["--branches", "999"])
    if error == "trifurcating":
        (tmp_path / "root").write_text("(d,c,(a,b));")
        example.extend(["--branches", "2"])
    state.write_text("".join(lines))
    assert main(example) == 1
    assert not (tmp_path / "export").exists()
