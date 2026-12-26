"""
Tests for cdskit localize and localize-learn commands.
"""

import csv
import sys
from types import ModuleType
from urllib import parse as urllib_parse

import Bio.SeqIO
import numpy as np
import pytest
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from cdskit.localize import (
    _predict_records_batched_if_supported,
    _predict_single_record,
    localize_main,
)
import cdskit.localize_learn as localize_learn_module
from cdskit.localize_learn import localize_learn_main, read_training_tsv
from cdskit.localize_model import (
    FEATURE_NAMES,
    LOCALIZATION_CLASSES,
    _apply_targetp_specialist_postprocess,
    _targetp_probability_sequence_feature_vector,
    _targetp_reranker_feature_vector,
    apply_targetp_specialist_postprocess_batch,
    extract_targetp_feature_ensemble_features,
    infer_labels_from_uniprot_cc,
    load_localize_model,
    postprocess_localization_probabilities,
    predict_perox_batch,
    predict_targetp_feature_ensemble_batch,
    predict_localization_and_peroxisome,
    save_localize_model,
)


AA_TO_CODON = {
    "A": "GCT",
    "C": "TGT",
    "D": "GAT",
    "E": "GAA",
    "F": "TTT",
    "G": "GGT",
    "H": "CAT",
    "I": "ATT",
    "K": "AAA",
    "L": "CTT",
    "M": "ATG",
    "N": "AAT",
    "P": "CCT",
    "Q": "CAA",
    "R": "CGT",
    "S": "TCT",
    "T": "ACT",
    "V": "GTT",
    "W": "TGG",
    "Y": "TAT",
}


class ConstantBinaryScore:
    classes_ = np.asarray([0, 1], dtype=np.int64)

    def __init__(self, score):
        self.score = float(score)

    def predict_proba(self, x):
        n_rows = int(np.asarray(x).shape[0])
        row = np.asarray([1.0 - self.score, self.score], dtype=np.float64)
        return np.tile(row.reshape((1, 2)), (n_rows, 1))


class ConstantMulticlassScore:
    classes_ = np.asarray([0, 1, 2, 3, 4], dtype=np.int64)

    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, x):
        n_rows = int(np.asarray(x).shape[0])
        return np.tile(self.probs.reshape((1, -1)), (n_rows, 1))


class CountingBinaryScore(ConstantBinaryScore):
    def __init__(self, score):
        super().__init__(score)
        self.calls = 0

    def predict_proba(self, x):
        self.calls += 1
        return super().predict_proba(x)


def aa_to_cds(aa_seq):
    return "".join([AA_TO_CODON[aa] for aa in aa_seq])


def test_perox_sklearn_head_is_called_once_for_a_batch():
    classifier = CountingBinaryScore(0.73)
    probabilities = predict_perox_batch(
        feature_matrix=np.zeros((4, len(FEATURE_NAMES)), dtype=np.float64),
        perox_model={
            "mode": "sklearn_binary",
            "classifier": classifier,
            "positive_class": 1,
            "feature_profile": "localize_features_v1",
        },
        aa_sequences=["MAAA"] * 4,
    )

    assert classifier.calls == 1
    np.testing.assert_allclose(probabilities, np.full((4,), 0.73))


def test_targetp_feature_classifier_is_called_once_for_a_batch():
    sequences = ["M" + ("A" * 30), "M" + ("R" * 30), "M" + ("S" * 30)]
    feature_dim = extract_targetp_feature_ensemble_features(sequences[0]).shape[0]
    classifier = CountingBinaryScore(0.61)
    probability_matrix = predict_targetp_feature_ensemble_batch(
        aa_sequences=sequences,
        localization_model={
            "classifier": None,
            "binary_classifiers": [classifier] + [ConstantBinaryScore(0.1)] * 4,
            "class_order": list(LOCALIZATION_CLASSES),
            "feature_dim": int(feature_dim),
        },
    )

    assert classifier.calls == 1
    assert probability_matrix.shape == (3, len(LOCALIZATION_CLASSES))


def test_targetp_specialist_batch_matches_recordwise_predictions():
    sequences = ["M" + ("A" * 40), "M" + ("R" * 40), "M" + ("S" * 40)]
    base_matrix = np.asarray(
        [
            [0.55, 0.10, 0.10, 0.20, 0.05],
            [0.10, 0.65, 0.05, 0.15, 0.05],
            [0.05, 0.05, 0.10, 0.45, 0.35],
        ],
        dtype=np.float64,
    )
    prob_a = np.clip(base_matrix + 0.01, 0.0, 1.0)
    prob_a /= prob_a.sum(axis=1, keepdims=True)
    prob_b = np.clip(base_matrix - 0.01, 0.0, 1.0)
    prob_b /= prob_b.sum(axis=1, keepdims=True)
    localization_model = {
        "class_thresholds": {name: 1.0 for name in LOCALIZATION_CLASSES},
        "targetp_specialist_postprocess": {
            "enabled": True,
            "reranker_models": [ConstantMulticlassScore([0.1, 0.1, 0.1, 0.2, 0.5])],
            "reranker_threshold": 0.8,
            "mtp_notp_models": [ConstantBinaryScore(0.2)],
            "sp_models": [ConstantBinaryScore(0.1)],
            "ltp_models": [ConstantBinaryScore(0.8)],
            "ltp_mass_threshold": 0.2,
            "ltp_threshold": 0.5,
            "notp_models": [ConstantBinaryScore(0.1)],
        },
    }

    batch_classes = apply_targetp_specialist_postprocess_batch(
        aa_sequences=sequences,
        base_prob_matrix=base_matrix,
        prob_a_matrix=prob_a,
        prob_b_matrix=prob_b,
        localization_model=localization_model,
        organism_group="plant",
    )
    recordwise_classes = []
    for row_i, sequence in enumerate(sequences):

        def to_probs(matrix, row_i=row_i):
            return {
                name: float(matrix[row_i, class_i])
                for class_i, name in enumerate(LOCALIZATION_CLASSES)
            }

        pred_class, _ = _apply_targetp_specialist_postprocess(
            aa_seq=sequence,
            base_probs=to_probs(base_matrix),
            prob_a=to_probs(prob_a),
            prob_b=to_probs(prob_b),
            localization_model=localization_model,
            organism_group="plant",
        )
        recordwise_classes.append(pred_class)

    assert batch_classes == recordwise_classes


def test_targetp_blend_batch_matches_nonplant_zero_mass_fallback():
    class_order = list(LOCALIZATION_CLASSES)
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_order": class_order,
                        "class_label": "cTP",
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_order": class_order,
                        "class_label": "SP",
                    },
                },
            ],
            "alpha_by_class": 0.5,
        },
        "perox_model": {"mode": "constant", "yes_probability": 0.0},
    }
    record = SeqRecord(Seq("MAVLLLLAVAVAAAA"), id="seq1", description="")

    recordwise = _predict_single_record(
        record=record,
        codontable=1,
        seqtype="protein",
        model=model,
        include_features=False,
        organism_group="non_plant",
    )
    batched = _predict_records_batched_if_supported(
        records=[record],
        codontable=1,
        seqtype="protein",
        model=model,
        include_features=False,
        organism_group="non_plant",
    )

    assert batched == [recordwise]
    assert recordwise["predicted_class"] == "noTP"
    assert recordwise["p_noTP"] == pytest.approx(0.5)
    assert recordwise["p_SP"] == pytest.approx(0.5)


def test_targetp_blend_batch_zero_fills_missing_base_classes():
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_order": ["SP"],
                        "class_label": "SP",
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_order": ["noTP"],
                        "class_label": "noTP",
                    },
                },
            ],
            "alpha_by_class": 0.5,
        },
        "perox_model": {"mode": "constant", "yes_probability": 0.0},
    }
    record = SeqRecord(Seq("MAVLLLLAVAVAAAA"), id="seq1", description="")

    recordwise = _predict_single_record(record, 1, "protein", model, False)
    batched = _predict_records_batched_if_supported(
        [record],
        1,
        "protein",
        model,
        False,
    )

    assert batched == [recordwise]


def test_targetp_specialist_batch_matches_nonplant_zero_mass_fallback():
    sequence = "MAVLLLLAVAVAAAA"
    base_matrix = np.asarray([[0.1, 0.8, 0.1, 0.0, 0.0]], dtype=np.float64)
    localization_model = {
        "class_thresholds": {},
        "targetp_specialist_postprocess": {
            "reranker_models": [ConstantMulticlassScore([0.0, 0.0, 0.0, 0.6, 0.4])],
            "reranker_threshold": 0.5,
        },
    }

    base_probs = {
        name: float(base_matrix[0, class_i])
        for class_i, name in enumerate(LOCALIZATION_CLASSES)
    }
    recordwise, _ = _apply_targetp_specialist_postprocess(
        aa_seq=sequence,
        base_probs=base_probs,
        prob_a=base_probs,
        prob_b=base_probs,
        localization_model=localization_model,
        organism_group="non_plant",
    )
    batched = apply_targetp_specialist_postprocess_batch(
        aa_sequences=[sequence],
        base_prob_matrix=base_matrix,
        prob_a_matrix=base_matrix,
        prob_b_matrix=base_matrix,
        localization_model=localization_model,
        organism_group="non_plant",
    )

    assert recordwise == "noTP"
    assert batched == [recordwise]


def test_targetp_specialist_batch_falls_back_from_invalid_class_threshold():
    sequence = "MAVLLLLAVAVAAAA"
    base_matrix = np.asarray([[0.6, 0.1, 0.1, 0.1, 0.1]], dtype=np.float64)
    localization_model = {
        "class_thresholds": {},
        "targetp_specialist_postprocess": {
            "reranker_models": [
                ConstantMulticlassScore([0.05, 0.75, 0.08, 0.07, 0.05])
            ],
            "reranker_threshold": 0.5,
            "reranker_thresholds": {"SP": "not-a-number"},
        },
    }
    base_probs = {
        name: float(base_matrix[0, class_i])
        for class_i, name in enumerate(LOCALIZATION_CLASSES)
    }

    recordwise, _ = _apply_targetp_specialist_postprocess(
        aa_seq=sequence,
        base_probs=base_probs,
        prob_a=base_probs,
        prob_b=base_probs,
        localization_model=localization_model,
        organism_group="plant",
    )
    batched = apply_targetp_specialist_postprocess_batch(
        aa_sequences=[sequence],
        base_prob_matrix=base_matrix,
        prob_a_matrix=base_matrix,
        prob_b_matrix=base_matrix,
        localization_model=localization_model,
        organism_group="plant",
    )

    assert recordwise == "SP"
    assert batched == [recordwise]


def test_training_tsv_requires_explicit_peroxisome_column(temp_dir):
    path = temp_dir / "missing_peroxisome.tsv"
    path.write_text(
        "sequence\tlocalization\nMAAA\tnoTP\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="peroxisome"):
        read_training_tsv(
            str(path),
            required_columns=["sequence", "localization", "peroxisome"],
        )


def build_training_table(path):
    rows = [
        {
            "id": "noTP_perox",
            "sequence": aa_to_cds("MGPVNQDEGPVNQDEGPVNQDESKL"),
            "localization": "noTP",
            "peroxisome": "yes",
        },
        {
            "id": "noTP_plain",
            "sequence": aa_to_cds("MAGPVNQDEGPVNQDEGATNVQDE"),
            "localization": "noTP",
            "peroxisome": "no",
        },
        {
            "id": "SP_1",
            "sequence": aa_to_cds("MKKLLLLLLLLLLAVAVAASAASA"),
            "localization": "SP",
            "peroxisome": "no",
        },
        {
            "id": "mTP_1",
            "sequence": aa_to_cds("MRRKRRAARAKRRNQAAARRRAA"),
            "localization": "mTP",
            "peroxisome": "no",
        },
        {
            "id": "cTP_1",
            "sequence": aa_to_cds("MSTSTSTTSTASSSAATSTASSTT"),
            "localization": "cTP",
            "peroxisome": "no",
        },
        {
            "id": "lTP_1",
            "sequence": aa_to_cds("MARRVAAARRLLLLLVVVVVAAST"),
            "localization": "lTP",
            "peroxisome": "no",
        },
    ]
    with open(path, "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=["id", "sequence", "localization", "peroxisome"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return rows


def build_training_table_for_cv(path):
    rows = [
        {
            "id": "noTP_1",
            "sequence": aa_to_cds("MGPVNQDEGPVNQDEGPVNQDESKL"),
            "localization": "noTP",
            "peroxisome": "yes",
        },
        {
            "id": "noTP_2",
            "sequence": aa_to_cds("MAGPVNQDEGPVNQDEGATNVQDE"),
            "localization": "noTP",
            "peroxisome": "no",
        },
        {
            "id": "SP_1",
            "sequence": aa_to_cds("MKKLLLLLLLLLLAVAVAASAASA"),
            "localization": "SP",
            "peroxisome": "no",
        },
        {
            "id": "SP_2",
            "sequence": aa_to_cds("MKKLLLLLLLLLLAAVVAASAASA"),
            "localization": "SP",
            "peroxisome": "no",
        },
        {
            "id": "mTP_1",
            "sequence": aa_to_cds("MRRKRRAARAKRRNQAAARRRAA"),
            "localization": "mTP",
            "peroxisome": "no",
        },
        {
            "id": "mTP_2",
            "sequence": aa_to_cds("MRRKRRASRAKRRNQAAARRRAA"),
            "localization": "mTP",
            "peroxisome": "no",
        },
        {
            "id": "cTP_1",
            "sequence": aa_to_cds("MSTSTSTTSTASSSAATSTASSTT"),
            "localization": "cTP",
            "peroxisome": "no",
        },
        {
            "id": "cTP_2",
            "sequence": aa_to_cds("MSTSTASTSTASSSAATSTASSTT"),
            "localization": "cTP",
            "peroxisome": "no",
        },
        {
            "id": "lTP_1",
            "sequence": aa_to_cds("MARRVAAARRLLLLLVVVVVAAST"),
            "localization": "lTP",
            "peroxisome": "no",
        },
        {
            "id": "lTP_2",
            "sequence": aa_to_cds("MARRVAAARRLLLLLIVVVVAAST"),
            "localization": "lTP",
            "peroxisome": "no",
        },
    ]
    with open(path, "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=["id", "sequence", "localization", "peroxisome"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return rows


def build_training_table_for_cv_with_fold(path):
    rows = [
        {
            "id": "noTP_1",
            "sequence": aa_to_cds("MGPVNQDEGPVNQDEGPVNQDESKL"),
            "localization": "noTP",
            "peroxisome": "yes",
            "fold_id": "foldA",
        },
        {
            "id": "noTP_2",
            "sequence": aa_to_cds("MAGPVNQDEGPVNQDEGATNVQDE"),
            "localization": "noTP",
            "peroxisome": "no",
            "fold_id": "foldB",
        },
        {
            "id": "SP_1",
            "sequence": aa_to_cds("MKKLLLLLLLLLLAVAVAASAASA"),
            "localization": "SP",
            "peroxisome": "no",
            "fold_id": "foldA",
        },
        {
            "id": "SP_2",
            "sequence": aa_to_cds("MKKLLLLLLLLLLAAVVAASAASA"),
            "localization": "SP",
            "peroxisome": "no",
            "fold_id": "foldB",
        },
        {
            "id": "mTP_1",
            "sequence": aa_to_cds("MRRKRRAARAKRRNQAAARRRAA"),
            "localization": "mTP",
            "peroxisome": "no",
            "fold_id": "foldA",
        },
        {
            "id": "mTP_2",
            "sequence": aa_to_cds("MRRKRRASRAKRRNQAAARRRAA"),
            "localization": "mTP",
            "peroxisome": "no",
            "fold_id": "foldB",
        },
        {
            "id": "cTP_1",
            "sequence": aa_to_cds("MSTSTSTTSTASSSAATSTASSTT"),
            "localization": "cTP",
            "peroxisome": "no",
            "fold_id": "foldA",
        },
        {
            "id": "cTP_2",
            "sequence": aa_to_cds("MSTSTASTSTASSSAATSTASSTT"),
            "localization": "cTP",
            "peroxisome": "no",
            "fold_id": "foldB",
        },
        {
            "id": "lTP_1",
            "sequence": aa_to_cds("MARRVAAARRLLLLLVVVVVAAST"),
            "localization": "lTP",
            "peroxisome": "no",
            "fold_id": "foldA",
        },
        {
            "id": "lTP_2",
            "sequence": aa_to_cds("MARRVAAARRLLLLLIVVVVAAST"),
            "localization": "lTP",
            "peroxisome": "no",
            "fold_id": "foldB",
        },
    ]
    with open(path, "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=["id", "sequence", "localization", "peroxisome", "fold_id"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return rows


def train_test_model(temp_dir, mock_args):
    train_tsv = temp_dir / "train_localize.tsv"
    model_path = temp_dir / "localize_model.json"
    build_training_table(train_tsv)

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        threads=1,
    )
    localize_learn_main(args)
    return model_path


class TestLocalizeMain:
    def test_localize_learn_and_predict_explicit(self, temp_dir, mock_args):
        model_path = train_test_model(temp_dir=temp_dir, mock_args=mock_args)
        model = load_localize_model(str(model_path))
        assert model["model_type"] == "nearest_centroid_v1"

        input_path = temp_dir / "predict_input.fasta"
        output_path = temp_dir / "predict_output.tsv"
        records = [
            SeqRecord(
                Seq(aa_to_cds("MGPVNQDEGPVNQDEGPVNQDESKL")),
                id="seq_perox",
                description="",
            ),
            SeqRecord(
                Seq(aa_to_cds("MKKLLLLLLLLLLAVAVAASAASA")), id="seq_sp", description=""
            ),
            SeqRecord(
                Seq(aa_to_cds("MRRKRRAARAKRRNQAAARRRAA")), id="seq_mtp", description=""
            ),
            SeqRecord(
                Seq(aa_to_cds("MSTSTSTTSTASSSAATSTASSTT")), id="seq_ctp", description=""
            ),
            SeqRecord(
                Seq(aa_to_cds("MARRVAAARRLLLLLVVVVVAAST")), id="seq_ltp", description=""
            ),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            inseqformat="fasta",
            codontable=1,
            model=str(model_path),
            report=str(output_path),
            include_features=False,
            threads=1,
            allow_unsafe_model=True,
        )
        localize_main(args)

        with open(output_path, "r", encoding="utf-8") as inp:
            reader = csv.DictReader(inp, delimiter="\t")
            out_rows = list(reader)

        assert len(out_rows) == 5
        pred_map = {row["seq_id"]: row for row in out_rows}
        assert pred_map["seq_sp"]["predicted_class"] == "SP"
        assert pred_map["seq_mtp"]["predicted_class"] == "mTP"
        assert pred_map["seq_ctp"]["predicted_class"] == "cTP"
        assert pred_map["seq_ltp"]["predicted_class"] == "lTP"
        assert pred_map["seq_perox"]["perox_signal_type"] in ["PTS1", "PTS2", "none"]
        assert float(pred_map["seq_perox"]["p_peroxisome"]) >= 0.0
        assert float(pred_map["seq_perox"]["p_peroxisome"]) <= 1.0

    def test_localize_accepts_protein_input(self, temp_dir, mock_args):
        model_path = train_test_model(temp_dir=temp_dir, mock_args=mock_args)
        input_path = temp_dir / "predict_protein_input.fasta"
        output_path = temp_dir / "predict_protein_output.tsv"
        records = [
            SeqRecord(Seq("MKKLLLLLLLLLLAVAVAASAASA"), id="seq_sp", description=""),
            SeqRecord(Seq("MRRKRRAARAKRRNQAAARRRAA"), id="seq_mtp", description=""),
            SeqRecord(Seq("MGPVNQDEGPVNQDEGPVNQDESKL"), id="seq_perox", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            inseqformat="fasta",
            codontable=999,
            seqtype="protein",
            model=str(model_path),
            report=str(output_path),
            include_features=False,
            threads=1,
            allow_unsafe_model=True,
        )
        localize_main(args)

        with open(output_path, "r", encoding="utf-8") as inp:
            reader = csv.DictReader(inp, delimiter="\t")
            out_rows = list(reader)

        assert len(out_rows) == 3
        pred_map = {row["seq_id"]: row for row in out_rows}
        assert pred_map["seq_sp"]["predicted_class"] == "SP"
        assert pred_map["seq_mtp"]["predicted_class"] == "mTP"
        assert pred_map["seq_perox"]["perox_signal_type"] in ["PTS1", "PTS2", "none"]

    @pytest.mark.ml
    def test_localize_pt_model_uses_sklearn_binary_perox_head(
        self, temp_dir, mock_args
    ):
        pytest.importorskip("torch")
        model_path = temp_dir / "localize_with_perox_head.pt"
        model = {
            "model_type": "targetp_feature_ensemble_v1",
            "feature_names": list(FEATURE_NAMES),
            "localization_model": {
                "mode": "constant",
                "class_label": "noTP",
                "class_order": list(LOCALIZATION_CLASSES),
            },
            "perox_model": {
                "mode": "sklearn_binary",
                "classifier": ConstantBinaryScore(0.73),
                "positive_class": 1,
                "threshold": 0.5,
                "feature_profile": "perox_sequence_v1",
            },
        }
        save_localize_model(model=model, path=str(model_path))

        input_path = temp_dir / "predict_perox_head_input.fasta"
        output_path = temp_dir / "predict_perox_head_output.tsv"
        records = [
            SeqRecord(Seq("MAAAAAAAAAAAAAAASKL"), id="pts1_like", description=""),
            SeqRecord(Seq("MAAAAAAAAAAAAAAAAAA"), id="plain", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            inseqformat="fasta",
            codontable=1,
            seqtype="protein",
            model=str(model_path),
            report=str(output_path),
            include_features=False,
            threads=1,
            allow_unsafe_model=True,
        )
        with pytest.warns(RuntimeWarning, match="Loading a trusted legacy model"):
            localize_main(args)

        with open(output_path, "r", encoding="utf-8") as inp:
            out_rows = list(csv.DictReader(inp, delimiter="\t"))

        assert len(out_rows) == 2
        for row in out_rows:
            assert row["predicted_class"] == "noTP"
            assert float(row["p_peroxisome"]) == pytest.approx(0.73)
        assert out_rows[0]["perox_signal_type"] == "PTS1"
        assert out_rows[1]["perox_signal_type"] == "none"

    def test_localize_rejects_non_triplet_input(self, temp_dir, mock_args):
        model_path = train_test_model(temp_dir=temp_dir, mock_args=mock_args)
        input_path = temp_dir / "bad_len.fasta"
        records = [SeqRecord(Seq("ATGAAATG"), id="bad_len", description="")]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            inseqformat="fasta",
            codontable=1,
            model=str(model_path),
            report="-",
            include_features=False,
            threads=1,
        )
        with pytest.raises(ValueError) as exc_info:
            localize_main(args)
        assert "multiple of three" in str(exc_info.value)

    def test_localize_rejects_internal_stop(self, temp_dir, mock_args):
        model_path = train_test_model(temp_dir=temp_dir, mock_args=mock_args)
        input_path = temp_dir / "internal_stop.fasta"
        records = [SeqRecord(Seq("ATGTAAATG"), id="internal_stop", description="")]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            inseqformat="fasta",
            codontable=1,
            model=str(model_path),
            report="-",
            include_features=False,
            threads=1,
        )
        with pytest.raises(ValueError) as exc_info:
            localize_main(args)
        assert "Internal stop codon" in str(exc_info.value)


@pytest.mark.ml
@pytest.mark.slow
def test_localize_learn_and_predict_bilstm_attention(temp_dir, mock_args):
    pytest.importorskip("torch")
    train_tsv = temp_dir / "train_localize_bilstm.tsv"
    model_path = temp_dir / "localize_model_bilstm.pt"
    build_training_table_for_cv(train_tsv)

    args_train = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        model_arch="bilstm_attention",
        dl_seq_len=60,
        dl_embed_dim=8,
        dl_hidden_dim=8,
        dl_num_layers=1,
        dl_dropout=0.1,
        dl_epochs=2,
        dl_batch_size=8,
        dl_lr=1e-3,
        dl_weight_decay=0.0,
        dl_class_weight=True,
        dl_loss="focal",
        dl_balanced_batch=True,
        dl_seed=1,
        dl_device="cpu",
        cv_folds=0,
        cv_seed=1,
        threads=1,
    )
    localize_learn_main(args_train)
    model = load_localize_model(str(model_path))
    assert model["model_type"] == "bilstm_attention_v1"
    assert model["metadata"]["dl_loss"] == "focal"
    assert model["metadata"]["dl_balanced_batch"] is True
    assert float(model["metadata"]["dl_aux_tp_weight"]) >= 0.0
    assert float(model["metadata"]["dl_aux_ctp_ltp_weight"]) >= 0.0
    assert model["localization_model"].get("use_feature_fusion", False) is True
    assert int(model["localization_model"].get("feature_dim", 0)) > 0

    input_path = temp_dir / "predict_input_bilstm.fasta"
    output_path = temp_dir / "predict_output_bilstm.tsv"
    records = [
        SeqRecord(
            Seq(aa_to_cds("MGPVNQDEGPVNQDEGPVNQDESKL")), id="seq_perox", description=""
        ),
        SeqRecord(
            Seq(aa_to_cds("MKKLLLLLLLLLLAVAVAASAASA")), id="seq_sp", description=""
        ),
        SeqRecord(
            Seq(aa_to_cds("MRRKRRAARAKRRNQAAARRRAA")), id="seq_mtp", description=""
        ),
    ]
    Bio.SeqIO.write(records, str(input_path), "fasta")

    args_pred = mock_args(
        seqfile=str(input_path),
        inseqformat="fasta",
        codontable=1,
        model=str(model_path),
        report=str(output_path),
        include_features=False,
        threads=1,
    )
    localize_main(args_pred)

    with open(output_path, "r", encoding="utf-8") as inp:
        rows = list(csv.DictReader(inp, delimiter="\t"))
    assert len(rows) == 3
    valid = {"noTP", "SP", "mTP", "cTP", "lTP"}
    for row in rows:
        assert row["predicted_class"] in valid

    from cdskit.localize_bilstm import predict_bilstm_attention

    pred_name, pred_probs = predict_bilstm_attention(
        aa_seq="MKKLLLLLLLLLLAVAVAASAASA",
        localization_model=model["localization_model"],
        device="cpu",
        feature_vec=None,
    )
    assert pred_name in valid
    assert sum(pred_probs.values()) == pytest.approx(1.0, abs=1.0e-6)


@pytest.mark.ml
@pytest.mark.slow
def test_localize_learn_bilstm_cross_validation_metrics(temp_dir, mock_args):
    pytest.importorskip("torch")
    train_tsv = temp_dir / "train_localize_bilstm_cv.tsv"
    model_path = temp_dir / "localize_model_bilstm_cv.pt"
    report_path = temp_dir / "localize_report_bilstm_cv.tsv"
    build_training_table_for_cv(train_tsv)

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report=str(report_path),
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        model_arch="bilstm_attention",
        dl_seq_len=60,
        dl_embed_dim=8,
        dl_hidden_dim=8,
        dl_num_layers=1,
        dl_dropout=0.1,
        dl_epochs=1,
        dl_batch_size=8,
        dl_lr=1e-3,
        dl_weight_decay=0.0,
        dl_class_weight=True,
        dl_loss="ce",
        dl_balanced_batch=False,
        dl_seed=2,
        dl_device="cpu",
        cv_folds=2,
        cv_seed=11,
        threads=1,
    )
    localize_learn_main(args)
    assert model_path.exists()
    assert report_path.exists()
    with open(report_path, "r", encoding="utf-8") as inp:
        rows = list(csv.DictReader(inp, delimiter="\t"))
    metrics = {row["metric"]: float(row["value"]) for row in rows}
    assert metrics["cv_folds"] == 2.0
    assert 0.0 <= metrics["cv_class_accuracy_mean"] <= 1.0
    assert 0.0 <= metrics["cv_perox_accuracy_mean"] <= 1.0


@pytest.mark.ml
def test_bilstm_attention_accepts_distillation_soft_labels():
    pytest.importorskip("torch")
    from cdskit.localize_bilstm import fit_bilstm_attention_classifier

    aa_sequences = [
        "MGPVNQDEGPVNQDEGPVNQDE",
        "MKKLLLLLLLLLLAVAVAASAASA",
        "MGPVNQDEGATNVQDEGATNVQDE",
        "MKKLLLLLLLLLLAAVVAASAASA",
    ]
    labels = ["noTP", "SP", "noTP", "SP"]
    soft = np.asarray(
        [
            [0.90, 0.10],
            [0.15, 0.85],
            [0.80, 0.20],
            [0.10, 0.90],
        ],
        dtype=np.float32,
    )

    model = fit_bilstm_attention_classifier(
        aa_sequences=aa_sequences,
        labels=labels,
        class_order=["noTP", "SP"],
        seq_len=40,
        embed_dim=4,
        hidden_dim=4,
        num_layers=1,
        dropout=0.0,
        epochs=1,
        batch_size=4,
        learning_rate=1e-3,
        weight_decay=0.0,
        seed=1,
        use_class_weight=False,
        device="cpu",
        loss_name="ce",
        balanced_batch=False,
        feature_matrix=None,
        soft_label_matrix=soft,
        distill_weight=0.5,
        distill_temperature=2.0,
    )

    assert model["distill_weight"] == pytest.approx(0.5)
    assert model["distill_temperature"] == pytest.approx(2.0)


@pytest.mark.ml
def test_localize_learn_esm_head_head_only_mode(monkeypatch, temp_dir, mock_args):
    torch = pytest.importorskip("torch")
    import cdskit.localize_esm_head as esm_module

    train_tsv = temp_dir / "train_localize_esm.tsv"
    model_path = temp_dir / "localize_model_esm.pt"
    build_training_table_for_cv(train_tsv)

    captured = {}

    def fake_require_transformers():
        return object(), object(), object(), object()

    def fake_fit_esm_head_classifier(
        aa_sequences,
        labels,
        class_order,
        model_name,
        model_local_dir,
        max_len,
        pooling,
        epochs,
        batch_size,
        learning_rate,
        weight_decay,
        seed,
        use_class_weight,
        device,
        model_revision,
        embedding_cache,
    ):
        captured["model_name"] = model_name
        captured["model_local_dir"] = model_local_dir
        captured["model_revision"] = model_revision
        captured["max_len"] = max_len
        captured["pooling"] = pooling
        captured["embedding_cache"] = embedding_cache
        source_type = "local" if str(model_local_dir).strip() != "" else "huggingface"
        n_class = len(class_order)
        in_dim = 8
        return {
            "class_order": list(class_order),
            "model_name": str(model_name),
            "model_local_dir": str(model_local_dir),
            "model_source_type": source_type,
            "max_len": int(max_len),
            "pooling": str(pooling),
            "head_in_dim": int(in_dim),
            "head_state_dict": {
                "weight": torch.zeros((n_class, in_dim), dtype=torch.float32),
                "bias": torch.zeros((n_class,), dtype=torch.float32),
            },
            "device": str(device),
        }

    def fake_predict_esm_head_batch(
        aa_sequences, localization_model, device="cpu", batch_size=128
    ):
        class_order = list(localization_model["class_order"])
        probs = np.zeros((len(aa_sequences), len(class_order)))
        probs[:, 0] = 1.0
        return probs

    monkeypatch.setattr(esm_module, "require_transformers", fake_require_transformers)
    monkeypatch.setattr(
        esm_module, "fit_esm_head_classifier", fake_fit_esm_head_classifier
    )
    monkeypatch.setattr(
        esm_module, "predict_esm_head_batch", fake_predict_esm_head_batch
    )

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        model_arch="esm_head",
        esm_model_name="facebook/esm2_t6_8M_UR50D",
        esm_model_local_dir="",
        esm_pooling="cls",
        esm_max_len=128,
        dl_epochs=1,
        dl_batch_size=8,
        dl_lr=1e-3,
        dl_weight_decay=0.0,
        dl_class_weight=True,
        dl_seed=1,
        dl_device="cpu",
        cv_folds=0,
        cv_seed=1,
        threads=1,
    )
    localize_learn_main(args)
    assert model_path.exists()
    model = load_localize_model(str(model_path))
    assert model["model_type"] == "esm_head_v1"
    assert model["metadata"]["model_arch"] == "esm_head"
    assert model["metadata"]["esm_model_name"] == "facebook/esm2_t6_8M_UR50D"
    assert model["metadata"]["esm_model_local_dir"] == ""
    assert model["localization_model"]["model_source_type"] == "huggingface"
    assert captured["model_local_dir"] == ""
    assert captured["model_name"] == "facebook/esm2_t6_8M_UR50D"
    assert captured["embedding_cache"].max_bytes > 0


def test_localize_learn_rejects_invalid_dl_loss(mock_args):
    args = mock_args(
        training_tsv="dummy.tsv",
        model_out="dummy_model.json",
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        dl_loss="unsupported_loss",
        threads=1,
    )
    with pytest.raises(ValueError) as exc_info:
        localize_learn_main(args)
    assert "--dl_loss should be ce or focal" in str(exc_info.value)


def test_localize_learn_rejects_negative_aux_weight(mock_args):
    args = mock_args(
        training_tsv="dummy.tsv",
        model_out="dummy_model.json",
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        cv_folds=0,
        cv_seed=1,
        dl_aux_tp_weight=-0.1,
        threads=1,
    )
    with pytest.raises(ValueError) as exc_info:
        localize_learn_main(args)
    assert "--dl_aux_tp_weight should be >= 0." in str(exc_info.value)


def test_localize_learn_two_stage_strategy_nearest_centroid(temp_dir, mock_args):
    train_tsv = temp_dir / "train_localize_two_stage.tsv"
    model_path = temp_dir / "localize_model_two_stage.json"
    output_path = temp_dir / "localize_two_stage_output.tsv"
    build_training_table_for_cv(train_tsv)

    args_train = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        localize_strategy="two_stage",
        cv_folds=2,
        cv_seed=7,
        threads=1,
    )
    localize_learn_main(args_train)
    model = load_localize_model(str(model_path))
    assert model["metadata"]["localize_strategy"] == "two_stage"
    assert model["localization_model"]["strategy"] == "two_stage"
    assert "stage1_model" in model["localization_model"]
    assert "stage2_model" in model["localization_model"]

    input_path = temp_dir / "localize_two_stage_input.fasta"
    records = [
        SeqRecord(
            Seq(aa_to_cds("MGPVNQDEGPVNQDEGPVNQDESKL")), id="seq_notp", description=""
        ),
        SeqRecord(
            Seq(aa_to_cds("MKKLLLLLLLLLLAVAVAASAASA")), id="seq_sp", description=""
        ),
        SeqRecord(
            Seq(aa_to_cds("MARRVAAARRLLLLLVVVVVAAST")), id="seq_ltp", description=""
        ),
    ]
    Bio.SeqIO.write(records, str(input_path), "fasta")
    args_pred = mock_args(
        seqfile=str(input_path),
        inseqformat="fasta",
        codontable=1,
        model=str(model_path),
        report=str(output_path),
        include_features=False,
        threads=1,
    )
    localize_main(args_pred)
    with open(output_path, "r", encoding="utf-8") as inp:
        rows = list(csv.DictReader(inp, delimiter="\t"))
    assert len(rows) == 3
    valid = {"noTP", "SP", "mTP", "cTP", "lTP"}
    for row in rows:
        assert row["predicted_class"] in valid


def test_localize_learn_two_stage_ctp_ltp_strategy_nearest_centroid(
    temp_dir, mock_args
):
    train_tsv = temp_dir / "train_localize_two_stage_ctp_ltp.tsv"
    model_path = temp_dir / "localize_model_two_stage_ctp_ltp.json"
    output_path = temp_dir / "localize_two_stage_ctp_ltp_output.tsv"
    build_training_table_for_cv(train_tsv)

    args_train = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        localize_strategy="two_stage_ctp_ltp",
        cv_folds=2,
        cv_seed=13,
        threads=1,
    )
    localize_learn_main(args_train)
    model = load_localize_model(str(model_path))
    assert model["metadata"]["localize_strategy"] == "two_stage_ctp_ltp"
    assert model["localization_model"]["strategy"] == "two_stage_ctp_ltp"
    assert set(model["localization_model"]["stage3_class_order"]) == {"cTP", "lTP"}
    assert "stage3_model" in model["localization_model"]

    input_path = temp_dir / "localize_two_stage_ctp_ltp_input.fasta"
    records = [
        SeqRecord(
            Seq(aa_to_cds("MSTSTSTTSTASSSAATSTASSTT")), id="seq_ctp", description=""
        ),
        SeqRecord(
            Seq(aa_to_cds("MARRVAAARRLLLLLVVVVVAAST")), id="seq_ltp", description=""
        ),
    ]
    Bio.SeqIO.write(records, str(input_path), "fasta")
    args_pred = mock_args(
        seqfile=str(input_path),
        inseqformat="fasta",
        codontable=1,
        model=str(model_path),
        report=str(output_path),
        include_features=False,
        threads=1,
    )
    localize_main(args_pred)
    with open(output_path, "r", encoding="utf-8") as inp:
        rows = list(csv.DictReader(inp, delimiter="\t"))
    assert len(rows) == 2
    valid = {"noTP", "SP", "mTP", "cTP", "lTP"}
    for row in rows:
        assert row["predicted_class"] in valid


def test_predict_two_stage_ctp_ltp_submodel_overrides_ctp_ltp_split():
    model = {
        "model_type": "nearest_centroid_v1",
        "localization_model": {
            "strategy": "two_stage_ctp_ltp",
            "class_order": ["noTP", "SP", "mTP", "cTP", "lTP"],
            "stage1_model": {
                "mode": "constant",
                "class_label": "TP",
                "class_order": ["noTP", "TP"],
            },
            "stage2_model": {
                "mode": "constant",
                "class_label": "cTP",
                "class_order": ["SP", "mTP", "cTP", "lTP"],
            },
            "stage3_model": {
                "mode": "constant",
                "class_label": "lTP",
                "class_order": ["cTP", "lTP"],
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MARRVAAARRLLLLLVVVVVAAST",
        model=model,
    )
    assert pred["predicted_class"] == "lTP"
    assert pred["class_probabilities"]["lTP"] > pred["class_probabilities"]["cTP"]


def test_predict_localization_respects_non_plant_constraints():
    model = {
        "model_type": "nearest_centroid_v1",
        "localization_model": {
            "strategy": "two_stage_ctp_ltp",
            "class_order": ["noTP", "SP", "mTP", "cTP", "lTP"],
            "stage1_model": {
                "mode": "constant",
                "class_label": "TP",
                "class_order": ["noTP", "TP"],
            },
            "stage2_model": {
                "mode": "constant",
                "class_label": "cTP",
                "class_order": ["SP", "mTP", "cTP", "lTP"],
            },
            "stage3_model": {
                "mode": "constant",
                "class_label": "lTP",
                "class_order": ["cTP", "lTP"],
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MARRVAAARRLLLLLVVVVVAAST",
        model=model,
        organism_group="non_plant",
    )
    assert pred["predicted_class"] == "noTP"
    assert pred["class_probabilities"]["cTP"] == pytest.approx(0.0)
    assert pred["class_probabilities"]["lTP"] == pytest.approx(0.0)


def test_predict_targetp_blend_model_combines_base_models_and_thresholds():
    class_order = ["noTP", "SP", "mTP", "cTP", "lTP"]
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "class_order": class_order,
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "noTP",
                        "class_order": class_order,
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "lTP",
                        "class_order": class_order,
                    },
                },
            ],
            "alpha_by_class": {
                "noTP": 1.0,
                "SP": 1.0,
                "mTP": 1.0,
                "cTP": 1.0,
                "lTP": 0.0,
            },
            "class_thresholds": {
                "noTP": 1.0,
                "SP": 1.0,
                "mTP": 1.0,
                "cTP": 1.0,
                "lTP": 0.4,
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MARRVAAARRLLLLLVVVVVAAST",
        model=model,
        organism_group="plant",
    )

    assert pred["predicted_class"] == "lTP"
    assert pred["class_probabilities"]["noTP"] == pytest.approx(0.5)
    assert pred["class_probabilities"]["lTP"] == pytest.approx(0.5)
    assert "targetp_blend_details" in pred


def test_predict_targetp_blend_specialist_can_override_class_prediction():
    class_order = ["noTP", "SP", "mTP", "cTP", "lTP"]
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "class_order": class_order,
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "noTP",
                        "class_order": class_order,
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "noTP",
                        "class_order": class_order,
                    },
                },
            ],
            "alpha_by_class": 0.5,
            "targetp_specialist_postprocess": {
                "enabled": True,
                "sp_models": [ConstantBinaryScore(0.95)],
                "sp_threshold": 0.90,
                "ltp_models": [],
                "ltp_threshold": 0.50,
                "ltp_mass_threshold": 0.20,
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MKKLLLLLLLLLLAVAVAASAASA",
        model=model,
        organism_group="non_plant",
    )

    assert pred["predicted_class"] == "SP"
    assert (
        pred["targetp_blend_details"]["specialist_postprocess"]["sp_positive"] is True
    )


def test_predict_targetp_blend_notp_specialist_can_rescue_non_notp_prediction():
    class_order = ["noTP", "SP", "mTP", "cTP", "lTP"]
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "class_order": class_order,
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
            ],
            "alpha_by_class": 0.5,
            "targetp_specialist_postprocess": {
                "enabled": True,
                "notp_models": [ConstantBinaryScore(0.95)],
                "notp_threshold": 0.90,
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MAGPVNQDEGPVNQDEGATNVQDE",
        model=model,
        organism_group="non_plant",
    )

    details = pred["targetp_blend_details"]["specialist_postprocess"]
    assert pred["predicted_class"] == "noTP"
    assert details["notp_positive"] is True
    assert details["notp_applied"] is True
    assert details["sp_positive"] is False
    assert details["ltp_candidate"] is False


def test_predict_targetp_blend_notp_only_specialist_preserves_low_score_prediction():
    class_order = ["noTP", "SP", "mTP", "cTP", "lTP"]
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "class_order": class_order,
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
            ],
            "alpha_by_class": 0.5,
            "targetp_specialist_postprocess": {
                "enabled": True,
                "notp_models": [ConstantBinaryScore(0.10)],
                "notp_threshold": 0.90,
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MKKLLLLLLLLLLAVAVAASAASA",
        model=model,
        organism_group="non_plant",
    )

    details = pred["targetp_blend_details"]["specialist_postprocess"]
    assert pred["predicted_class"] == "SP"
    assert details["notp_positive"] is False
    assert details["notp_applied"] is False


def test_predict_targetp_blend_reranker_can_override_when_confident():
    class_order = ["noTP", "SP", "mTP", "cTP", "lTP"]
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "class_order": class_order,
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
            ],
            "alpha_by_class": 0.5,
            "targetp_specialist_postprocess": {
                "enabled": True,
                "reranker_models": [
                    ConstantMulticlassScore([0.01, 0.01, 0.01, 0.96, 0.01])
                ],
                "reranker_threshold": 0.90,
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MASTSTSTSTSSRRRGGGGG",
        model=model,
        organism_group="plant",
    )

    details = pred["targetp_blend_details"]["specialist_postprocess"]
    assert pred["predicted_class"] == "cTP"
    assert details["reranker_positive"] is True
    assert details["reranker_class"] == "cTP"


def test_predict_targetp_blend_reranker_uses_class_specific_threshold():
    class_order = ["noTP", "SP", "mTP", "cTP", "lTP"]
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "class_order": class_order,
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
            ],
            "alpha_by_class": 0.5,
            "targetp_specialist_postprocess": {
                "enabled": True,
                "reranker_models": [
                    ConstantMulticlassScore([0.01, 0.01, 0.01, 0.86, 0.11])
                ],
                "reranker_threshold": 0.50,
                "reranker_thresholds": {
                    "noTP": 0.50,
                    "SP": 0.50,
                    "mTP": 0.50,
                    "cTP": 0.90,
                    "lTP": 0.50,
                },
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MASTSTSTSTSSRRRGGGGG",
        model=model,
        organism_group="plant",
    )

    details = pred["targetp_blend_details"]["specialist_postprocess"]
    assert pred["predicted_class"] == "SP"
    assert details["reranker_positive"] is False
    assert details["reranker_class"] == "cTP"
    assert details["reranker_class_threshold"] == pytest.approx(0.90)


def test_targetp_reranker_v2_feature_profile_uses_pair_probabilities():
    aa_seq = "MASTSTSTSTSSRRRGGGGG"
    base_probs = {"noTP": 0.2, "SP": 0.3, "mTP": 0.4, "cTP": 0.1, "lTP": 0.0}
    prob_a = {"noTP": 0.1, "SP": 0.2, "mTP": 0.6, "cTP": 0.1, "lTP": 0.0}
    prob_b = {"noTP": 0.5, "SP": 0.2, "mTP": 0.2, "cTP": 0.1, "lTP": 0.0}
    thresholds = {"noTP": 1.0, "SP": 0.65, "mTP": 1.0, "cTP": 0.8, "lTP": 1.0}

    v1 = _targetp_probability_sequence_feature_vector(
        aa_seq=aa_seq,
        base_probs=base_probs,
        prob_a=prob_a,
        prob_b=prob_b,
        organism_group="plant",
        class_thresholds=thresholds,
    )
    v2 = _targetp_reranker_feature_vector(
        aa_seq=aa_seq,
        base_probs=base_probs,
        prob_a=prob_a,
        prob_b=prob_b,
        organism_group="plant",
        class_thresholds=thresholds,
        feature_profile="targetp_probability_pair_sequence_reranker_v2",
    )
    v2_swapped = _targetp_reranker_feature_vector(
        aa_seq=aa_seq,
        base_probs=base_probs,
        prob_a=prob_b,
        prob_b=prob_a,
        organism_group="plant",
        class_thresholds=thresholds,
        feature_profile="targetp_probability_pair_sequence_reranker_v2",
    )

    assert v2.shape[0] == v1.shape[0] + 36
    assert np.allclose(v2[: v1.shape[0]], v1)
    assert not np.allclose(v2, v2_swapped)


def test_predict_targetp_blend_mtp_notp_specialist_uses_reranker_candidate():
    class_order = ["noTP", "SP", "mTP", "cTP", "lTP"]
    model = {
        "model_type": "targetp_blend_v1",
        "feature_names": [],
        "localization_model": {
            "class_order": class_order,
            "base_models": [
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
                {
                    "model_type": "nearest_centroid_v1",
                    "localization_model": {
                        "mode": "constant",
                        "class_label": "SP",
                        "class_order": class_order,
                    },
                },
            ],
            "alpha_by_class": 0.5,
            "targetp_specialist_postprocess": {
                "enabled": True,
                "reranker_models": [
                    ConstantMulticlassScore([0.05, 0.05, 0.70, 0.10, 0.10])
                ],
                "reranker_threshold": 0.95,
                "mtp_notp_models": [ConstantBinaryScore(0.20)],
                "mtp_notp_threshold": 0.60,
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    pred = predict_localization_and_peroxisome(
        aa_seq="MASTSTSTSTSSRRRGGGGG",
        model=model,
        organism_group="plant",
    )

    details = pred["targetp_blend_details"]["specialist_postprocess"]
    assert details["reranker_positive"] is False
    assert details["reranker_class"] == "mTP"
    assert details["mtp_notp_candidate"] is True
    assert details["mtp_notp_positive"] is False
    assert pred["predicted_class"] == "noTP"


def test_predict_targetp_feature_ensemble_uses_cpu_sklearn_classifier_and_organism_gate():
    aa_seq = "MASTSTSTSTSSRRRGGGGG"
    feature_dim = int(
        extract_targetp_feature_ensemble_features(
            aa_seq=aa_seq,
            organism_group="plant",
        ).shape[0]
    )
    model = {
        "model_type": "targetp_feature_ensemble_v1",
        "feature_names": [],
        "localization_model": {
            "mode": "targetp_feature_ensemble",
            "class_order": ["noTP", "SP", "mTP", "cTP", "lTP"],
            "classifier": ConstantMulticlassScore([0.05, 0.05, 0.05, 0.80, 0.05]),
            "feature_dim": feature_dim,
            "class_thresholds": {
                "noTP": 1.0,
                "SP": 1.0,
                "mTP": 1.0,
                "cTP": 1.0,
                "lTP": 1.0,
            },
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.0,
        },
    }

    plant_pred = predict_localization_and_peroxisome(
        aa_seq=aa_seq,
        model=model,
        organism_group="plant",
    )
    non_plant_pred = predict_localization_and_peroxisome(
        aa_seq=aa_seq,
        model=model,
        organism_group="non_plant",
    )

    assert plant_pred["predicted_class"] == "cTP"
    assert non_plant_pred["predicted_class"] == "noTP"
    assert non_plant_pred["class_probabilities"]["cTP"] == pytest.approx(0.0)


def test_localize_main_batches_targetp_torch_runtime(monkeypatch, temp_dir, mock_args):
    seq_path = temp_dir / "targetp_torch_query.faa"
    Bio.SeqIO.write(
        [
            SeqRecord(Seq("MKKLLLLAA"), id="seq1", description=""),
            SeqRecord(Seq("MASTSTSTST"), id="seq2", description=""),
            SeqRecord(Seq("MRRRAAAAAA"), id="seq3", description=""),
        ],
        str(seq_path),
        "fasta",
    )
    model = {
        "model_type": "targetp_torch_v1",
        "feature_names": list(FEATURE_NAMES),
        "localization_model": {
            "class_order": list(LOCALIZATION_CLASSES),
            "class_thresholds": {
                class_name: 1.0 for class_name in LOCALIZATION_CLASSES
            },
            "config": {"seq_len": 12},
        },
        "perox_model": {
            "mode": "constant",
            "yes_probability": 0.25,
        },
    }
    calls = list()

    def fake_predict_targetp2_torch_batch(
        aa_sequences,
        organism_groups,
        localization_model,
        device="cpu",
        batch_size=512,
    ):
        calls.append(
            {
                "aa_sequences": list(aa_sequences),
                "organism_groups": list(organism_groups),
                "batch_size": int(batch_size),
            }
        )
        return np.asarray(
            [
                [0.05, 0.80, 0.05, 0.05, 0.05],
                [0.70, 0.10, 0.10, 0.05, 0.05],
                [0.05, 0.05, 0.80, 0.05, 0.05],
            ],
            dtype=np.float64,
        )

    monkeypatch.setattr(
        "cdskit.localize.resolve_localize_model_path",
        lambda model, allow_download=True: "dummy-targetp-torch.pt",
    )
    monkeypatch.setattr(
        "cdskit.localize.load_localize_model",
        lambda path: model,
    )
    targetp_torch_module = ModuleType("cdskit.targetp_torch")
    targetp_torch_module.predict_targetp2_torch_batch = (
        fake_predict_targetp2_torch_batch
    )
    torch_module = ModuleType("torch")
    torch_module.set_num_threads = lambda threads: None
    torch_module.set_num_interop_threads = lambda threads: None
    monkeypatch.setitem(sys.modules, "cdskit.targetp_torch", targetp_torch_module)
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    report_path = temp_dir / "targetp_torch_report.tsv"
    args = mock_args(
        seqfile=str(seq_path),
        inseqformat="fasta",
        seqtype="protein",
        model="targetp_torch_v1",
        report=str(report_path),
        include_features=False,
        organism_group="non_plant",
        no_model_download=True,
        codontable=1,
        threads=4,
    )

    localize_main(args)

    assert len(calls) == 1
    assert calls[0]["aa_sequences"] == ["MKKLLLLAA", "MASTSTSTST", "MRRRAAAAAA"]
    assert calls[0]["organism_groups"] == ["non_plant", "non_plant", "non_plant"]
    assert calls[0]["batch_size"] == 512
    with open(report_path, "r", encoding="utf-8") as inp:
        rows = list(csv.DictReader(inp, delimiter="\t"))
    assert [row["predicted_class"] for row in rows] == ["SP", "noTP", "mTP"]
    assert [float(row["p_peroxisome"]) for row in rows] == [0.25, 0.25, 0.25]


def test_localize_learn_predefined_cv_fold_col(temp_dir, mock_args):
    train_tsv = temp_dir / "train_localize_predefined_fold.tsv"
    model_path = temp_dir / "localize_model_predefined_fold.json"
    report_path = temp_dir / "localize_report_predefined_fold.tsv"
    build_training_table_for_cv_with_fold(train_tsv)

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report=str(report_path),
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        cv_folds=0,
        cv_seed=1,
        cv_fold_col="fold_id",
        threads=1,
    )
    localize_learn_main(args)

    model = load_localize_model(str(model_path))
    assert model["metadata"]["cv_predefined_folds"] is True
    assert model["metadata"]["cv_fold_col"] == "fold_id"
    assert model["metadata"]["cv_folds"] == 2
    with open(report_path, "r", encoding="utf-8") as inp:
        metrics = {
            row["metric"]: float(row["value"])
            for row in csv.DictReader(inp, delimiter="\t")
        }
    assert metrics["cv_folds"] == 2.0
    assert 0.0 <= metrics["cv_class_accuracy_mean"] <= 1.0


def test_localize_learn_rejects_missing_predefined_fold_value(temp_dir, mock_args):
    train_tsv = temp_dir / "train_localize_missing_fold.tsv"
    rows = build_training_table_for_cv_with_fold(train_tsv)
    rows[0]["fold_id"] = ""
    with open(train_tsv, "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=["id", "sequence", "localization", "peroxisome", "fold_id"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(temp_dir / "dummy.json"),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        cv_folds=0,
        cv_seed=1,
        cv_fold_col="fold_id",
        threads=1,
    )
    with pytest.raises(ValueError) as exc_info:
        localize_learn_main(args)
    assert 'Missing fold value in column "fold_id"' in str(exc_info.value)


def test_uniprot_cc_label_inference():
    cls, perox, ambiguous = infer_labels_from_uniprot_cc(
        "SUBCELLULAR LOCATION: Chloroplast; Thylakoid lumen. Peroxisome."
    )
    assert cls == "lTP"
    assert perox == "yes"
    assert ambiguous is False


def test_uniprot_cc_lumen_without_thylakoid_is_not_ltp():
    cls, perox, ambiguous = infer_labels_from_uniprot_cc(
        "SUBCELLULAR LOCATION: Endoplasmic reticulum lumen."
    )
    assert cls is None
    assert perox == "unknown"
    assert ambiguous is False

    cls, _, ambiguous = infer_labels_from_uniprot_cc(
        "SUBCELLULAR LOCATION: Plastid, chloroplast thylakoid membrane."
    )
    assert cls == "cTP"
    assert ambiguous is False


def test_postprocess_localization_probabilities_with_temperature_and_thresholds():
    localization_model = {
        "class_order": ["noTP", "SP", "mTP", "cTP", "lTP"],
        "probability_calibration": {
            "method": "temperature",
            "temperature": 2.0,
        },
        "class_thresholds": {
            "noTP": 1.2,
            "SP": 0.8,
            "mTP": 1.0,
            "cTP": 1.0,
            "lTP": 1.0,
        },
    }
    pred, out_probs = postprocess_localization_probabilities(
        class_probs={"noTP": 0.55, "SP": 0.45},
        localization_model=localization_model,
    )
    assert pred == "SP"
    assert abs(sum(out_probs.values()) - 1.0) < 1.0e-9
    assert out_probs["SP"] > 0.45


def test_localize_learn_rejects_postprocess_tuning_without_cv(temp_dir, mock_args):
    train_tsv = temp_dir / "train_localize_no_cv.tsv"
    build_training_table(train_tsv)
    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(temp_dir / "localize_model_no_cv.json"),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        cv_folds=0,
        localize_temperature_scale=True,
        localize_threshold_tune=False,
        threads=1,
    )
    with pytest.raises(ValueError) as exc_info:
        localize_learn_main(args)
    assert (
        "--localize_temperature_scale/--localize_threshold_tune requires cross validation"
        in str(exc_info.value)
    )


def test_localize_learn_postprocess_tuning_writes_metrics(temp_dir, mock_args):
    train_tsv = temp_dir / "train_localize_postproc.tsv"
    model_path = temp_dir / "localize_model_postproc.json"
    report_path = temp_dir / "localize_report_postproc.tsv"
    build_training_table_for_cv(train_tsv)

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report=str(report_path),
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        cv_folds=2,
        cv_seed=3,
        localize_temperature_scale=True,
        localize_threshold_tune=True,
        localize_threshold_objective="macro",
        threads=1,
    )
    localize_learn_main(args)

    model = load_localize_model(str(model_path))
    assert model["metadata"]["localize_temperature_scale"] is True
    assert model["metadata"]["localize_threshold_tune"] is True
    assert (
        model["localization_model"]["probability_calibration"]["method"]
        == "temperature"
    )
    assert model["localization_model"]["probability_calibration"]["temperature"] > 0.0
    assert set(model["localization_model"]["class_thresholds"].keys()) == {
        "noTP",
        "SP",
        "mTP",
        "cTP",
        "lTP",
    }

    with open(report_path, "r", encoding="utf-8") as inp:
        metrics = {
            row["metric"]: float(row["value"])
            for row in csv.DictReader(inp, delimiter="\t")
        }
    assert "cv_postproc_class_accuracy_overall" in metrics
    assert "cv_postproc_class_accuracy_macro5" in metrics
    assert "postproc_temperature" in metrics
    assert "postproc_threshold_noTP" in metrics
    assert 0.0 <= metrics["cv_postproc_class_accuracy_overall"] <= 1.0
    assert 0.0 <= metrics["cv_postproc_class_accuracy_macro5"] <= 1.0


def test_localize_learn_uniprot_download_mocked(monkeypatch, temp_dir, mock_args):
    model_path = temp_dir / "localize_model_from_uniprot.json"
    downloaded_tsv = temp_dir / "downloaded_uniprot.tsv"

    page1 = (
        "Entry\tSequence\tSubcellular location [CC]\n"
        "U1\tMAGPVNQDEGPVNQDEGPVNQDESKL\tPeroxisome.\n"
        "U2\tMKKLLLLLLLLLLAVAVAASAASA\tSecreted.\n"
        "U3\tMRRKRRAARAKRRNQAAARRRAA\tMitochondrion.\n"
    )
    page2 = (
        "Entry\tSequence\tSubcellular location [CC]\n"
        "U4\tMSTSTSTTSTASSSAATSTASSTT\tChloroplast.\n"
        "U5\tMARRVAAARRLLLLLVVVVVAAST\tThylakoid lumen.\n"
    )
    calls = {"n": 0}

    def fake_fetch(url, timeout_sec, retries):
        calls["n"] += 1
        if calls["n"] == 1:
            return (
                page1,
                '<https://rest.uniprot.org/uniprotkb/search?cursor=next>; rel="next"',
            )
        return page2, ""

    monkeypatch.setattr(localize_learn_module, "_fetch_url_text", fake_fetch)

    args = mock_args(
        training_tsv="",
        uniprot_query="taxonomy_id:3702",
        uniprot_preset="none",
        uniprot_reviewed=True,
        uniprot_exclude_fragments=True,
        uniprot_fields="accession,sequence,cc_subcellular_location",
        uniprot_page_size=500,
        uniprot_max_rows=0,
        uniprot_sampling="head",
        uniprot_sampling_seed=1,
        uniprot_timeout_sec=60,
        uniprot_retries=1,
        uniprot_out_tsv=str(downloaded_tsv),
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="protein",
        label_mode="legacy_uniprot_cc",
        localization_col="cc_subcellular_location",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        threads=1,
    )
    localize_learn_main(args)

    assert calls["n"] == 2
    assert model_path.exists()
    assert downloaded_tsv.exists()
    model = load_localize_model(str(model_path))
    assert model["metadata"]["data_source"] == "uniprot_query"
    assert model["metadata"]["uniprot_sampling"] == "head"
    assert model["metadata"]["uniprot_sampling_seed"] == 1
    assert model["metadata"]["num_training_rows"] == 5
    assert model["metadata"]["num_used_rows"] == 5
    assert model["metadata"]["class_counts"]["noTP"] == 1
    assert model["metadata"]["class_counts"]["SP"] == 1
    assert model["metadata"]["class_counts"]["mTP"] == 1
    assert model["metadata"]["class_counts"]["cTP"] == 1
    assert model["metadata"]["class_counts"]["lTP"] == 1


def test_localize_learn_requires_single_data_source(mock_args):
    args_none = mock_args(
        training_tsv="",
        uniprot_query="",
        uniprot_preset="none",
        model_out="dummy.json",
        seq_col="sequence",
        seqtype="protein",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
    )
    with pytest.raises(ValueError) as exc_info_none:
        localize_learn_main(args_none)
    assert "Either --training_tsv or --uniprot_query" in str(exc_info_none.value)

    args_both = mock_args(
        training_tsv="in.tsv",
        uniprot_query="taxonomy_id:3702",
        uniprot_preset="none",
        model_out="dummy.json",
        seq_col="sequence",
        seqtype="protein",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
    )
    with pytest.raises(ValueError) as exc_info_both:
        localize_learn_main(args_both)
    assert "Use either --training_tsv or --uniprot_query" in str(exc_info_both.value)


def test_localize_learn_uniprot_preset_combines_query(monkeypatch, temp_dir, mock_args):
    model_path = temp_dir / "localize_model_preset.json"
    captured = {"query": ""}
    page = (
        "Entry\tSequence\tSubcellular location [CC]\n"
        "U1\tMAGPVNQDEGPVNQDEGPVNQDESKL\tPeroxisome.\n"
        "U2\tMKKLLLLLLLLLLAVAVAASAASA\tSecreted.\n"
        "U3\tMRRKRRAARAKRRNQAAARRRAA\tMitochondrion.\n"
        "U4\tMSTSTSTTSTASSSAATSTASSTT\tChloroplast.\n"
        "U5\tMARRVAAARRLLLLLVVVVVAAST\tThylakoid lumen.\n"
    )

    def fake_fetch(url, timeout_sec, retries):
        parsed = urllib_parse.urlparse(url)
        q = urllib_parse.parse_qs(parsed.query)
        captured["query"] = urllib_parse.unquote_plus(q.get("query", [""])[0])
        return page, ""

    monkeypatch.setattr(localize_learn_module, "_fetch_url_text", fake_fetch)

    args = mock_args(
        training_tsv="",
        uniprot_query="keyword:Transit peptide",
        uniprot_preset="viridiplantae",
        uniprot_reviewed=True,
        uniprot_exclude_fragments=True,
        uniprot_fields="accession,sequence,cc_subcellular_location",
        uniprot_page_size=500,
        uniprot_max_rows=0,
        uniprot_sampling="head",
        uniprot_sampling_seed=1,
        uniprot_timeout_sec=60,
        uniprot_retries=1,
        uniprot_out_tsv="",
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="protein",
        label_mode="legacy_uniprot_cc",
        localization_col="cc_subcellular_location",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        threads=1,
    )
    localize_learn_main(args)

    query_text = captured["query"]
    assert "taxonomy_id:33090" in query_text
    assert "keyword:Transit peptide" in query_text
    assert "reviewed:true" in query_text
    assert "fragment:true" in query_text


def test_resolve_uniprot_query_new_presets():
    q_non_vir, p_non_vir = localize_learn_module.resolve_uniprot_query(
        uniprot_query="",
        uniprot_preset="non_viridiplantae_euk",
    )
    assert p_non_vir == "non_viridiplantae_euk"
    assert q_non_vir == "(taxonomy_id:2759) AND (NOT taxonomy_id:33090)"

    q_protist, p_protist = localize_learn_module.resolve_uniprot_query(
        uniprot_query="",
        uniprot_preset="protist_core",
    )
    assert p_protist == "protist_core"
    assert "taxonomy_id:2759" in q_protist
    assert "NOT taxonomy_id:33090" in q_protist
    assert "NOT taxonomy_id:33208" in q_protist
    assert "NOT taxonomy_id:4751" in q_protist

    q_bac, p_bac = localize_learn_module.resolve_uniprot_query(
        uniprot_query="",
        uniprot_preset="bacteria_hard_negative",
    )
    assert p_bac == "bacteria_hard_negative"
    assert q_bac == "taxonomy_id:2"


def test_resolve_uniprot_query_combines_new_preset_with_user_query():
    q, p = localize_learn_module.resolve_uniprot_query(
        uniprot_query="keyword:Signal peptide",
        uniprot_preset="non_viridiplantae_euk",
    )
    assert p == "non_viridiplantae_euk"
    assert "(taxonomy_id:2759) AND (NOT taxonomy_id:33090)" in q
    assert "keyword:Signal peptide" in q
    assert "AND" in q


def test_fetch_uniprot_training_rows_head_vs_random_sampling(monkeypatch):
    page1 = (
        "Entry\tSequence\tSubcellular location [CC]\n"
        "U1\tMAAA\tSecreted.\n"
        "U2\tMBBB\tMitochondrion.\n"
        "U3\tMCCC\tPeroxisome.\n"
    )
    page2 = (
        "Entry\tSequence\tSubcellular location [CC]\n"
        "U4\tMDDD\tChloroplast.\n"
        "U5\tMEEE\tThylakoid lumen.\n"
        "U6\tMFFF\tCytoplasm.\n"
    )

    calls = {"n": 0}

    def fake_fetch(url, timeout_sec, retries):
        calls["n"] += 1
        if calls["n"] == 1:
            return (
                page1,
                '<https://rest.uniprot.org/uniprotkb/search?cursor=next>; rel="next"',
            )
        return page2, ""

    monkeypatch.setattr(localize_learn_module, "_fetch_url_text", fake_fetch)

    head_rows = localize_learn_module.fetch_uniprot_training_rows(
        query="taxonomy_id:3702",
        fields=["accession", "sequence", "cc_subcellular_location"],
        reviewed=True,
        exclude_fragments=True,
        page_size=500,
        max_rows=2,
        timeout_sec=60,
        retries=1,
        sampling_mode="head",
        sampling_seed=1,
    )
    assert calls["n"] == 1
    assert [row["accession"] for row in head_rows] == ["U1", "U2"]

    calls["n"] = 0
    random_rows_a = localize_learn_module.fetch_uniprot_training_rows(
        query="taxonomy_id:3702",
        fields=["accession", "sequence", "cc_subcellular_location"],
        reviewed=True,
        exclude_fragments=True,
        page_size=500,
        max_rows=2,
        timeout_sec=60,
        retries=1,
        sampling_mode="random",
        sampling_seed=11,
    )
    assert calls["n"] == 2
    assert len(random_rows_a) == 2
    assert set([row["accession"] for row in random_rows_a]).issubset(
        {"U1", "U2", "U3", "U4", "U5", "U6"}
    )

    calls["n"] = 0
    random_rows_b = localize_learn_module.fetch_uniprot_training_rows(
        query="taxonomy_id:3702",
        fields=["accession", "sequence", "cc_subcellular_location"],
        reviewed=True,
        exclude_fragments=True,
        page_size=500,
        max_rows=2,
        timeout_sec=60,
        retries=1,
        sampling_mode="random",
        sampling_seed=11,
    )
    assert [row["accession"] for row in random_rows_a] == [
        row["accession"] for row in random_rows_b
    ]


def test_fetch_uniprot_training_rows_invalid_sampling_mode(monkeypatch):
    def fake_fetch(url, timeout_sec, retries):
        raise AssertionError(
            "HTTP fetch should not be called for invalid sampling mode."
        )

    monkeypatch.setattr(localize_learn_module, "_fetch_url_text", fake_fetch)
    with pytest.raises(ValueError) as exc_info:
        localize_learn_module.fetch_uniprot_training_rows(
            query="taxonomy_id:3702",
            fields=["accession", "sequence", "cc_subcellular_location"],
            reviewed=True,
            exclude_fragments=True,
            page_size=500,
            max_rows=2,
            timeout_sec=60,
            retries=1,
            sampling_mode="unsupported",
            sampling_seed=1,
        )
    assert "--uniprot_sampling should be head or random" in str(exc_info.value)


def test_localize_learn_uniprot_cc_adds_cc_field_not_localization(
    monkeypatch, temp_dir, mock_args
):
    model_path = temp_dir / "localize_model_ccfield.json"
    captured = {"fields": ""}
    page = (
        "Entry\tSequence\tSubcellular location [CC]\n"
        "U1\tMAGPVNQDEGPVNQDEGPVNQDESKL\tPeroxisome.\n"
        "U2\tMKKLLLLLLLLLLAVAVAASAASA\tSecreted.\n"
        "U3\tMRRKRRAARAKRRNQAAARRRAA\tMitochondrion.\n"
        "U4\tMSTSTSTTSTASSSAATSTASSTT\tChloroplast.\n"
        "U5\tMARRVAAARRLLLLLVVVVVAAST\tThylakoid lumen.\n"
    )

    def fake_fetch(url, timeout_sec, retries):
        parsed = urllib_parse.urlparse(url)
        q = urllib_parse.parse_qs(parsed.query)
        captured["fields"] = urllib_parse.unquote_plus(q.get("fields", [""])[0])
        return page, ""

    monkeypatch.setattr(localize_learn_module, "_fetch_url_text", fake_fetch)

    args = mock_args(
        training_tsv="",
        uniprot_query="taxonomy_id:3702",
        uniprot_preset="none",
        uniprot_reviewed=True,
        uniprot_exclude_fragments=True,
        uniprot_fields="accession,sequence",
        uniprot_page_size=500,
        uniprot_max_rows=0,
        uniprot_sampling="head",
        uniprot_sampling_seed=1,
        uniprot_timeout_sec=60,
        uniprot_retries=1,
        uniprot_out_tsv="",
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="protein",
        label_mode="legacy_uniprot_cc",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        threads=1,
    )
    localize_learn_main(args)

    requested_fields = captured["fields"].split(",")
    assert "cc_subcellular_location" in requested_fields
    assert "localization" not in requested_fields


def test_localize_learn_uniprot_explicit_requires_label_fields(
    monkeypatch, temp_dir, mock_args
):
    model_path = temp_dir / "localize_model_explicit_missing_cols.json"

    def fail_fetch(url, timeout_sec, retries):
        raise AssertionError(
            "UniProt HTTP fetch should not be called in this validation test."
        )

    monkeypatch.setattr(localize_learn_module, "_fetch_url_text", fail_fetch)

    args = mock_args(
        training_tsv="",
        uniprot_query="taxonomy_id:3702",
        uniprot_preset="none",
        uniprot_reviewed=True,
        uniprot_exclude_fragments=True,
        uniprot_fields="accession,sequence,cc_subcellular_location",
        uniprot_page_size=500,
        uniprot_max_rows=0,
        uniprot_sampling="head",
        uniprot_sampling_seed=1,
        uniprot_timeout_sec=60,
        uniprot_retries=1,
        uniprot_out_tsv="",
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="protein",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        threads=1,
    )
    with pytest.raises(ValueError) as exc_info:
        localize_learn_main(args)
    message = str(exc_info.value)
    assert "--uniprot_fields should include" in message
    assert "localization" in message
    assert "peroxisome" in message


def test_localize_learn_cross_validation_metrics(temp_dir, mock_args):
    train_tsv = temp_dir / "train_localize_cv.tsv"
    model_path = temp_dir / "localize_model_cv.json"
    report_path = temp_dir / "localize_cv_report.tsv"
    build_training_table_for_cv(train_tsv)

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report=str(report_path),
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        cv_folds=2,
        cv_seed=11,
        threads=1,
    )
    localize_learn_main(args)

    assert model_path.exists()
    assert report_path.exists()
    model = load_localize_model(str(model_path))
    assert model["metadata"]["cv_folds"] == 2
    assert model["metadata"]["cv_seed"] == 11
    assert 0.0 <= model["metadata"]["cv_class_accuracy_mean"] <= 1.0
    assert 0.0 <= model["metadata"]["cv_perox_accuracy_mean"] <= 1.0
    for class_name in ["noTP", "SP", "mTP", "cTP", "lTP"]:
        assert class_name in model["metadata"]["class_train_accuracy_by_class"]
        assert class_name in model["metadata"]["cv_class_accuracy_by_class"]
        assert (
            0.0 <= model["metadata"]["class_train_accuracy_by_class"][class_name] <= 1.0
        )
        assert 0.0 <= model["metadata"]["cv_class_accuracy_by_class"][class_name] <= 1.0

    with open(report_path, "r", encoding="utf-8") as inp:
        reader = csv.DictReader(inp, delimiter="\t")
        rows = list(reader)
    metrics = {row["metric"]: float(row["value"]) for row in rows}
    assert metrics["cv_folds"] == 2.0
    assert 0.0 <= metrics["cv_class_accuracy_mean"] <= 1.0
    assert 0.0 <= metrics["cv_perox_accuracy_mean"] <= 1.0
    assert "cv_fold1_class_accuracy" in metrics
    assert "cv_fold2_class_accuracy" in metrics
    for class_name in ["noTP", "SP", "mTP", "cTP", "lTP"]:
        assert "class_train_accuracy_{}".format(class_name) in metrics
        assert "cv_class_accuracy_{}".format(class_name) in metrics
        assert 0.0 <= metrics["class_train_accuracy_{}".format(class_name)] <= 1.0
        assert 0.0 <= metrics["cv_class_accuracy_{}".format(class_name)] <= 1.0


@pytest.mark.ml
@pytest.mark.slow
def test_localize_learn_cross_validation_allows_missing_classes(temp_dir, mock_args):
    pytest.importorskip("torch")
    train_tsv = temp_dir / "train_localize_small.tsv"
    model_path = temp_dir / "localize_model_small.json"
    rows = [
        {
            "id": "noTP_1",
            "sequence": aa_to_cds("MGPVNQDEGPVNQDEGPVNQDESKL"),
            "localization": "noTP",
            "peroxisome": "yes",
        },
        {
            "id": "noTP_2",
            "sequence": aa_to_cds("MAGPVNQDEGPVNQDEGATNVQDE"),
            "localization": "noTP",
            "peroxisome": "no",
        },
        {
            "id": "SP_1",
            "sequence": aa_to_cds("MKKLLLLLLLLLLAVAVAASAASA"),
            "localization": "SP",
            "peroxisome": "no",
        },
        {
            "id": "SP_2",
            "sequence": aa_to_cds("MKKLLLLLLLLLLAAVVAASAASA"),
            "localization": "SP",
            "peroxisome": "no",
        },
        {
            "id": "mTP_1",
            "sequence": aa_to_cds("MRRKRRAARAKRRNQAAARRRAA"),
            "localization": "mTP",
            "peroxisome": "no",
        },
        {
            "id": "mTP_2",
            "sequence": aa_to_cds("MRRKRRASRAKRRNQAAARRRAA"),
            "localization": "mTP",
            "peroxisome": "no",
        },
        {
            "id": "lTP_1",
            "sequence": aa_to_cds("MARRVAAARRLLLLLVVVVVAAST"),
            "localization": "lTP",
            "peroxisome": "no",
        },
        {
            "id": "lTP_2",
            "sequence": aa_to_cds("MARRVAAARRLLLLLIVVVVAAST"),
            "localization": "lTP",
            "peroxisome": "no",
        },
    ]
    with open(train_tsv, "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=["id", "sequence", "localization", "peroxisome"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        cv_folds=2,
        cv_seed=1,
        model_arch="bilstm_attention",
        dl_seq_len=60,
        dl_embed_dim=8,
        dl_hidden_dim=8,
        dl_num_layers=1,
        dl_dropout=0.1,
        dl_epochs=1,
        dl_batch_size=8,
        dl_lr=1e-3,
        dl_weight_decay=0.0,
        dl_class_weight=True,
        dl_seed=1,
        dl_device="cpu",
        threads=1,
    )
    localize_learn_main(args)
    model = load_localize_model(str(model_path))
    assert model["metadata"]["cv_folds"] == 2
    assert "cv_class_accuracy_by_class" in model["metadata"]
    assert model["metadata"]["class_counts"].get("cTP", 0) == 0


def test_localize_learn_cross_validation_requires_two_samples_per_observed_class(
    temp_dir, mock_args
):
    train_tsv = temp_dir / "train_localize_small_insufficient.tsv"
    model_path = temp_dir / "localize_model_small_insufficient.json"
    build_training_table(train_tsv)

    args = mock_args(
        training_tsv=str(train_tsv),
        model_out=str(model_path),
        report="",
        seq_col="sequence",
        seqtype="dna",
        label_mode="explicit",
        localization_col="localization",
        perox_col="peroxisome",
        skip_ambiguous=True,
        codontable=1,
        cv_folds=2,
        cv_seed=1,
        threads=1,
    )
    with pytest.raises(ValueError) as exc_info:
        localize_learn_main(args)
    assert (
        "Cross validation requires at least 2 samples for each observed class"
        in str(exc_info.value)
    )
