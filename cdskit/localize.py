from functools import partial

import numpy as np

from cdskit.localize_schema import with_model_feature_schema
from cdskit.atomicio import validate_distinct_paths
from cdskit.localize_batch import predict_localization_batch
from cdskit.localize_runtime import (
    PredictionRuntime,
    prediction_runtime,
    current_prediction_runtime,
)
from cdskit.localize_decision import (
    detailed_row,
    DETAIL_FIELDS,
    decision_policy,
    SAFE_POLICY,
)

from cdskit.localize_models import (
    is_pretrained_localize_model_alias,
    resolve_localize_model_path,
)
from cdskit.localize_model import (
    BROAD_FEATURE_NAMES,
    FEATURE_NAMES,
    LOCALIZATION_CLASSES,
    extract_broad_localize_features,
    load_localize_model,
    predict_localization_and_peroxisome,
    predict_multilabel_localization,
    to_canonical_aa_sequence,
    translate_inframe_cds_to_aa,
    write_rows_json,
    write_rows_tsv,
)
from cdskit.util import (
    parallel_map_ordered,
    read_seqs,
    resolve_threads,
    stop_if_invalid_codontable,
    stop_if_not_dna,
    stop_if_not_multiple_of_three,
    stop_if_not_protein,
)


MULTILABEL_MODEL_TYPES = {
    "multilabel_centroid_v1",
    "multilabel_cnn_v1",
    "multilabel_plm_v1",
    "multilabel_plm_lora_v1",
}
SINGLE_LABEL_BATCH_MODEL_TYPES = {
    "bilstm_attention_v1",
    "esm_head_v1",
    "nearest_centroid_v1",
    "targetp_blend_v1",
    "targetp_feature_ensemble_v1",
    "targetp_torch_v1",
}
DEFAULT_LOCALIZE_BATCH_SIZE = 512
DEFAULT_ESM_BATCH_SIZE = 128


def _is_true_arg(value):
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def _float_or_default(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _configure_ml_threads(model, threads):
    def configure_estimators(value):
        if isinstance(value, dict):
            for nested in value.values():
                configure_estimators(nested)
            return
        if isinstance(value, (list, tuple)):
            for nested in value:
                configure_estimators(nested)
            return
        if hasattr(value, "n_jobs"):
            try:
                value.n_jobs = max(1, int(threads))
            except (AttributeError, TypeError, ValueError):
                pass

    configure_estimators(model)
    model_type = str(model.get("model_type", ""))
    if model_type == "targetp_blend_v1":
        for base_model in model.get("localization_model", {}).get("base_models", []):
            if isinstance(base_model, dict):
                _configure_ml_threads(model=base_model, threads=threads)
        return
    if model_type not in {
        "bilstm_attention_v1",
        "esm_head_v1",
        "targetp_torch_v1",
        "multilabel_cnn_v1",
        "multilabel_plm_v1",
        "multilabel_plm_lora_v1",
    }:
        return
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(max(1, int(threads)))
    try:
        torch.set_num_interop_threads(max(1, min(int(threads), 4)))
    except RuntimeError:
        # PyTorch permits configuring inter-op threads only before parallel work.
        pass


def _record_to_aa_sequence(record, codontable, seqtype):
    seqtype = str(seqtype or "dna").strip().lower()
    if seqtype == "protein":
        return to_canonical_aa_sequence(aa_seq=str(record.seq))
    if seqtype == "dna":
        return translate_inframe_cds_to_aa(
            cds_seq=str(record.seq),
            codontable=codontable,
            seq_id=record.id,
        )
    raise ValueError("--seq_type should be dna or protein.")


def _detailed_output(model):
    schema = current_prediction_runtime().report_schema
    safe = decision_policy(model) == SAFE_POLICY
    if schema == "legacy" and (safe or current_prediction_runtime().taxonomy_id):
        raise ValueError(
            "Safe inference and taxonomy constraints require report_schema v2 or model."
        )
    return schema == "v2" or (
        schema == "model" and (safe or bool(current_prediction_runtime().taxonomy_id))
    )


def _predict_single_record(
    record,
    codontable,
    seqtype,
    model,
    include_features,
    organism_group="",
    runtime=None,
):
    with prediction_runtime(runtime or current_prediction_runtime()):
        return _predict_single_record_impl(
            record, codontable, seqtype, model, include_features, organism_group
        )


def _predict_single_record_impl(
    record, codontable, seqtype, model, include_features, organism_group=""
):
    aa_seq = _record_to_aa_sequence(
        record=record,
        codontable=codontable,
        seqtype=seqtype,
    )
    if str(model.get("model_type", "")) in MULTILABEL_MODEL_TYPES:
        pred = predict_multilabel_localization(
            aa_seq=aa_seq,
            model=model,
            kingdom=organism_group,
        )
        class_order = list(model["localization_model"]["class_order"])
        row = {
            "seq_id": record.id,
            "predicted_labels": ";".join(pred["predicted_labels"]),
        }
        for class_name in class_order:
            row["p_{}".format(class_name)] = float(
                pred["class_probabilities"].get(class_name, 0.0)
            )
        if "peroxisome" in class_order:
            row["perox_signal_type"] = pred["perox_signal_type"]
        if include_features:
            for name, value in zip(
                BROAD_FEATURE_NAMES, pred["feature_values"], strict=False
            ):
                row[name] = float(value)
        return (
            detailed_row(row, model, pred, aa_seq) if _detailed_output(model) else row
        )

    pred = predict_localization_and_peroxisome(
        aa_seq=aa_seq,
        model=model,
        organism_group=organism_group,
    )
    row = {
        "seq_id": record.id,
        "predicted_class": pred["predicted_class"],
        "p_noTP": float(pred["class_probabilities"].get("noTP", 0.0)),
        "p_SP": float(pred["class_probabilities"].get("SP", 0.0)),
        "p_mTP": float(pred["class_probabilities"].get("mTP", 0.0)),
        "p_cTP": float(pred["class_probabilities"].get("cTP", 0.0)),
        "p_lTP": float(pred["class_probabilities"].get("lTP", 0.0)),
        "p_peroxisome": float(pred["perox_probability_yes"]),
        "perox_signal_type": pred["perox_signal_type"],
    }
    if include_features:
        for name, value in zip(FEATURE_NAMES, pred["feature_values"], strict=False):
            row[name] = float(value)
    return detailed_row(row, model, pred, aa_seq) if _detailed_output(model) else row


def _row_from_single_label_prediction(
    record_id,
    pred_class,
    class_probs,
    perox_probs,
    perox_signals,
    feature_vec,
    include_features,
):
    row = {
        "seq_id": record_id,
        "predicted_class": pred_class,
        "p_noTP": float(class_probs.get("noTP", 0.0)),
        "p_SP": float(class_probs.get("SP", 0.0)),
        "p_mTP": float(class_probs.get("mTP", 0.0)),
        "p_cTP": float(class_probs.get("cTP", 0.0)),
        "p_lTP": float(class_probs.get("lTP", 0.0)),
        "p_peroxisome": float(perox_probs.get("yes", 0.0)),
        "perox_signal_type": perox_signals["signal_type"],
    }
    if include_features:
        for name, value in zip(FEATURE_NAMES, feature_vec, strict=False):
            row[name] = float(value)
    return row


def _predict_single_label_records_batched(
    records,
    aa_sequences,
    model,
    include_features,
    organism_group="",
):
    predictions = predict_localization_batch(
        aa_sequences,
        model,
        organism_groups=[organism_group] * len(records),
    )
    rows = []
    for record, pred, aa_seq in zip(records, predictions, aa_sequences, strict=True):
        row = _row_from_single_label_prediction(
            record_id=record.id,
            pred_class=pred["predicted_class"],
            class_probs=pred["class_probabilities"],
            perox_probs={"yes": pred["perox_probability_yes"]},
            perox_signals={"signal_type": pred["perox_signal_type"]},
            feature_vec=pred["feature_values"],
            include_features=include_features,
        )
        rows.append(
            detailed_row(row, model, pred, aa_seq) if _detailed_output(model) else row
        )
    return rows


@with_model_feature_schema("model")
def _predict_multilabel_records_batched(
    records,
    aa_sequences,
    model,
    include_features,
    organism_group="",
):
    from cdskit.localize_multilabel_cnn import predict_multilabel_cnn_batch

    localization_model = model["localization_model"]
    feature_rows = [
        extract_broad_localize_features(
            aa_seq=aa_seq,
            kingdom=organism_group,
        )
        for aa_seq in aa_sequences
    ]
    feature_matrix = None
    if int(localization_model.get("feature_dim", 0)) > 0:
        feature_matrix = np.asarray(
            [feature_vec for feature_vec, _ in feature_rows],
            dtype=np.float32,
        )
    if model["model_type"] in {"multilabel_plm_v1", "multilabel_plm_lora_v1"}:
        from cdskit.localize_multilabel_plm import predict_multilabel_plm

        pred = predict_multilabel_plm(
            aa_sequences, localization_model, device="cpu", batch_size=8
        )
    else:
        pred = predict_multilabel_cnn_batch(
            aa_sequences=aa_sequences,
            localization_model=localization_model,
            device="cpu",
            batch_size=DEFAULT_LOCALIZE_BATCH_SIZE,
            feature_matrix=feature_matrix,
            apply_thresholds=True,
        )
    class_order = list(localization_model["class_order"])
    prob_matrix = pred["prob_matrix"]
    pred_matrix = pred["prediction_matrix"]
    rows = list()
    for i, record in enumerate(records):
        feature_vec, perox_signals = feature_rows[i]
        labels = [
            class_order[class_i]
            for class_i in range(len(class_order))
            if int(pred_matrix[i, class_i]) == 1
        ]
        row = {
            "seq_id": record.id,
            "predicted_labels": ";".join(labels),
        }
        for class_i, class_name in enumerate(class_order):
            row["p_{}".format(class_name)] = float(prob_matrix[i, class_i])
        if "peroxisome" in class_order:
            row["perox_signal_type"] = perox_signals["signal_type"]
        if include_features:
            for name, value in zip(BROAD_FEATURE_NAMES, feature_vec, strict=False):
                row[name] = float(value)
        if _detailed_output(model):
            details = {
                key: pred[key][i]
                for key in (
                    "decision_status",
                    "quality_reason",
                    "score_available",
                    "forced_label",
                )
            }
            detailed_row(row, model, details, aa_sequences[i])
        rows.append(row)
    return rows


def _predict_records_batched_if_supported(
    records,
    codontable,
    seqtype,
    model,
    include_features,
    organism_group="",
):
    model_type = str(model.get("model_type", ""))
    if model_type not in SINGLE_LABEL_BATCH_MODEL_TYPES and model_type not in {
        "multilabel_cnn_v1",
        "multilabel_plm_v1",
        "multilabel_plm_lora_v1",
    }:
        return None
    if len(records) == 0:
        return []
    aa_sequences = [
        _record_to_aa_sequence(
            record=record,
            codontable=codontable,
            seqtype=seqtype,
        )
        for record in records
    ]
    if model_type in {
        "multilabel_cnn_v1",
        "multilabel_plm_v1",
        "multilabel_plm_lora_v1",
    }:
        return _predict_multilabel_records_batched(
            records=records,
            aa_sequences=aa_sequences,
            model=model,
            include_features=include_features,
            organism_group=organism_group,
        )
    return _predict_single_label_records_batched(
        records=records,
        aa_sequences=aa_sequences,
        model=model,
        include_features=include_features,
        organism_group=organism_group,
    )


def _resolve_output_fields(include_features, model=None):
    if (
        isinstance(model, dict)
        and str(model.get("model_type", "")) in MULTILABEL_MODEL_TYPES
    ):
        class_order = list(model["localization_model"]["class_order"])
        fields = ["seq_id", "predicted_labels"]
        fields.extend(["p_{}".format(class_name) for class_name in class_order])
        if "peroxisome" in class_order:
            fields.append("perox_signal_type")
        if include_features:
            fields.extend(BROAD_FEATURE_NAMES)
        return fields + DETAIL_FIELDS if _detailed_output(model) else fields

    fields = [
        "seq_id",
        "predicted_class",
        "p_noTP",
        "p_SP",
        "p_mTP",
        "p_cTP",
        "p_lTP",
        "p_peroxisome",
        "perox_signal_type",
    ]
    if include_features:
        fields.extend(FEATURE_NAMES)
    return fields + DETAIL_FIELDS if model and _detailed_output(model) else fields


def localize_main(args):
    allow_download = (
        _is_true_arg(args.model_download)
        if hasattr(args, "model_download")
        else not _is_true_arg(getattr(args, "no_model_download", False))
    )
    with prediction_runtime(
        PredictionRuntime(
            offline=not allow_download,
            decision_policy=getattr(args, "decision_policy", "model"),
            report_schema=getattr(args, "report_schema", "model"),
            taxonomy_id=getattr(args, "taxonomy_id", ""),
        )
    ):
        return _localize_main(args)


def prepare_localize_records(records, seqtype, codontable):
    from cdskit.mask import mask_sequence_string
    from cdskit.pad import process_record_padding
    from Bio.Seq import Seq

    ungap = str.maketrans("", "", "-. \t")
    for record in records:
        seq = str(record.seq).translate(ungap)
        if seqtype == "dna":
            seq = seq.upper().replace("X", "N")
            seq = process_record_padding(
                record.id, seq, codontable, "N", include_report=False
            )["new_seq"]
            seq = mask_sequence_string(
                seq, codontable, "NNN", True, True, preserve_terminal_stop=True
            )
        record.description = record.id
        record.seq = Seq(seq)


def _localize_main(args):
    records = read_seqs(seqfile=args.seqfile, seqformat=args.inseqformat)
    seqtype = str(getattr(args, "seqtype", "dna") or "dna").strip().lower()
    if getattr(args, "prepare_input", False):
        prepare_localize_records(records, seqtype, args.codontable)
    if seqtype == "protein":
        stop_if_not_protein(records=records, label="--seq_file")
    elif seqtype == "dna":
        stop_if_not_dna(records=records, label="--seq_file")
        stop_if_not_multiple_of_three(records=records)
        stop_if_invalid_codontable(codontable=args.codontable, label="--codon_table")
    else:
        raise ValueError("--seq_type should be dna or protein.")

    if hasattr(args, "model_download"):
        allow_model_download = _is_true_arg(args.model_download)
    else:
        allow_model_download = not _is_true_arg(
            getattr(args, "no_model_download", False)
        )
    model_path = resolve_localize_model_path(
        model=args.model,
        allow_download=allow_model_download,
    )
    validate_distinct_paths(inputs=[args.seqfile, model_path], outputs=[args.report])
    allow_unsafe_model = _is_true_arg(
        getattr(args, "allow_unsafe_model", False)
    ) or is_pretrained_localize_model_alias(args.model)
    if allow_unsafe_model:
        model = load_localize_model(path=model_path, allow_unsafe=True)
    else:
        model = load_localize_model(path=model_path)
    if str(model.get("model_type", "")) not in MULTILABEL_MODEL_TYPES:
        model_classes = tuple(model["localization_model"]["class_order"])
        if model_classes != LOCALIZATION_CLASSES:
            txt = "Model class order mismatch: expected {}, got {}. Exiting."
            raise ValueError(
                txt.format(",".join(LOCALIZATION_CLASSES), ",".join(model_classes))
            )

    _detailed_output(model)
    threads = resolve_threads(getattr(args, "threads", 1))
    _configure_ml_threads(model=model, threads=threads)
    rows = _predict_records_batched_if_supported(
        records=records,
        codontable=args.codontable,
        seqtype=seqtype,
        model=model,
        include_features=args.include_features,
        organism_group=getattr(args, "organism_group", ""),
    )
    if rows is None:
        worker = partial(
            _predict_single_record,
            codontable=args.codontable,
            seqtype=seqtype,
            model=model,
            include_features=args.include_features,
            organism_group=getattr(args, "organism_group", ""),
            runtime=current_prediction_runtime(),
        )
        rows = parallel_map_ordered(items=records, worker=worker, threads=threads)

    report_path = args.report
    if report_path == "":
        report_path = "-"
    if report_path.lower().endswith(".json"):
        write_rows_json(rows=rows, output_path=report_path)
    else:
        write_rows_tsv(
            rows=rows,
            output_path=report_path,
            fieldnames=_resolve_output_fields(
                include_features=args.include_features,
                model=model,
            ),
        )
