"""Loading and binary-label preparation for CICIDS 2017 and NSL-KDD files."""

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

LABEL_ALIASES = ("label", "class", "target", "attack")
NORMAL_LABELS = {"normal", "benign", "0", "0.0", "false"}
TARGET_COLUMN = "__enhanced_ids_target"
SAMPLE_RANK_COLUMN = "__enhanced_ids_sample_rank"


def _find_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Data path does not exist: {source}")

    files = sorted(
        path
        for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in {".csv", ".txt"}
    )
    if not files:
        raise FileNotFoundError(
            f"No CSV or TXT data files were found inside: {source}"
        )
    return files


def _read_chunks(file_path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
    """Read large CSVs in chunks; NSL-KDD TXT files have no header row."""
    if file_path.suffix.lower() == ".txt":
        reader = pd.read_csv(
            file_path,
            header=None,
            chunksize=chunk_size,
            low_memory=False,
        )
        for chunk in reader:
            if chunk.shape[1] not in (42, 43):
                raise ValueError(
                    f"{file_path.name} has {chunk.shape[1]} columns. "
                    "An NSL-KDD TXT file should have 42 or 43 columns."
                )
            chunk.columns = NSL_KDD_COLUMNS[: chunk.shape[1]]
            yield chunk
        return

    reader = pd.read_csv(
        file_path,
        chunksize=chunk_size,
        low_memory=False,
    )
    for chunk in reader:
        chunk.columns = [str(column).strip() for column in chunk.columns]
        # CICIDS files may include a saved row-index column.
        keep = [
            column
            for column in chunk.columns
            if not column.lower().startswith("unnamed:")
        ]
        yield chunk.loc[:, keep]


def _find_label_column(
    columns: list[str],
    requested_label_column: str | None,
    file_path: Path,
) -> str:
    cleaned = {str(column).strip().lower(): str(column) for column in columns}
    if requested_label_column:
        key = requested_label_column.strip().lower()
        if key not in cleaned:
            available = ", ".join(str(column) for column in columns)
            raise ValueError(
                f"Label column '{requested_label_column}' was not found in "
                f"{file_path.name}. Available columns: {available}"
            )
        return cleaned[key]

    for alias in LABEL_ALIASES:
        if alias in cleaned:
            return cleaned[alias]
    raise ValueError(
        f"Could not identify a label column in {file_path.name}. "
        "Use --label-column to name it."
    )


def _to_binary_label(value: object) -> int:
    """Map normal/benign traffic to 0 and every attack label to 1."""
    normalized = str(value).strip().lower().rstrip(".")
    if normalized in NORMAL_LABELS:
        return 0
    return 1


def load_binary_dataset(
    source: str | Path,
    label_column: str | None = None,
    max_rows: int = 50_000,
    seed: int = 42,
    chunk_size: int = 100_000,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load one file or a directory of CICIDS CSVs / NSL-KDD TXT files.

    When max_rows is positive, retain a random, approximately balanced sample
    with at most max_rows // 2 examples from each class. Sampling is performed
    while reading, so a large CICIDS folder does not need to be kept in memory.
    Set max_rows=0 to read all rows.
    """
    if max_rows == 1 or max_rows < 0:
        raise ValueError("max_rows must be 0 (all rows) or at least 2.")

    files = _find_files(Path(source))
    rng = np.random.default_rng(seed)
    reservoirs: dict[int, pd.DataFrame] = {0: pd.DataFrame(), 1: pd.DataFrame()}
    all_frames: list[pd.DataFrame] = []

    if max_rows > 0:
        class_caps = {0: max_rows // 2, 1: max_rows - (max_rows // 2)}
    else:
        class_caps = {0: 0, 1: 0}

    for file_path in files:
        try:
            chunks = _read_chunks(file_path, chunk_size)
            for chunk in chunks:
                actual_label_column = _find_label_column(
                    list(chunk.columns), label_column, file_path
                )
                valid = chunk[actual_label_column].notna()
                if not valid.any():
                    continue

                features = chunk.loc[valid].drop(
                    columns=[actual_label_column], errors="ignore"
                )
                # NSL-KDD's difficulty score is metadata, not a traffic feature.
                difficulty_columns = [
                    column
                    for column in features.columns
                    if str(column).strip().lower() == "difficulty"
                ]
                if difficulty_columns:
                    features = features.drop(columns=difficulty_columns)

                binary_labels = (
                    chunk.loc[valid, actual_label_column]
                    .map(_to_binary_label)
                    .astype(np.int8)
                )
                features[TARGET_COLUMN] = binary_labels.to_numpy()

                if max_rows == 0:
                    all_frames.append(features)
                    continue

                for class_label in (0, 1):
                    cap = class_caps[class_label]
                    if cap == 0:
                        continue
                    part = features.loc[
                        features[TARGET_COLUMN] == class_label
                    ].copy()
                    if part.empty:
                        continue
                    part[SAMPLE_RANK_COLUMN] = rng.random(len(part))
                    combined = pd.concat(
                        [reservoirs[class_label], part],
                        ignore_index=True,
                        sort=False,
                    )
                    reservoirs[class_label] = combined.nsmallest(
                        cap, SAMPLE_RANK_COLUMN
                    )
        except Exception as error:
            if isinstance(error, (FileNotFoundError, ValueError)):
                raise
            raise RuntimeError(
                f"Could not read {file_path}. Check that it is a valid "
                "CSV or NSL-KDD TXT file."
            ) from error

    if max_rows == 0:
        if not all_frames:
            raise ValueError("No labeled rows were found in the selected files.")
        data = pd.concat(all_frames, ignore_index=True, sort=False)
    else:
        sampled_frames = [
            reservoir
            for reservoir in reservoirs.values()
            if not reservoir.empty
        ]
        if not sampled_frames:
            raise ValueError("No labeled rows were found in the selected files.")
        data = pd.concat(sampled_frames, ignore_index=True, sort=False)
        data = data.drop(columns=[SAMPLE_RANK_COLUMN], errors="ignore")

    labels = data.pop(TARGET_COLUMN).astype(np.int8).reset_index(drop=True)
    features = data.reset_index(drop=True)
    if features.empty:
        raise ValueError("No input features remain after removing the label.")
    if labels.nunique() < 2:
        raise ValueError(
            "The selected data contains only one class. Include both normal "
            "and attack examples, or choose another data file."
        )
    return features, labels
