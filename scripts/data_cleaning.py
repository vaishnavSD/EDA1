"""Reproducible, chunked cleaning for the EDA1 transaction dataset."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "ecommerce-transactions-raw.csv"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "ecommerce-transactions-cleaned.csv"
)
DEFAULT_SUMMARY = PROJECT_ROOT / "reports" / "data-cleaning-summary.json"

REQUIRED_COLUMNS = {
    "transaction_id",
    "user_id",
    "product_category",
    "product_price",
    "discount_percent",
    "final_price",
    "quantity",
    "transaction_date",
    "payment_mode",
    "order_status",
    "delivery_date",
    "delivery_days",
    "return_flag",
    "return_reason",
    "return_date",
    "seller_rating",
    "customer_rating",
    "buyer_state",
    "seller_state",
    "customer_segment",
    "gst_amount",
    "shipping_cost",
    "refund_amount",
    "device_type",
    "session_duration_min",
    "loyalty_member",
}

NUMERIC_COLUMNS = (
    "product_price",
    "discount_percent",
    "final_price",
    "quantity",
    "delivery_days",
    "return_flag",
    "seller_rating",
    "customer_rating",
    "gst_amount",
    "shipping_cost",
    "refund_amount",
    "session_duration_min",
    "has_reviews",
)

CATEGORICAL_COLUMNS = (
    "transaction_id",
    "user_id",
    "product_id",
    "product_category",
    "sub_category",
    "payment_mode",
    "order_status",
    "return_reason",
    "buyer_state",
    "seller_state",
    "customer_segment",
    "device_type",
    "browser_type",
    "loyalty_member",
)

NULL_TOKENS = {"", "NULL", "NONE", "NAN", "NAT", "NA"}
HASH_KEYS = ("0123456789abcdef", "fedcba9876543210")


def _normalize_null_tokens(values: pd.Series) -> pd.Series:
    strings = values.astype("string").str.strip()
    return strings.mask(strings.str.upper().isin(NULL_TOKENS), pd.NA)


def _row_fingerprints(frame: pd.DataFrame) -> list[tuple[int, int]]:
    """Return two independent, deterministic row hashes for duplicate checks."""
    first = pd.util.hash_pandas_object(
        frame, index=False, hash_key=HASH_KEYS[0]
    ).to_numpy(dtype="uint64")
    second = pd.util.hash_pandas_object(
        frame, index=False, hash_key=HASH_KEYS[1]
    ).to_numpy(dtype="uint64")
    return list(zip(first.tolist(), second.tolist()))


def clean_chunk(frame: pd.DataFrame) -> tuple[pd.DataFrame, Counter[str]]:
    """Clean one raw-data chunk without changing supplied prices or GST."""
    cleaned = frame.copy()
    counts: Counter[str] = Counter()

    for column in cleaned.columns:
        if column in CATEGORICAL_COLUMNS:
            cleaned[column] = _normalize_null_tokens(cleaned[column])

    for column in NUMERIC_COLUMNS:
        if column in cleaned.columns:
            source = _normalize_null_tokens(cleaned[column])
            numeric = pd.to_numeric(source, errors="coerce")
            counts[f"invalid_{column}_values"] += int(
                (source.notna() & numeric.isna()).sum()
            )
            cleaned[column] = numeric

    if "discount_percent" in cleaned.columns:
        discount = cleaned["discount_percent"]
        invalid_discount = discount.notna() & ~discount.between(0, 100)
        counts["out_of_range_discount_rows"] += int(invalid_discount.sum())
        cleaned.loc[invalid_discount, "discount_percent"] = 0

    if "return_flag" in cleaned.columns:
        flags = cleaned["return_flag"]
        invalid_flag = flags.notna() & ~flags.isin([0, 1])
        counts["invalid_return_flag_rows"] += int(invalid_flag.sum())
        cleaned.loc[invalid_flag, "return_flag"] = np.nan

    transaction_source = _normalize_null_tokens(cleaned["transaction_date"])
    transaction_date = pd.to_datetime(transaction_source, errors="coerce")
    counts["invalid_transaction_date_rows"] += int(
        (transaction_source.notna() & transaction_date.isna()).sum()
    )
    cleaned["transaction_date"] = transaction_date

    delivery_source = _normalize_null_tokens(cleaned["delivery_date"])
    delivery_date = pd.to_datetime(delivery_source, errors="coerce")
    counts["invalid_delivery_date_rows"] += int(
        (delivery_source.notna() & delivery_date.isna()).sum()
    )
    invalid_delivery_order = (
        transaction_date.notna()
        & delivery_date.notna()
        & delivery_date.lt(transaction_date)
    )
    counts["delivery_before_transaction_rows"] += int(
        invalid_delivery_order.sum()
    )
    delivery_date = delivery_date.mask(invalid_delivery_order)
    cleaned["delivery_date"] = delivery_date
    cleaned["delivery_days"] = (delivery_date - transaction_date).dt.days

    return_source = _normalize_null_tokens(cleaned["return_date"])
    return_date = pd.to_datetime(return_source, errors="coerce")
    counts["invalid_return_date_rows"] += int(
        (return_source.notna() & return_date.isna()).sum()
    )
    invalid_return_order = (
        transaction_date.notna()
        & return_date.notna()
        & return_date.lt(transaction_date)
    )
    counts["return_before_transaction_rows"] += int(invalid_return_order.sum())
    return_date = return_date.mask(invalid_return_order)
    cleaned["return_date"] = return_date
    cleaned["return_days"] = (return_date - transaction_date).dt.days

    if "payment_mode" in cleaned.columns:
        cleaned["payment_mode"] = cleaned["payment_mode"].fillna("Unknown")

    if "shipping_cost" in cleaned.columns:
        counts["negative_shipping_rows"] += int(
            cleaned["shipping_cost"].lt(0).sum()
        )
        cleaned["shipping_cost_valid"] = cleaned["shipping_cost"].where(
            cleaned["shipping_cost"].ge(0)
        )

    if {"final_price", "quantity"}.issubset(cleaned.columns):
        revenue_ex_gst = cleaned["final_price"] * cleaned["quantity"]
        cleaned["revenue_ex_gst"] = revenue_ex_gst
        cleaned["calculated_gst_18pct"] = revenue_ex_gst * 0.18
        cleaned["revenue_incl_gst_18pct"] = revenue_ex_gst * 1.18
        if "gst_amount" in cleaned.columns:
            comparable = cleaned["gst_amount"].notna() & cleaned[
                "calculated_gst_18pct"
            ].notna()
            counts["gst_amount_mismatch_over_1_cent_rows"] += int(
                (
                    comparable
                    & (
                        cleaned["gst_amount"]
                        - cleaned["calculated_gst_18pct"]
                    ).abs().gt(0.01)
                ).sum()
            )

    counts["cleaned_rows"] += len(cleaned)
    for column in cleaned.columns:
        counts[f"missing_after_cleaning::{column}"] += int(
            cleaned[column].isna().sum()
        )

    return cleaned, counts


def _last_occurrences(
    input_path: Path, chunksize: int
) -> tuple[dict[tuple[int, int], int], int]:
    """Find each exact row's final source position, matching drop_duplicates(keep='last')."""
    last_positions: dict[tuple[int, int], int] = {}
    source_position = 0
    for chunk in pd.read_csv(
        input_path,
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
        low_memory=False,
    ):
        for offset, fingerprint in enumerate(_row_fingerprints(chunk)):
            last_positions[fingerprint] = source_position + offset
        source_position += len(chunk)
    return last_positions, source_position


def clean_file(
    input_path: Path,
    output_path: Path,
    summary_path: Path,
    chunksize: int = 100_000,
) -> dict[str, Any]:
    """Clean a CSV in chunks and atomically write its output and audit summary."""
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    summary_path = summary_path.resolve()
    if input_path == output_path:
        raise ValueError("The cleaned output must not overwrite the raw input.")
    if summary_path in {input_path, output_path}:
        raise ValueError("The audit summary must use a separate file path.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Raw CSV not found: {input_path}")
    if chunksize < 1:
        raise ValueError("chunksize must be a positive integer")

    header = pd.read_csv(input_path, nrows=0).columns.tolist()
    missing_columns = sorted(REQUIRED_COLUMNS.difference(header))
    if missing_columns:
        raise ValueError(
            "The raw CSV is missing required columns: "
            + ", ".join(missing_columns)
        )

    last_positions, raw_rows = _last_occurrences(input_path, chunksize)
    if raw_rows == 0:
        raise ValueError("The raw CSV contains no transaction rows.")
    duplicate_rows = raw_rows - len(last_positions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temp_path.exists():
        temp_path.unlink()

    stats: Counter[str] = Counter()
    stats["raw_rows"] = raw_rows
    stats["exact_duplicate_rows_removed"] = duplicate_rows
    stats["distinct_source_rows"] = len(last_positions)
    source_position = 0
    wrote_header = False

    try:
        for chunk in pd.read_csv(
            input_path,
            dtype=str,
            keep_default_na=False,
            chunksize=chunksize,
            low_memory=False,
        ):
            fingerprints = _row_fingerprints(chunk)
            keep_mask = np.fromiter(
                (
                    last_positions[fingerprint] == source_position + offset
                    for offset, fingerprint in enumerate(fingerprints)
                ),
                dtype=bool,
                count=len(chunk),
            )
            source_position += len(chunk)
            kept = chunk.loc[keep_mask]
            cleaned, chunk_stats = clean_chunk(kept)
            stats.update(chunk_stats)
            cleaned.to_csv(
                temp_path,
                mode="a" if wrote_header else "w",
                header=not wrote_header,
                index=False,
                na_rep="",
                date_format="%Y-%m-%d",
            )
            wrote_header = True

        if not wrote_header:
            raise RuntimeError("No rows were written during cleaning.")
        os.replace(temp_path, output_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    summary: dict[str, Any] = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "cleaning_policy": {
            "duplicates": "Exact duplicate rows removed; keep the last occurrence.",
            "discount_percent": "Non-missing values outside [0, 100] set to 0; supplied final_price is preserved.",
            "dates": "Invalid dates become missing; delivery/return dates before transaction date are removed.",
            "delivery_days": "Recomputed from valid transaction_date and delivery_date.",
            "return_days": "Added as return_date minus transaction_date when valid.",
            "payment_mode": "Blank and common null tokens normalized to Unknown.",
            "shipping_cost": "Original values retained; negative values flagged, not replaced.",
            "revenue": "Derived columns use final_price * quantity, with 18% GST shown separately.",
        },
        "counts": dict(sorted(stats.items())),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    summary = clean_file(args.input, args.output, args.summary, args.chunksize)
    counts = summary["counts"]
    print(f"Raw rows: {counts['raw_rows']:,}")
    print(f"Exact duplicates removed: {counts['exact_duplicate_rows_removed']:,}")
    print(f"Cleaned rows: {counts['cleaned_rows']:,}")
    print(f"Clean CSV: {args.output.resolve()}")
    print(f"Audit summary: {args.summary.resolve()}")


if __name__ == "__main__":
    main()
