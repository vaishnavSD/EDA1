"""Build reproducible charts and PDF reports from the cleaned transaction CSV."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from textwrap import wrap
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "ecommerce-transactions-cleaned.csv"
)
DEFAULT_SUMMARY = PROJECT_ROOT / "reports" / "data-cleaning-summary.json"
REPORT_DIR = PROJECT_ROOT / "reports"
CHART_DIR = PROJECT_ROOT / "visualizations"
USECOLS = [
    "transaction_id",
    "user_id",
    "product_category",
    "final_price",
    "quantity",
    "transaction_date",
    "payment_mode",
    "order_status",
    "delivery_days",
    "return_flag",
    "return_reason",
    "return_days",
    "seller_rating",
    "customer_rating",
    "buyer_state",
    "seller_state",
    "customer_segment",
    "gst_amount",
    "shipping_cost",
    "device_type",
    "session_duration_min",
    "loyalty_member",
]


def _group_name(value: Any) -> str:
    return "(Missing)" if pd.isna(value) or str(value).strip() == "" else str(value)


def _new_group_record() -> dict[str, float]:
    return {
        "rows": 0,
        "revenue": 0.0,
        "return_count": 0,
        "return_observed": 0,
        "returned_revenue": 0.0,
        "delivery_sum": 0.0,
        "delivery_count": 0,
        "rating_sum": 0.0,
        "rating_count": 0,
    }


def _accumulate_group(
    target: dict[str, dict[str, float]], frame: pd.DataFrame, column: str
) -> None:
    labels = frame[column].map(_group_name)
    for label, indexes in labels.groupby(labels, sort=False).groups.items():
        rows = frame.loc[indexes]
        record = target.setdefault(label, _new_group_record())
        record["rows"] += len(rows)
        record["revenue"] += float(rows["revenue"].sum())
        flags = rows["return_flag"]
        valid_flags = flags.isin([0, 1])
        record["return_count"] += int(flags.eq(1).sum())
        record["return_observed"] += int(valid_flags.sum())
        record["returned_revenue"] += float(
            rows.loc[flags.eq(1), "revenue"].sum()
        )
        delivery = rows["delivery_days"].dropna()
        record["delivery_sum"] += float(delivery.sum())
        record["delivery_count"] += len(delivery)
        rating = rows["customer_rating"].dropna()
        record["rating_sum"] += float(rating.sum())
        record["rating_count"] += len(rating)


def _accumulate_correlation(
    target: dict[str, float], left: pd.Series, right: pd.Series
) -> None:
    pair = pd.DataFrame({"x": left, "y": right}).dropna()
    if pair.empty:
        return
    target["n"] += len(pair)
    target["x"] += float(pair["x"].sum())
    target["y"] += float(pair["y"].sum())
    target["xx"] += float(pair["x"].pow(2).sum())
    target["yy"] += float(pair["y"].pow(2).sum())
    target["xy"] += float((pair["x"] * pair["y"]).sum())


def _correlation_value(values: dict[str, float]) -> float | None:
    n = values["n"]
    if n < 2:
        return None
    numerator = values["xy"] - values["x"] * values["y"] / n
    left = values["xx"] - values["x"] ** 2 / n
    right = values["yy"] - values["y"] ** 2 / n
    denominator = np.sqrt(max(left, 0) * max(right, 0))
    return float(numerator / denominator) if denominator > 0 else None


def _mean(total: float, count: float) -> float | None:
    return float(total / count) if count else None


def _summarize(path: Path, chunksize: int) -> dict[str, Any]:
    groups: dict[str, dict[str, dict[str, float]]] = {
        key: {} for key in ["product_category", "buyer_state", "customer_segment", "payment_mode"]
    }
    monthly: dict[str, dict[str, float]] = {}
    weekdays: Counter[str] = Counter()
    reason_counts: Counter[tuple[str, str]] = Counter()
    return_days: Counter[int] = Counter()
    state_payment: Counter[tuple[str, str]] = Counter()
    segment_device: Counter[tuple[str, str]] = Counter()
    delivery_route: dict[str, list[float]] = {
        "Same state": [0.0, 0.0],
        "Different state": [0.0, 0.0],
    }
    monsoon_delivery = {"Monsoon": [0.0, 0.0], "Other months": [0.0, 0.0]}
    user_spend: Counter[str] = Counter()
    user_orders: dict[str, set[str]] = {}
    user_segments: dict[str, set[str]] = {}
    user_loyalty: dict[str, set[str]] = {}
    users_by_state: dict[str, set[str]] = {}
    correlations = {
        "seller_rating_vs_return": dict.fromkeys(["n", "x", "y", "xx", "yy", "xy"], 0.0),
        "delivery_days_vs_customer_rating": dict.fromkeys(
            ["n", "x", "y", "xx", "yy", "xy"], 0.0
        ),
    }
    totals: Counter[str] = Counter()
    years: set[int] = set()
    gst_mismatches = 0

    for chunk in pd.read_csv(path, usecols=USECOLS, chunksize=chunksize, low_memory=False):
        for column in [
            "final_price",
            "quantity",
            "return_flag",
            "delivery_days",
            "customer_rating",
            "seller_rating",
            "return_days",
            "gst_amount",
            "shipping_cost",
            "session_duration_min",
        ]:
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
        chunk["transaction_date"] = pd.to_datetime(
            chunk["transaction_date"], errors="coerce"
        )
        chunk["revenue"] = chunk["final_price"] * chunk["quantity"] * 1.18
        chunk["revenue"] = chunk["revenue"].fillna(0)
        totals["rows"] += len(chunk)
        totals["revenue"] += float(chunk["revenue"].sum())
        totals["return_count"] += int(chunk["return_flag"].eq(1).sum())
        totals["return_observed"] += int(chunk["return_flag"].isin([0, 1]).sum())
        totals["returned_revenue"] += float(
            chunk.loc[chunk["return_flag"].eq(1), "revenue"].sum()
        )
        totals["high_price_rows"] += int(chunk["final_price"].gt(50_000).sum())
        totals["long_delivery_rows"] += int(chunk["delivery_days"].gt(30).sum())
        totals["long_session_rows"] += int(chunk["session_duration_min"].gt(300).sum())
        totals["zero_gst_rows"] += int(chunk["gst_amount"].eq(0).sum())
        totals["negative_shipping_rows"] += int(chunk["shipping_cost"].lt(0).sum())
        comparable_gst = chunk["gst_amount"].notna() & chunk["final_price"].notna() & chunk[
            "quantity"
        ].notna()
        expected_gst = chunk["final_price"] * chunk["quantity"] * 0.18
        gst_mismatches += int(
            (
                comparable_gst
                & (chunk["gst_amount"] - expected_gst).abs().gt(0.01)
            ).sum()
        )

        for key in groups:
            _accumulate_group(groups[key], chunk, key)
        _accumulate_correlation(
            correlations["seller_rating_vs_return"],
            chunk["seller_rating"],
            chunk["return_flag"].where(chunk["return_flag"].isin([0, 1])),
        )
        _accumulate_correlation(
            correlations["delivery_days_vs_customer_rating"],
            chunk["delivery_days"],
            chunk["customer_rating"],
        )

        dates = chunk["transaction_date"]
        chunk_years = dates.dt.year.dropna().astype(int)
        years.update(chunk_years.tolist())
        month_labels = dates.dt.strftime("%Y-%m")
        for label, indexes in month_labels.dropna().groupby(month_labels.dropna()).groups.items():
            rows = chunk.loc[indexes]
            row = monthly.setdefault(
                label,
                {"revenue": 0.0, "rows": 0.0, "returns": 0.0, "return_observed": 0.0},
            )
            row["revenue"] += float(rows["revenue"].sum())
            row["rows"] += len(rows)
            row["returns"] += int(rows["return_flag"].eq(1).sum())
            row["return_observed"] += int(rows["return_flag"].isin([0, 1]).sum())
        weekdays.update(
            dates.dt.day_name().dropna().value_counts().to_dict()
        )

        returned = chunk.loc[
            chunk["return_flag"].eq(1) & chunk["return_reason"].notna()
        ]
        if not returned.empty:
            reason_counts.update(
                returned.groupby(["product_category", "return_reason"], dropna=False)
                .size()
                .to_dict()
            )
        valid_return_days = chunk.loc[
            chunk["return_flag"].eq(1) & chunk["return_days"].ge(0), "return_days"
        ].astype(int)
        return_days.update(valid_return_days.value_counts().to_dict())

        for (state, payment), count in chunk.groupby(
            ["buyer_state", "payment_mode"], dropna=False
        ).size().items():
            state_payment[(_group_name(state), _group_name(payment))] += int(count)
        for (segment, device), count in chunk.groupby(
            ["customer_segment", "device_type"], dropna=False
        ).size().items():
            segment_device[(_group_name(segment), _group_name(device))] += int(count)
        same_state = chunk["buyer_state"].notna() & chunk["seller_state"].notna() & chunk[
            "buyer_state"
        ].eq(chunk["seller_state"])
        for label, mask in [
            ("Same state", same_state),
            ("Different state", ~same_state & chunk["buyer_state"].notna() & chunk["seller_state"].notna()),
        ]:
            days = chunk.loc[mask, "delivery_days"].dropna()
            delivery_route[label][0] += float(days.sum())
            delivery_route[label][1] += len(days)
        monsoon = dates.dt.month.between(6, 9)
        for label, mask in [
            ("Monsoon", monsoon),
            ("Other months", dates.notna() & ~monsoon),
        ]:
            days = chunk.loc[mask, "delivery_days"].dropna()
            monsoon_delivery[label][0] += float(days.sum())
            monsoon_delivery[label][1] += len(days)

        valid_users = chunk.loc[chunk["user_id"].notna()].copy()
        for user, amount in valid_users.groupby("user_id")["revenue"].sum().items():
            user_spend[str(user)] += float(amount)
        order_pairs = valid_users.loc[
            valid_users["transaction_id"].notna(), ["user_id", "transaction_id"]
        ].drop_duplicates()
        for user, order in order_pairs.itertuples(index=False, name=None):
            user_orders.setdefault(str(user), set()).add(str(order))
        for column, store in [
            ("customer_segment", user_segments),
            ("loyalty_member", user_loyalty),
        ]:
            labels = valid_users.loc[
                valid_users[column].notna(), ["user_id", column]
            ].drop_duplicates()
            for user, value in labels.itertuples(index=False, name=None):
                store.setdefault(str(user), set()).add(str(value))
        state_users = valid_users.loc[
            valid_users["buyer_state"].notna(), ["buyer_state", "user_id"]
        ].drop_duplicates()
        for state, user in state_users.itertuples(index=False, name=None):
            users_by_state.setdefault(str(state), set()).add(str(user))

    total_rows = int(totals["rows"])
    return_rate = (
        100 * totals["return_count"] / totals["return_observed"]
        if totals["return_observed"]
        else None
    )
    stable_segment_users: dict[str, list[str]] = {}
    inconsistent_segment_users = 0
    for user, labels in user_segments.items():
        if len(labels) == 1:
            stable_segment_users.setdefault(next(iter(labels)), []).append(user)
        else:
            inconsistent_segment_users += 1
    segment_clv = {
        segment: {
            "users": len(users),
            "average_3_year_spend": _mean(
                sum(user_spend.get(user, 0.0) for user in users), len(users)
            ),
            "total_spend": sum(user_spend.get(user, 0.0) for user in users),
        }
        for segment, users in stable_segment_users.items()
    }
    loyalty_summary: dict[str, dict[str, float | int | None]] = {}
    for user, labels in user_loyalty.items():
        if len(labels) == 1:
            label = next(iter(labels))
            record = loyalty_summary.setdefault(
                label, {"users": 0, "repeat_users": 0, "orders": 0, "average_orders": 0.0}
            )
            orders = len(user_orders.get(user, set()))
            record["users"] += 1
            record["repeat_users"] += int(orders > 1)
            record["orders"] += orders
    for record in loyalty_summary.values():
        record["average_orders"] = _mean(record["orders"], record["users"])
        record["repeat_rate_pct"] = (
            100 * record["repeat_users"] / record["users"]
            if record["users"]
            else None
        )
    order_counts = [len(orders) for orders in user_orders.values()]
    repeat_purchase = {
        "unique_users": len(user_spend),
        "repeat_users": sum(count > 1 for count in order_counts),
        "repeat_users_pct": (
            100 * sum(count > 1 for count in order_counts) / len(user_spend)
            if user_spend
            else None
        ),
        "average_orders_per_user": _mean(sum(order_counts), len(user_spend)),
        "maximum_orders_per_user": max(order_counts, default=0),
    }
    device_mix_by_segment: dict[str, list[dict[str, Any]]] = {}
    segment_device_totals: Counter[str] = Counter()
    for (segment, _device), count in segment_device.items():
        segment_device_totals[segment] += count
    for (segment, device), count in segment_device.items():
        device_mix_by_segment.setdefault(segment, []).append(
            {
                "device": device,
                "rows": count,
                "share_pct": (
                    100 * count / segment_device_totals[segment]
                    if segment_device_totals[segment]
                    else None
                ),
            }
        )

    monthly = dict(sorted(monthly.items()))
    return {
        "total_rows": total_rows,
        "unique_customers": len(user_spend),
        "total_revenue_incl_gst": float(totals["revenue"]),
        "return_count": int(totals["return_count"]),
        "return_rate_pct": float(return_rate) if return_rate is not None else None,
        "return_observed_rows": int(totals["return_observed"]),
        "returned_revenue_incl_gst": float(totals["returned_revenue"]),
        "average_returned_row_revenue": _mean(
            totals["returned_revenue"], totals["return_count"]
        ),
        "years": sorted(years),
        "covered_months": len(monthly),
        "category": groups["product_category"],
        "state": groups["buyer_state"],
        "segment": groups["customer_segment"],
        "payment": groups["payment_mode"],
        "monthly": monthly,
        "weekday_rows": dict(weekdays),
        "return_reasons": [
            {"category": category, "reason": reason, "count": count}
            for (category, reason), count in reason_counts.most_common()
        ],
        "return_days_distribution": dict(sorted(return_days.items())),
        "state_payment_counts": [
            {"state": state, "payment_mode": payment, "rows": count}
            for (state, payment), count in state_payment.items()
        ],
        "segment_device_counts": [
            {"segment": segment, "device": device, "rows": count}
            for (segment, device), count in segment_device.items()
        ],
        "device_mix_by_segment": device_mix_by_segment,
        "delivery_route_average_days": {
            label: _mean(total, count) for label, (total, count) in delivery_route.items()
        },
        "monsoon_average_delivery_days": {
            label: _mean(total, count) for label, (total, count) in monsoon_delivery.items()
        },
        "seller_rating_return_correlation": _correlation_value(
            correlations["seller_rating_vs_return"]
        ),
        "delivery_rating_correlation": _correlation_value(
            correlations["delivery_days_vs_customer_rating"]
        ),
        "segment_clv": segment_clv,
        "repeat_purchase": repeat_purchase,
        "users_with_inconsistent_segment": inconsistent_segment_users,
        "stable_loyalty_summary": loyalty_summary,
        "customers_by_state": {
            state: len(users) for state, users in users_by_state.items()
        },
        "extremes": {
            "final_price_over_50000_rows": int(totals["high_price_rows"]),
            "delivery_over_30_days_rows": int(totals["long_delivery_rows"]),
            "session_over_5_hours_rows": int(totals["long_session_rows"]),
            "zero_gst_rows": int(totals["zero_gst_rows"]),
            "negative_shipping_rows": int(totals["negative_shipping_rows"]),
            "gst_mismatch_over_1_cent_rows": gst_mismatches,
        },
    }


def _return_rate(record: dict[str, float]) -> float | None:
    return (
        100 * record["return_count"] / record["return_observed"]
        if record["return_observed"]
        else None
    )


def _draw_category_returns(metrics: dict[str, Any], ax: Any) -> None:
    data = [
        (name, _return_rate(record))
        for name, record in metrics["category"].items()
        if _return_rate(record) is not None
    ]
    data.sort(key=lambda item: item[1], reverse=True)
    ax.bar([item[0] for item in data], [item[1] for item in data], color="#4472C4")
    ax.set_ylabel("Flagged returns (%)")
    ax.set_title("Return rate by product category")
    ax.tick_params(axis="x", rotation=25)


def _draw_state_revenue(metrics: dict[str, Any], ax: Any) -> None:
    data = sorted(
        metrics["state"].items(), key=lambda item: item[1]["revenue"], reverse=True
    )[:10]
    ax.barh(
        [item[0] for item in reversed(data)],
        [item[1]["revenue"] / 1_000_000 for item in reversed(data)],
        color="#70AD47",
    )
    ax.set_xlabel("Revenue incl. assumed 18% GST (₹ million)")
    ax.set_title("Top 10 buyer states by billed revenue")


def _draw_monthly_revenue(metrics: dict[str, Any], ax: Any) -> None:
    dates = pd.to_datetime(list(metrics["monthly"].keys()), format="%Y-%m")
    revenues = [record["revenue"] / 1_000_000 for record in metrics["monthly"].values()]
    ax.plot(dates, revenues, marker="o", linewidth=1.5, color="#4472C4")
    ax.set_ylabel("Revenue (₹ million)")
    ax.set_title("Monthly revenue trend")
    ax.tick_params(axis="x", rotation=35)


def _draw_payment_mix(metrics: dict[str, Any], ax: Any) -> None:
    data = sorted(
        metrics["payment"].items(), key=lambda item: item[1]["rows"], reverse=True
    )
    ax.bar(
        [item[0] for item in data],
        [item[1]["rows"] * 100 / metrics["total_rows"] for item in data],
        color="#ED7D31",
    )
    ax.set_ylabel("Share of transaction rows (%)")
    ax.set_title("Payment-mode mix")
    ax.tick_params(axis="x", rotation=20)


def _draw_delivery_category(metrics: dict[str, Any], ax: Any) -> None:
    data = []
    for name, record in metrics["category"].items():
        average = _mean(record["delivery_sum"], record["delivery_count"])
        if average is not None:
            data.append((name, average))
    data.sort(key=lambda item: item[1], reverse=True)
    ax.bar([item[0] for item in data], [item[1] for item in data], color="#5B9BD5")
    ax.set_ylabel("Average delivery days")
    ax.set_title("Average delivery duration by category")
    ax.tick_params(axis="x", rotation=25)


def _draw_return_reasons(metrics: dict[str, Any], ax: Any) -> None:
    reasons = metrics["return_reasons"][:8]
    labels = [f"{item['category']} — {item['reason']}" for item in reasons]
    ax.barh(list(reversed(labels)), [item["count"] for item in reversed(reasons)], color="#A5A5A5")
    ax.set_xlabel("Returned transaction rows")
    ax.set_title("Most common category and return-reason pairs")


def _draw_return_days(metrics: dict[str, Any], ax: Any) -> None:
    distribution = metrics["return_days_distribution"]
    days = sorted(int(day) for day in distribution)
    counts = [distribution[str(day)] if str(day) in distribution else distribution[day] for day in days]
    ax.plot(days, np.cumsum(counts) / max(sum(counts), 1) * 100, color="#C00000")
    ax.axhline(80, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Days from transaction to return")
    ax.set_ylabel("Cumulative returns (%)")
    ax.set_title("Cumulative return timing")


def _save_charts(metrics: dict[str, Any]) -> dict[str, Callable[[Any], None]]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plots: dict[str, Callable[[Any], None]] = {
        "category-return-rates.png": lambda ax: _draw_category_returns(metrics, ax),
        "state-revenue-top-10.png": lambda ax: _draw_state_revenue(metrics, ax),
        "monthly-revenue.png": lambda ax: _draw_monthly_revenue(metrics, ax),
        "payment-mode-mix.png": lambda ax: _draw_payment_mix(metrics, ax),
        "delivery-days-by-category.png": lambda ax: _draw_delivery_category(metrics, ax),
        "return-reasons.png": lambda ax: _draw_return_reasons(metrics, ax),
        "return-timing.png": lambda ax: _draw_return_days(metrics, ax),
    }
    for filename, draw in plots.items():
        fig, ax = plt.subplots(figsize=(9, 4.8))
        draw(ax)
        fig.tight_layout()
        fig.savefig(CHART_DIR / filename, dpi=160)
        plt.close(fig)
    return plots


def _money(value: float | None) -> str:
    return "Not available" if value is None else f"₹{value:,.0f}"


def _percentage(value: float | None) -> str:
    return "Not available" if value is None else f"{value:.2f}%"


def _top_item(
    values: dict[str, dict[str, float]], metric: str
) -> tuple[str, dict[str, float]] | None:
    return max(values.items(), key=lambda item: item[1][metric]) if values else None


def _pdf_page(
    pdf: PdfPages,
    title: str,
    bullets: list[str],
    draw: Callable[[Any], None] | None = None,
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.94, title, fontsize=18, weight="bold", va="top")
    y = 0.88
    for bullet in bullets:
        lines = wrap(bullet, width=96) or [""]
        fig.text(0.09, y, "• " + lines[0], fontsize=10.5, va="top")
        y -= 0.032
        for line in lines[1:]:
            fig.text(0.115, y, line, fontsize=10.5, va="top")
            y -= 0.027
        y -= 0.014
    if draw:
        ax = fig.add_axes([0.11, 0.08, 0.80, 0.39])
        draw(ax)
    pdf.savefig(fig)
    plt.close(fig)


def _write_reports(
    metrics: dict[str, Any], audit_path: Path, plots: dict[str, Callable[[Any], None]]
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    counts = audit["counts"]
    categories = metrics["category"]
    top_return = max(
        (
            (name, _return_rate(record))
            for name, record in categories.items()
            if _return_rate(record) is not None
        ),
        key=lambda item: item[1],
        default=("Not available", None),
    )
    state = _top_item(metrics["state"], "revenue")
    state_revenue = sorted(
        (
            (name, record["revenue"])
            for name, record in metrics["state"].items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    top_two_state_share = (
        100
        * sum(revenue for _, revenue in state_revenue[:2])
        / metrics["total_revenue_incl_gst"]
        if metrics["total_revenue_incl_gst"]
        else None
    )
    state_payment_totals: Counter[str] = Counter()
    for row in metrics["state_payment_counts"]:
        state_payment_totals[row["state"]] += row["rows"]
    top_state_for_mode = {}
    for mode in ["UPI", "COD"]:
        candidates = [
            (
                row["state"],
                100 * row["rows"] / state_payment_totals[row["state"]],
            )
            for row in metrics["state_payment_counts"]
            if row["payment_mode"] == mode and state_payment_totals[row["state"]]
        ]
        top_state_for_mode[mode] = max(candidates, key=lambda item: item[1], default=None)
    payment_rows = metrics["payment"]
    cod_rows = payment_rows.get("COD", {}).get("rows", 0)
    observed_years = max(len(metrics["years"]), 1)
    savings_low = cod_rows * 0.20 * 50 / observed_years
    savings_high = cod_rows * 0.20 * 100 / observed_years
    return_rate = metrics["return_rate_pct"] or 0
    one_point_fewer_returns = max(
        0,
        metrics["total_rows"] * 0.01,
    )
    return_value_scenario = (
        one_point_fewer_returns * (metrics["average_returned_row_revenue"] or 0)
    )
    customer_count = metrics["unique_customers"]
    average_row_revenue = metrics["total_revenue_incl_gst"] / max(
        metrics["total_rows"], 1
    )
    repeat_scenario_value = customer_count * 0.01 * average_row_revenue

    cleaning_pdf = REPORT_DIR / "data-cleaning-report.pdf"
    with PdfPages(cleaning_pdf) as pdf:
        _pdf_page(
            pdf,
            "Data Cleaning Report — E-commerce Transactions",
            [
                f"Source rows: {counts.get('raw_rows', 0):,}; exact duplicate rows removed: {counts.get('exact_duplicate_rows_removed', 0):,}; retained rows: {counts.get('cleaned_rows', 0):,}.",
                "The raw CSV is retained unchanged under data/raw. The cleaned CSV is generated in chunks and replaces its destination only after a successful write.",
                "The cleaning pass preserves supplied final_price and gst_amount. Revenue reporting applies the requested formula: final_price × quantity × 1.18.",
                "Cleaned records cover transaction years " + (", ".join(map(str, metrics["years"])) or "not available") + f", across {metrics['covered_months']} observed calendar months.",
            ],
        )
        _pdf_page(
            pdf,
            "Data Quality Checks and Findings",
            [
                f"Invalid transaction dates: {counts.get('invalid_transaction_date_rows', 0):,}; invalid delivery dates: {counts.get('invalid_delivery_date_rows', 0):,}; invalid return dates: {counts.get('invalid_return_date_rows', 0):,}.",
                f"Delivery dates before transaction: {counts.get('delivery_before_transaction_rows', 0):,}; return dates before transaction: {counts.get('return_before_transaction_rows', 0):,}.",
                f"Out-of-range discounts reset to zero: {counts.get('out_of_range_discount_rows', 0):,}; invalid return flags set missing: {counts.get('invalid_return_flag_rows', 0):,}.",
                f"Negative shipping values retained and flagged: {metrics['extremes']['negative_shipping_rows']:,}; zero GST rows: {metrics['extremes']['zero_gst_rows']:,}; GST values differing from 18% by over ₹0.01: {metrics['extremes']['gst_mismatch_over_1_cent_rows']:,}.",
                f"High-price rows (>₹50,000): {metrics['extremes']['final_price_over_50000_rows']:,}; delivery delays (>30 days): {metrics['extremes']['delivery_over_30_days_rows']:,}; sessions (>5 hours): {metrics['extremes']['session_over_5_hours_rows']:,}.",
                "Per-column missing-value counts are recorded in reports/data-cleaning-summary.json for traceability.",
            ],
        )
        _pdf_page(
            pdf,
            "Cleaning Rules, Assumptions and Limitations",
            [
                "Exact duplicate source rows are removed while retaining the last occurrence. The duplicate pass uses deterministic row fingerprints across chunks.",
                "Invalid dates become missing; delivery and return dates earlier than the transaction date are removed. Delivery duration is recalculated from valid dates.",
                "Blank/common null payment labels become Unknown. Negative shipping costs remain in the data and are excluded only from valid-cost calculations.",
                "Non-missing discounts outside 0–100 are set to zero, but supplied final_price is never reconstructed or overwritten.",
                "The 18% GST calculation is an analysis assumption requested for this project, not a tax/legal determination. Source GST discrepancies are reported, not silently corrected.",
                "The source contains no cost of goods sold, promised delivery/SLA date, urban/rural mapping, or geographic distance. Profit margin, on-time rate, and true distance effects cannot be established.",
            ],
        )

    eda_pdf = REPORT_DIR / "eda-report.pdf"
    best_category = _top_item(categories, "revenue")
    best_state_name = state[0] if state else "Not available"
    return_80_day = None
    return_distribution = metrics["return_days_distribution"]
    day_total = sum(return_distribution.values())
    if day_total:
        cumulative = 0
        for day, count in sorted(
            ((int(day), count) for day, count in return_distribution.items())
        ):
            cumulative += count
            if cumulative / day_total >= 0.8:
                return_80_day = day
                break
    with PdfPages(eda_pdf) as pdf:
        _pdf_page(
            pdf,
            "E-commerce EDA — Business Overview",
            [
                f"{metrics['total_rows']:,} cleaned transaction rows produced billed revenue of {_money(metrics['total_revenue_incl_gst'])} using final_price × quantity × 1.18.",
                f"Flagged return rate: {_percentage(metrics['return_rate_pct'])} across rows with a valid return flag ({metrics['return_observed_rows']:,} rows).",
                f"Highest-revenue category: {best_category[0] if best_category else 'Not available'}; highest-revenue buyer state: {best_state_name}.",
                f"The top two buyer states account for {_percentage(top_two_state_share)} of billed revenue, a concentration metric rather than a market-share estimate.",
                "The line chart is a historical description, not a forecast. Three years of monthly data are insufficient to establish causality or a robust predictive model.",
            ],
            plots["monthly-revenue.png"],
        )
        _pdf_page(
            pdf,
            "Returns — Category, Reason and Timing",
            [
                f"Highest observed category return rate: {top_return[0]} at {_percentage(top_return[1])}; category rankings should be interpreted with each category's transaction volume.",
                "Return reasons are ranked from records with return_flag=1 and a non-missing reason; blanks are not inferred.",
                f"{'80%' if return_80_day is not None else 'No valid return-day observations'} of returns with a valid return date occurred within {return_80_day} days." if return_80_day is not None else "Return timing could not be calculated because no valid return-day observations were found.",
                f"Seller rating and return likelihood correlation: {metrics['seller_rating_return_correlation'] if metrics['seller_rating_return_correlation'] is not None else 'not available'} (Pearson correlation; descriptive, not causal).",
            ],
            plots["category-return-rates.png"],
        )
        _pdf_page(
            pdf,
            "Delivery Performance",
            [
                "The dataset has actual delivery dates/duration but no promised delivery date or SLA; on-time delivery percentages cannot be computed reliably.",
                "Average delivery duration by category is shown below. This is elapsed time, not an on-time rate.",
                f"Same-state vs different-state average delivery days: {metrics['delivery_route_average_days'].get('Same state')} vs {metrics['delivery_route_average_days'].get('Different state')}; state match is only a coarse proxy for distance.",
                f"Monsoon (June–September) vs other-month average delivery days: {metrics['monsoon_average_delivery_days'].get('Monsoon')} vs {metrics['monsoon_average_delivery_days'].get('Other months')}.",
                f"Delivery duration/customer rating correlation: {metrics['delivery_rating_correlation'] if metrics['delivery_rating_correlation'] is not None else 'not available'}; association does not establish cause.",
            ],
            plots["delivery-days-by-category.png"],
        )
        _pdf_page(
            pdf,
            "Payments and Customer Experience",
            [
                f"COD represents {100 * cod_rows / max(metrics['total_rows'], 1):.2f}% of transaction rows. The displayed mix is based on observed payment labels.",
                f"Scenario: redirect 20% of COD transactions, at the supplied ₹50–₹100 cost assumption, for estimated savings of ₹{savings_low:,.0f}–₹{savings_high:,.0f} per observed calendar year. This is a scenario, not realized savings.",
                "Payment adoption differs by state and segment; transaction counts do not prove customer preference where the same customer contributes multiple rows.",
                f"Highest observed state-level UPI mix: {top_state_for_mode['UPI']}; highest COD mix: {top_state_for_mode['COD']}.",
                "Payment mix by segment and device is provided in reports/eda-metrics.json for follow-up targeting.",
                "Customer ratings are observational. No causal claim is made about payment mode or delivery experience.",
            ],
            plots["payment-mode-mix.png"],
        )
        _pdf_page(
            pdf,
            "Regional and Category Performance",
            [
                f"Highest-revenue state: {best_state_name} ({_money(state[1]['revenue']) if state else 'not available'}); customer counts are distinct users per buyer state.",
                "Revenue includes the assumed 18% GST and quantity. These billed values are not profit.",
                "Category-level profit margin cannot be computed because cost of goods sold is absent. Shipping costs alone are not product cost.",
                "State ranking is not market penetration: population, addressable market size and acquisition spend are not provided.",
            ],
            plots["state-revenue-top-10.png"],
        )
        _pdf_page(
            pdf,
            "Customers, Seasonality and Data Anomalies",
            [
                f"Stable customer-segment CLV is computed as total 2022–2024 billed spend per user only where the segment label is consistent; {metrics['users_with_inconsistent_segment']:,} users have inconsistent segment labels and are excluded from segment CLV.",
                f"Repeat purchase: {metrics['repeat_purchase']['repeat_users']:,} of {metrics['repeat_purchase']['unique_users']:,} observed users made multiple distinct transaction IDs ({_percentage(metrics['repeat_purchase']['repeat_users_pct'])}); average orders/user: {metrics['repeat_purchase']['average_orders_per_user']:.2f}.",
                "Loyalty comparisons use users with a consistent loyalty label; device mix by segment and repeat rates by loyalty label are included in reports/eda-metrics.json. These observational differences are not causal.",
                f"Extreme rows: >₹50,000 final_price {metrics['extremes']['final_price_over_50000_rows']:,}; >30-day delivery {metrics['extremes']['delivery_over_30_days_rows']:,}; >5-hour session {metrics['extremes']['session_over_5_hours_rows']:,}.",
                "Zero GST and negative shipping counts are included in the cleaning report. These records are flagged, not automatically declared erroneous.",
                "Seasonal patterns describe observed 2022–2024 history; no holiday calendar or external demand variables were supplied.",
            ],
            plots["return-reasons.png"],
        )

    executive_pdf = REPORT_DIR / "executive-summary.pdf"
    with PdfPages(executive_pdf) as pdf:
        _pdf_page(
            pdf,
            "Executive Summary — E-commerce EDA",
            [
                f"Baseline: {metrics['total_rows']:,} cleaned transaction rows; billed revenue {_money(metrics['total_revenue_incl_gst'])} (final_price × quantity × 1.18); flagged return rate {_percentage(return_rate)}.",
                f"1. Pilot shifting 20% of COD transactions to lower-cost digital payments. Estimated savings: ₹{savings_low:,.0f}–₹{savings_high:,.0f} per observed calendar year, assuming ₹50–₹100 avoided cost per shifted transaction and no offsetting digital fees.",
                f"2. Reduce returns by 1 percentage point through product-page accuracy and quality checks in higher-return categories. Illustrative gross billed value retained: about ₹{return_value_scenario:,.0f} over the observed period, using the observed average billed value of returned rows; this is not net profit or guaranteed cash savings.",
                f"3. Test one incremental repeat order for 1% of observed customers via a measured loyalty/CRM pilot. Illustrative billed sales: about ₹{repeat_scenario_value:,.0f}, using observed average billed revenue per transaction row; customer conversion and margin are unknown.",
                "All three impacts are scenarios, not forecasts. Validate against payment fees, actual refunds, contribution margins and a controlled pilot before budgeting.",
                "Key data gaps: no COGS, promised delivery/SLA, population/market size, or customer acquisition costs; profit, on-time performance and market penetration cannot be claimed.",
            ],
        )

    (REPORT_DIR / "eda-metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cleaning-summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Cleaned CSV not found: {args.input}")
    if not args.cleaning_summary.is_file():
        raise FileNotFoundError(f"Cleaning audit summary not found: {args.cleaning_summary}")
    if args.chunksize < 1:
        raise ValueError("chunksize must be a positive integer")
    metrics = _summarize(args.input, args.chunksize)
    plots = _save_charts(metrics)
    _write_reports(metrics, args.cleaning_summary, plots)
    print(f"Charts: {CHART_DIR}")
    print(f"Reports: {REPORT_DIR}")
    print(f"Rows analyzed: {metrics['total_rows']:,}")
    print(f"Revenue incl. assumed GST: INR {metrics['total_revenue_incl_gst']:,.0f}")
    print(f"Flagged return rate: {_percentage(metrics['return_rate_pct'])}")


if __name__ == "__main__":
    main()
