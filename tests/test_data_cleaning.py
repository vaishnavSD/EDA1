import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from scripts.data_cleaning import clean_chunk, clean_file


class CleanChunkTests(unittest.TestCase):
    def test_normalizes_dates_payment_and_preserves_price(self):
        frame = pd.DataFrame(
            {
                "transaction_id": ["TX-1", "TX-2"],
                "product_category": ["Books", "Electronics"],
                "product_price": ["100", "200"],
                "discount_percent": ["120", "10"],
                "final_price": ["80", "180"],
                "quantity": ["2", "1"],
                "transaction_date": ["2024-01-01", "2024-01-05"],
                "payment_mode": ["", "UPI"],
                "delivery_date": ["2024-01-04", "2024-01-03"],
                "delivery_days": ["999", "2"],
                "return_flag": ["1", "2"],
                "return_date": ["2024-01-10", "2024-01-04"],
                "gst_amount": ["28.8", "32.4"],
                "shipping_cost": ["-5", "0"],
            }
        )

        cleaned, counts = clean_chunk(frame)

        self.assertEqual(cleaned.loc[0, "final_price"], 80)
        self.assertEqual(cleaned.loc[0, "discount_percent"], 0)
        self.assertEqual(cleaned.loc[0, "payment_mode"], "Unknown")
        self.assertEqual(cleaned.loc[0, "delivery_days"], 3)
        self.assertEqual(cleaned.loc[0, "return_days"], 9)
        self.assertTrue(pd.isna(cleaned.loc[1, "delivery_days"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "return_date"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "return_flag"]))
        self.assertAlmostEqual(cleaned.loc[0, "revenue_incl_gst_18pct"], 188.8)
        self.assertEqual(counts["out_of_range_discount_rows"], 1)
        self.assertEqual(counts["invalid_return_flag_rows"], 1)
        self.assertEqual(counts["delivery_before_transaction_rows"], 1)
        self.assertEqual(counts["return_before_transaction_rows"], 1)
        self.assertEqual(counts["negative_shipping_rows"], 1)

    def test_invalid_dates_and_numeric_strings_become_missing(self):
        frame = pd.DataFrame(
            {
                "transaction_id": ["TX-1"],
                "product_category": ["Books"],
                "product_price": ["not-a-price"],
                "discount_percent": [""],
                "final_price": ["10"],
                "quantity": ["1"],
                "transaction_date": ["not-a-date"],
                "payment_mode": ["NULL"],
                "delivery_date": ["not-a-date"],
                "delivery_days": ["10"],
                "return_flag": ["0"],
                "return_date": [""],
                "gst_amount": [""],
                "shipping_cost": [""],
            }
        )

        cleaned, counts = clean_chunk(frame)

        self.assertTrue(pd.isna(cleaned.loc[0, "product_price"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "transaction_date"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "delivery_days"]))
        self.assertEqual(cleaned.loc[0, "payment_mode"], "Unknown")
        self.assertEqual(counts["invalid_transaction_date_rows"], 1)
        self.assertEqual(counts["invalid_delivery_date_rows"], 1)

    def test_null_tokens_are_missing_not_malformed_values(self):
        frame = pd.DataFrame(
            {
                "transaction_id": ["TX-1"],
                "product_category": ["Books"],
                "product_price": ["NULL"],
                "final_price": ["10"],
                "quantity": ["1"],
                "transaction_date": ["NULL"],
                "payment_mode": ["NULL"],
                "delivery_date": ["NONE"],
                "return_date": ["NA"],
                "return_flag": ["NULL"],
                "refund_amount": ["NULL"],
                "shipping_cost": ["NULL"],
            }
        )

        cleaned, counts = clean_chunk(frame)

        self.assertTrue(pd.isna(cleaned.loc[0, "product_price"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "transaction_date"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "delivery_date"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "return_date"]))
        self.assertEqual(cleaned.loc[0, "payment_mode"], "Unknown")
        self.assertEqual(counts["invalid_product_price_values"], 0)
        self.assertEqual(counts["invalid_transaction_date_rows"], 0)
        self.assertEqual(counts["invalid_delivery_date_rows"], 0)
        self.assertEqual(counts["invalid_return_date_rows"], 0)
        self.assertEqual(counts["invalid_refund_amount_values"], 0)

    def test_cleaner_refuses_to_overwrite_raw_input(self):
        with TemporaryDirectory() as temporary_directory:
            raw_path = Path(temporary_directory) / "raw.csv"
            summary_path = Path(temporary_directory) / "summary.json"
            raw_path.write_text("transaction_id\nTX-1\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                clean_file(raw_path, raw_path, summary_path)


if __name__ == "__main__":
    unittest.main()
