"""Data provenance, missingness and leakage gates using explicit test fixtures."""
import csv
import copy
import json
from pathlib import Path
import tempfile
import unittest

from scitmax.data import ingest_csv, validate_pack, sequence_features
from scitmax.compiler import build_spec, check_exposure
from scitmax.io import read_json, file_sha256


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "fixture.csv"
        self.source.write_text(
            "id,x,value,second,set,validation\n"
            "a,1,10,3,train,False\n"
            "b,2,20,,train,False\n"
            "c,3,30,5,train,True\n"
            "d,4,40,6,test,False\n"
        )
        self.meta = {
            "family_id": "enzyme", "partition": "train",
            "provenance": {"source_id": "unit_test_fixture", "source_url": "https://example.invalid/fixture",
                           "source_release": "unit-test-v1", "licence": "test-fixture-only",
                           "source_checksum": file_sha256(self.source)},
            "columns": {"id": "id", "partition": "set", "validation": "validation",
                        "features": {"x": "x"},
                        "assays": [{"id": "activity", "column": "value", "unit": "test_units", "cost": 1},
                                   {"id": "secondary", "column": "second", "unit": "test_units", "cost": 2}]},
            "success": {"required_count": 1, "assay_bounds": {"activity": {"lower": 5}}},
            "context": {"initial_count": 1},
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_source_validation_rows_never_enter_training(self):
        pack = ingest_csv(self.source, self.meta)
        self.assertEqual(len(pack["candidates"]), 2)
        self.assertEqual({c["source_id"] for c in pack["candidates"]}, {"a", "b"})
        self.assertEqual(pack["ingestion_report"]["source_rows_excluded_by_partition"], 2)
        self.assertNotIn("initial_candidate_ids", pack)

    def test_missing_endpoint_is_unavailable_not_zero(self):
        pack = ingest_csv(self.source, self.meta)
        self.assertEqual(len(pack["observations"]), 3)
        b = next(c["id"] for c in pack["candidates"] if c["source_id"] == "b")
        self.assertFalse(any(o["candidate_id"] == b and o["assay_id"] == "secondary"
                             for o in pack["observations"]))

    def test_source_checksum_must_match(self):
        self.meta["provenance"]["source_checksum"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            ingest_csv(self.source, self.meta)

    def test_censoring_is_not_equality(self):
        self.source.write_text(self.source.read_text().replace("a,1,10", "a,1,>10"))
        self.meta["provenance"].pop("source_checksum")
        with self.assertRaisesRegex(ValueError, "Censored"):
            ingest_csv(self.source, self.meta)

    def test_duplicate_source_rows_are_not_independent_replicates(self):
        self.source.write_text(self.source.read_text() + "a,1,10,3,train,False\n")
        self.meta["provenance"].pop("source_checksum")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ingest_csv(self.source, self.meta)

    def test_labels_are_not_features(self):
        pack = ingest_csv(self.source, self.meta)
        self.assertEqual(set(pack["candidates"][0]["features"]), {"x"})
        self.assertNotIn("value", pack["candidates"][0])
        self.assertNotIn("target", pack["candidates"][0])

    def test_benchmark_campaign_reserved_across_aggregators(self):
        spec = {"provenance": {"source_id": "some_reformatted_data", "campaign_id": "AMY_BACSU"}}
        with self.assertRaisesRegex(ValueError, "reserved"):
            check_exposure(spec, "train")
        check_exposure(spec, "eval")

    def test_registry_not_counterfactual_patient_data(self):
        self.meta["family_id"] = "trial"
        with self.assertRaisesRegex(ValueError, "counterfactual"):
            ingest_csv(self.source, self.meta)

    def test_nonfinite_and_duplicate_json_rejected(self):
        p = self.root / "bad.json"
        for text in ('{"x":NaN}', '{"x":1,"x":2}'):
            p.write_text(text)
            with self.assertRaises(ValueError):
                read_json(p)

    def test_sequence_features_do_not_need_outcomes(self):
        result = sequence_features("ACDE", "ACDF")
        self.assertEqual(result["mutation_count"], 1)
        self.assertEqual(result["fraction_A"], 0.25)
        with self.assertRaises(ValueError):
            sequence_features("AAAA?", "AAAAA")


if __name__ == "__main__":
    unittest.main()
