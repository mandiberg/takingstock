import contextlib
import io
import unittest
from unittest.mock import patch

from utilities import create_topic_segment_helpers as helpers


class DryRunTests(unittest.TestCase):
    def test_new_table_preview_does_not_query_uncreated_table(self):
        queries = []

        class Result:
            def __init__(self, rows):
                self.rows = rows

            def fetchall(self):
                return self.rows

            def fetchone(self):
                return self.rows

        class Connection:
            def execute(self, query, params=None):
                sql = str(query)
                queries.append(sql)
                if "information_schema.TABLES" in sql:
                    return Result([])
                if sql.startswith("SELECT MIN(image_id)"):
                    return Result((100, 1200))
                raise AssertionError(f"Unexpected query: {sql}")

        def run(_engine, fn, _description):
            return fn(Connection())

        output = io.StringIO()
        with patch.object(helpers, "run_with_retry", side_effect=run):
            with contextlib.redirect_stdout(output):
                helpers.process_topic(None, 1, 500, True, False)

        self.assertIn("CREATE TABLE `SegmentHelper_T1_outsid`", output.getvalue())
        self.assertIn("INSERT IGNORE INTO `SegmentHelper_T1_outsid`", output.getvalue())
        self.assertIn("image_id [100, 600)", output.getvalue())
        self.assertEqual(len(queries), 2)

    def test_existing_topic_is_skipped(self):
        with patch.object(
            helpers, "run_with_retry", return_value=[("SegmentHelper_T0_sport", "", "InnoDB")]
        ):
            with patch.object(helpers, "populate") as populate:
                helpers.process_topic(None, 0, 500, True, False)
        populate.assert_not_called()

    def test_existing_unmarked_table_with_expected_name_is_skipped(self):
        with patch.object(
            helpers, "run_with_retry", return_value=[("SegmentHelper_T1_outsid", "", "InnoDB")]
        ):
            with patch.object(helpers, "populate") as populate:
                helpers.process_topic(None, 1, 500, False, False)
        populate.assert_not_called()

    def test_marked_table_without_unique_index_is_not_resumed(self):
        rows = [("SegmentHelper_T1_outsid", helpers.table_marker(1), "InnoDB")]
        with patch.object(helpers, "run_with_retry", side_effect=[rows, False]):
            with patch.object(helpers, "populate") as populate:
                with self.assertRaisesRegex(RuntimeError, "unique key"):
                    helpers.process_topic(None, 1, 500, False, False)
        populate.assert_not_called()

    def test_resume_preview_uses_existing_table_maximum(self):
        rows = [("SegmentHelper_T1_outsid", helpers.table_marker(1), "InnoDB")]
        output = io.StringIO()
        with patch.object(helpers, "run_with_retry", side_effect=[rows, True, (1, 200), 90]):
            with contextlib.redirect_stdout(output):
                helpers.process_topic(None, 1, 100, True, False)
        self.assertIn("image_id [90, 190)", output.getvalue())
        self.assertIn("INSERT IGNORE INTO `SegmentHelper_T1_outsid`", output.getvalue())

    def test_managed_table_with_another_table_for_topic_is_not_resumed(self):
        rows = [
            ("SegmentHelper_T1_outsid", helpers.table_marker(1), "InnoDB"),
            ("SegmentHelper_T1_manual", "", "InnoDB"),
        ]
        with patch.object(helpers, "run_with_retry", return_value=rows):
            with patch.object(helpers, "populate") as populate:
                helpers.process_topic(None, 1, 100, False, False)
        populate.assert_not_called()


class ResumeTests(unittest.TestCase):
    def test_interrupted_run_resumes_only_its_own_table(self):
        state = {"exists": False, "ids": set(), "inserts": [], "fail": True}

        class Result:
            def __init__(self, value=None, rowcount=0):
                self.value = value
                self.rowcount = rowcount

            def fetchall(self):
                return self.value

            def fetchone(self):
                return self.value

            def scalar(self):
                return self.value

        class Connection:
            def execute(self, query, params=None):
                sql = str(query)
                if "information_schema.TABLES" in sql:
                    return Result(
                        [(helpers.table_name(1), helpers.table_marker(1), "InnoDB")]
                        if state["exists"] else []
                    )
                if sql.startswith("SHOW INDEX"):
                    return Result([("table", 0, "uq_image_id", 1, "image_id")])
                if sql.startswith("CREATE TABLE"):
                    state["exists"] = True
                    return Result()
                if sql.startswith("SELECT MIN(image_id)"):
                    return Result((1, 200))
                if sql.startswith("SELECT MAX(image_id)"):
                    return Result(max(state["ids"]) if state["ids"] else None)
                if sql.lstrip().startswith("INSERT IGNORE"):
                    state["inserts"].append((params["lo"], params["hi"]))
                    if params["lo"] == 101 and state["fail"]:
                        state["fail"] = False
                        raise RuntimeError("interrupted")
                    matches = {n for n in (10, 90, 110, 150) if params["lo"] <= n < params["hi"]}
                    added = matches - state["ids"]
                    state["ids"].update(added)
                    return Result(rowcount=len(added))
                if sql.startswith("SELECT COUNT(*)"):
                    return Result(len(state["ids"]))
                raise AssertionError(f"Unexpected query: {sql}")

        def run(_engine, fn, _description):
            return fn(Connection())

        with patch.object(helpers, "run_with_retry", side_effect=run):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    helpers.process_topic(None, 1, 100, False, False)
                self.assertEqual(state["ids"], {10, 90})
                result = helpers.process_topic(None, 1, 100, False, False)

        self.assertEqual(state["inserts"], [(1, 101), (101, 201), (90, 190), (190, 290)])
        self.assertEqual(state["ids"], {10, 90, 110, 150})
        self.assertEqual(result, ("SegmentHelper_T1_outsid", 4))


if __name__ == "__main__":
    unittest.main()
