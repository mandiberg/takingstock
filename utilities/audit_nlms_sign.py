#!/usr/bin/env python3
"""Fast, read-only screen for flipped normalized body landmarks."""

import argparse
import csv
import json
import math
import os
import pickle
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pymongo
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.pool import NullPool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mp_db_io import DataIO


DEFAULT_INDICES = tuple(range(1, 23))
DEFAULT_OUTPUT_FIELDS = (
    "image_id",
    "status",
    "x_same",
    "x_opposite",
    "y_same",
    "y_opposite",
    "x_confidence",
    "y_confidence",
    "recalc2",
)


@dataclass
class Votes:
    same: int = 0
    opposite: int = 0

    @property
    def usable(self):
        return self.same + self.opposite

    @property
    def confidence(self):
        if not self.usable:
            return 0.0
        return max(self.same, self.opposite) / self.usable


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper-table", required=True, help="SQL helper table containing image_id")
    parser.add_argument(
        "--target-helper",
        default="SegmentHelper_nov2026_flipped_lms_testing",
        help=(
            "SQL helper table to receive candidate image IDs idempotently; "
            "pass an empty value to disable"
        ),
    )
    parser.add_argument(
        "--target-statuses",
        default="flipped_both,flipped_x,flipped_y",
        help="Comma-separated audit statuses to insert into --target-helper",
    )
    parser.add_argument("--output", required=True, help="CSV destination for non-correct records")
    parser.add_argument("--summary", help="JSON summary destination; defaults to OUTPUT + '.summary.json'")
    parser.add_argument("--checkpoint", help="JSON checkpoint; defaults to OUTPUT + '.checkpoint.json'")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument(
        "--threads",
        type=int,
        default=min(16, os.cpu_count() or 1),
        help="Worker threads for parallel Mongo reads and landmark classification",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of SQL rows to process")
    parser.add_argument("--start-image-id", type=int, default=None)
    parser.add_argument("--recalc2", choices=("any", "null", "0", "1"), default="any")
    parser.add_argument("--indices", default=",".join(map(str, DEFAULT_INDICES)))
    parser.add_argument("--min-votes", type=int, default=3)
    parser.add_argument("--min-confidence", type=float, default=0.75)
    parser.add_argument("--min-visibility", type=float, default=0.35)
    parser.add_argument("--raw-sign-epsilon", type=float, default=0.003)
    parser.add_argument("--normalized-sign-epsilon", type=float, default=0.015)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def validate_table_name(value):
    if not re.fullmatch(r"[A-Za-z0-9_]+", value or ""):
        raise ValueError(f"Invalid SQL table name: {value!r}")
    return value


def unpack(value):
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return pickle.loads(value)
    return value


def landmark_points(value):
    value = unpack(value)
    if value is None:
        return None
    if hasattr(value, "landmark"):
        return list(value.landmark)
    if isinstance(value, (list, tuple)):
        return list(value)
    return None


def point_values(point):
    if point is None:
        return None
    if hasattr(point, "x") and hasattr(point, "y"):
        return (
            float(point.x),
            float(point.y),
            float(getattr(point, "visibility", 1.0) or 0.0),
        )
    if isinstance(point, dict) and "x" in point and "y" in point:
        return (
            float(point["x"]),
            float(point["y"]),
            float(point.get("visibility", 1.0) or 0.0),
        )
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        visibility = float(point[3]) if len(point) > 3 else 1.0
        return float(point[0]), float(point[1]), visibility
    return None


def sign(value, epsilon):
    if not math.isfinite(value) or abs(value) < epsilon:
        return 0
    return 1 if value > 0 else -1


def classify_nlms(raw_payload, normalized_payload, indices, min_visibility, raw_epsilon, nlm_epsilon):
    try:
        raw = landmark_points(raw_payload)
        normalized = landmark_points(normalized_payload)
    except Exception:
        return "unpickle_error", Votes(), Votes()

    if raw is None or len(raw) == 0:
        return "missing_raw", Votes(), Votes()
    if normalized is None or len(normalized) == 0:
        return "missing_nlms", Votes(), Votes()

    raw_nose = point_values(raw[0])
    normalized_nose = point_values(normalized[0])
    if raw_nose is None or normalized_nose is None:
        return "missing_nose", Votes(), Votes()

    x_votes = Votes()
    y_votes = Votes()
    for index in indices:
        if index >= len(raw) or index >= len(normalized):
            continue
        raw_point = point_values(raw[index])
        nlm_point = point_values(normalized[index])
        if raw_point is None or nlm_point is None:
            continue
        if min(raw_point[2], nlm_point[2]) < min_visibility:
            continue

        raw_x = raw_point[0] - raw_nose[0]
        raw_y = raw_point[1] - raw_nose[1]
        nlm_x = nlm_point[0] - normalized_nose[0]
        nlm_y = nlm_point[1] - normalized_nose[1]

        for raw_delta, nlm_delta, votes in (
            (raw_x, nlm_x, x_votes),
            (raw_y, nlm_y, y_votes),
        ):
            raw_sign = sign(raw_delta, raw_epsilon)
            nlm_sign = sign(nlm_delta, nlm_epsilon)
            if raw_sign == 0 or nlm_sign == 0:
                continue
            if raw_sign == nlm_sign:
                votes.same += 1
            else:
                votes.opposite += 1

    return "vote_result", x_votes, y_votes


def finalize_status(status, x_votes, y_votes, min_votes, min_confidence):
    if status != "vote_result":
        return status

    def axis(votes):
        if votes.usable < min_votes:
            return "insufficient"
        if votes.opposite / votes.usable >= min_confidence:
            return "flipped"
        if votes.same / votes.usable >= min_confidence:
            return "correct"
        return "ambiguous"

    x_result = axis(x_votes)
    y_result = axis(y_votes)
    if x_result == "flipped" and y_result == "flipped":
        return "flipped_both"
    if x_result == "flipped" and y_result in ("correct", "insufficient"):
        return "flipped_x"
    if y_result == "flipped" and x_result in ("correct", "insufficient"):
        return "flipped_y"
    if x_result == "correct" and y_result == "correct":
        return "correct"
    return "ambiguous"


def atomic_json(path, payload):
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(temp, path)


def insert_candidate_ids(engine, table, image_ids):
    image_ids = list(dict.fromkeys(int(image_id) for image_id in image_ids))
    if not image_ids:
        return 0

    inserted = 0
    select_sql = text(
        f"SELECT image_id FROM `{table}` WHERE image_id IN :image_ids"
    ).bindparams(bindparam("image_ids", expanding=True))
    insert_sql = text(f"INSERT INTO `{table}` (image_id) VALUES (:image_id)")
    with engine.begin() as connection:
        for offset in range(0, len(image_ids), 2000):
            chunk = image_ids[offset : offset + 2000]
            existing = set(
                int(image_id)
                for image_id in connection.execute(
                    select_sql, {"image_ids": chunk}
                ).scalars()
            )
            missing = [image_id for image_id in chunk if image_id not in existing]
            if missing:
                connection.execute(
                    insert_sql,
                    [{"image_id": image_id} for image_id in missing],
                )
                inserted += len(missing)
    return inserted


def backfill_candidate_csv(engine, table, csv_path, statuses):
    if not os.path.exists(csv_path):
        return 0

    inserted = 0
    image_ids = []
    with open(csv_path, newline="", encoding="utf-8") as input_handle:
        for row in csv.DictReader(input_handle):
            if row.get("status") not in statuses:
                continue
            try:
                image_ids.append(int(row["image_id"]))
            except (KeyError, TypeError, ValueError):
                continue
            if len(image_ids) >= 10000:
                inserted += insert_candidate_ids(engine, table, image_ids)
                image_ids = []
    inserted += insert_candidate_ids(engine, table, image_ids)
    return inserted


def create_engine_from_io(io):
    if io.db.get("unix_socket"):
        url = "mysql+pymysql://{user}:{pw}@/{name}?unix_socket={socket}".format(
            user=io.db["user"],
            pw=io.db["pass"],
            name=io.db["name"],
            socket=io.db["unix_socket"],
        )
    else:
        url = "mysql+pymysql://{user}:{pw}@{host}/{name}".format(
            user=io.db["user"],
            pw=io.db["pass"],
            host=io.db["host"],
            name=io.db["name"],
        )
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=280,
        poolclass=NullPool,
    )


def validate_target_helper(engine, table):
    with engine.connect() as connection:
        columns = {
            row[0]
            for row in connection.execute(text(f"SHOW COLUMNS FROM `{table}`"))
        }
    if "image_id" not in columns:
        raise ValueError(f"Target helper '{table}' does not have an image_id column")


def main():
    args = parse_args()
    helper = validate_table_name(args.helper_table)
    target_helper = validate_table_name(args.target_helper) if args.target_helper else None
    target_statuses = {
        value.strip() for value in args.target_statuses.split(",") if value.strip()
    }
    indices = tuple(sorted({int(value.strip()) for value in args.indices.split(",") if value.strip()}))
    if not indices:
        raise ValueError("--indices must contain at least one landmark index")
    if args.min_votes < 1 or args.batch_size < 1 or args.threads < 1 or args.limit < 0:
        raise ValueError("batch-size, threads, and min-votes must be positive; limit cannot be negative")

    summary_path = args.summary or args.output + ".summary.json"
    checkpoint_path = args.checkpoint or args.output + ".checkpoint.json"
    io = DataIO()
    engine = create_engine_from_io(io)
    mongo_client = pymongo.MongoClient(io.dbmongo["host"])
    mongo_db = mongo_client[io.dbmongo["name"]]
    raw_collection = mongo_db["encodings"]
    nlm_collection = mongo_db["body_landmarks_norm"]
    if target_helper:
        validate_target_helper(engine, target_helper)

    start_id = args.start_image_id
    checkpoint = {}
    if args.resume and start_id is None and os.path.exists(checkpoint_path):
        with open(checkpoint_path, encoding="utf-8") as handle:
            checkpoint = json.load(handle)
        if checkpoint.get("helper_table") != helper:
            raise ValueError("Checkpoint belongs to a different helper table")
        start_id = int(checkpoint.get("last_image_id", 0))

    start_id = start_id if start_id is not None else 0
    write_header = not os.path.exists(args.output) or os.path.getsize(args.output) == 0
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    counts = checkpoint.get("counts", {})
    processed = int(checkpoint.get("processed", 0))
    target_inserted = int(checkpoint.get("target_inserted", 0))

    if target_helper:
        inserted = backfill_candidate_csv(
            engine, target_helper, args.output, target_statuses
        )
        target_inserted += inserted
        print(
            f"backfilled {inserted} candidate image IDs into {target_helper}",
            flush=True,
        )

    recalc_match = {
        "any": lambda value: True,
        "null": lambda value: value is None,
        "0": lambda value: value == 0,
        "1": lambda value: value == 1,
    }[args.recalc2]
    helper_query = text(
        f"""
        SELECT h.image_id
        FROM `{helper}` h
        WHERE h.image_id > :start_image_id
        ORDER BY h.image_id
        LIMIT :batch_size
        """
    )
    encoding_query = text(
        """
        SELECT
            image_id,
            mongo_body_landmarks,
            mongo_body_landmarks_norm,
            mongo_body_landmarks_norm_recalc2
        FROM Encodings
        WHERE image_id IN :image_ids
        """
    ).bindparams(bindparam("image_ids", expanding=True))

    try:
        with open(args.output, "a", newline="", encoding="utf-8") as output_handle:
            writer = csv.DictWriter(output_handle, fieldnames=DEFAULT_OUTPUT_FIELDS)
            if write_header:
                writer.writeheader()

            with engine.connect() as connection, ThreadPoolExecutor(
                max_workers=args.threads
            ) as executor:
                while not args.limit or processed < args.limit:
                    helper_rows = connection.execute(
                        helper_query,
                        {
                            "start_image_id": start_id,
                            "batch_size": args.batch_size,
                        },
                    ).scalars().all()
                    if not helper_rows:
                        break

                    helper_ids = list(dict.fromkeys(int(image_id) for image_id in helper_rows))
                    start_id = helper_ids[-1]
                    encoding_rows = connection.execute(
                        encoding_query, {"image_ids": helper_ids}
                    ).mappings().all()
                    recalc_by_id = {
                        int(row["image_id"]): row["mongo_body_landmarks_norm_recalc2"]
                        for row in encoding_rows
                        if row["mongo_body_landmarks"]
                        and row["mongo_body_landmarks_norm"]
                        and recalc_match(row["mongo_body_landmarks_norm_recalc2"])
                    }
                    ids = [
                        image_id for image_id in helper_ids if image_id in recalc_by_id
                    ]
                    if args.limit:
                        ids = ids[: args.limit - processed]
                    def fetch_payloads(collection, field):
                        return {
                            int(document["image_id"]): document.get(field)
                            for document in collection.find(
                                {"image_id": {"$in": ids}},
                                {"_id": 0, "image_id": 1, field: 1},
                            )
                        }

                    raw_future = executor.submit(fetch_payloads, raw_collection, "body_landmarks")
                    nlm_future = executor.submit(fetch_payloads, nlm_collection, "nlms")
                    raw_by_id = raw_future.result()
                    nlm_by_id = nlm_future.result()

                    def audit_image(image_id):
                        initial_status, x_votes, y_votes = classify_nlms(
                            raw_by_id.get(image_id),
                            nlm_by_id.get(image_id),
                            indices,
                            args.min_visibility,
                            args.raw_sign_epsilon,
                            args.normalized_sign_epsilon,
                        )
                        status = finalize_status(
                            initial_status,
                            x_votes,
                            y_votes,
                            args.min_votes,
                            args.min_confidence,
                        )
                        return image_id, status, x_votes, y_votes

                    audit_results = executor.map(audit_image, ids, chunksize=100)

                    output_rows = []
                    for image_id, status, x_votes, y_votes in audit_results:
                        counts[status] = int(counts.get(status, 0)) + 1
                        processed += 1

                        if status != "correct":
                            recalc2 = recalc_by_id.get(image_id)
                            if isinstance(recalc2, Decimal):
                                recalc2 = int(recalc2)
                            output_rows.append(
                                {
                                    "image_id": image_id,
                                    "status": status,
                                    "x_same": x_votes.same,
                                    "x_opposite": x_votes.opposite,
                                    "y_same": y_votes.same,
                                    "y_opposite": y_votes.opposite,
                                    "x_confidence": round(x_votes.confidence, 4),
                                    "y_confidence": round(y_votes.confidence, 4),
                                    "recalc2": "" if recalc2 is None else int(recalc2),
                                }
                            )

                    writer.writerows(output_rows)
                    output_handle.flush()
                    if target_helper:
                        target_ids = [
                            row["image_id"]
                            for row in output_rows
                            if row["status"] in target_statuses
                        ]
                        target_inserted += insert_candidate_ids(
                            engine, target_helper, target_ids
                        )
                    checkpoint = {
                        "helper_table": helper,
                        "last_image_id": start_id,
                        "processed": processed,
                        "counts": counts,
                        "indices": list(indices),
                        "min_votes": args.min_votes,
                        "min_confidence": args.min_confidence,
                        "target_helper": target_helper,
                        "target_statuses": sorted(target_statuses),
                        "target_inserted": target_inserted,
                    }
                    atomic_json(checkpoint_path, checkpoint)
                    print(
                        f"processed={processed} last_image_id={start_id} "
                        f"review_rows={sum(value for key, value in counts.items() if key != 'correct')}",
                        flush=True,
                    )
    finally:
        mongo_client.close()
        engine.dispose()

    summary = dict(checkpoint)
    summary["output"] = os.path.abspath(args.output)
    summary["review_rows"] = sum(value for key, value in counts.items() if key != "correct")
    summary["target_inserted"] = target_inserted
    summary["correct_pct"] = (
        100.0 * int(counts.get("correct", 0)) / processed if processed else 0.0
    )
    atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
