
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "porto" / "processed"
SPLITS = ("train", "val", "test")
CHUNK_SIZE = 10000


def find_duplicate_ids():
    seen = set()
    duplicate_ids = set()

    for split in SPLITS:
        path = DATA_DIR / f"{split}.csv"

        for chunk in pd.read_csv(
            path,
            usecols=["trip_id"],
            dtype=str,
            keep_default_na=False,
            chunksize=CHUNK_SIZE
        ):
            for trip_id in chunk["trip_id"]:
                if trip_id in seen:
                    duplicate_ids.add(trip_id)
                else:
                    seen.add(trip_id)

    return duplicate_ids


def main():
    duplicate_ids = find_duplicate_ids()

    print("Số trip_id bị trùng:", len(duplicate_ids))

    if not duplicate_ids:
        print("Không có dữ liệu trùng.")
        return

    seen = set()
    first_records = {}
    conflicts = []
    temporary_files = []
    removed = {}

    for split in SPLITS:
        source = DATA_DIR / f"{split}.csv"
        temporary = DATA_DIR / f"{split}.dedup.tmp.csv"

        temporary_files.append((source, temporary))
        removed[split] = 0

        first_chunk = True

        for chunk in pd.read_csv(
            source,
            dtype=str,
            keep_default_na=False,
            chunksize=CHUNK_SIZE
        ):
            repeated = chunk[
                chunk["trip_id"].isin(duplicate_ids)
            ]

            for record in repeated.to_dict("records"):
                trip_id = record["trip_id"]

                if trip_id not in first_records:
                    first_records[trip_id] = record
                else:
                    original = first_records[trip_id]

                    different_columns = [
                        column
                        for column in record
                        if record[column] != original[column]
                    ]

                    if different_columns:
                        conflicts.append({
                            "trip_id": trip_id,
                            "columns": different_columns
                        })

            keep = (
                ~chunk["trip_id"].isin(seen)
                & ~chunk["trip_id"].duplicated(
                    keep="first"
                )
            )

            cleaned = chunk.loc[keep]

            removed[split] += len(chunk) - len(cleaned)

            seen.update(cleaned["trip_id"])

            cleaned.to_csv(
                temporary,
                mode="w" if first_chunk else "a",
                index=False,
                header=first_chunk
            )

            first_chunk = False

        print(
            f"{split.upper()}: "
            f"loại {removed[split]} bản ghi"
        )

    if conflicts:
        print("\nPhát hiện cùng trip_id nhưng dữ liệu khác nhau:")

        for conflict in conflicts[:20]:
            print(conflict)

        for _, temporary in temporary_files:
            temporary.unlink(missing_ok=True)

        print("\nChưa thay đổi dữ liệu gốc.")
        return

    for source, temporary in temporary_files:
        os.replace(temporary, source)

    print("\nDEDUPLICATION SUMMARY")
    print("Tổng số bản ghi loại:", sum(removed.values()))
    print("Đã cập nhật Train, Val và Test.")


if __name__ == "__main__":
    main()
