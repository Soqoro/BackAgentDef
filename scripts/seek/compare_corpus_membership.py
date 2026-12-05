"""Compare two JSON record arrays with multiplicity. Emit aggregate evidence only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def inventory(path):
    raw = path.read_bytes()
    rows = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"expected a JSON array of objects in {path.name}")

    counts = Counter()
    field_sets = Counter()
    for row in rows:
        encoded = json.dumps(row, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        counts[hashlib.sha256(encoded).digest()] += 1
        field_sets[tuple(sorted(row))] += 1
    return counts, {
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "records": len(rows),
        "distinct_full_records": len(counts),
        "top_level_shapes": [{"keys": keys, "records": n}
                             for keys, n in sorted(field_sets.items())],
    }


def compare(source, candidate):
    original, source_info = inventory(source)
    current, candidate_info = inventory(candidate)
    missing = sum((original - current).values())
    extra = sum((current - original).values())
    return {
        "source": source_info,
        "candidate": candidate_info,
        "matched_record_occurrences": sum((original & current).values()),
        "source_only_occurrences": missing,
        "candidate_only_occurrences": extra,
        "expected_1866_plus_50_verified": (
            source_info["records"] == 1866 and missing == 0 and extra == 50
        ),
        "scope": "Parsed full records with multiplicity; checkpoint linkage unverified",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.source, args.candidate), indent=2))
