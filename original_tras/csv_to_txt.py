import argparse
import csv
import math
from pathlib import Path


COLUMNS = ("t_rel_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")


def convert(source):
    lines = []
    previous_time = -math.inf
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [name for name in COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(missing)}")
        for row in reader:
            fields = [(row[name] or "").strip() for name in COLUMNS]
            try:
                values = [float(field) for field in fields]
            except ValueError as exc:
                raise ValueError(f"Invalid numeric field on CSV line {reader.line_num}") from exc
            if not all(map(math.isfinite, values)) or values[0] <= previous_time:
                raise ValueError(f"Expected finite values and increasing time on CSV line {reader.line_num}")
            previous_time = values[0]
            lines.append(" ".join(fields))
    if not lines:
        raise ValueError("The CSV contains no trajectory samples")
    output = source.with_suffix(".txt")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description="Convert a trajectory CSV to eight-column TXT.")
    parser.add_argument("filename", help="CSV filename in original_tras")
    args = parser.parse_args()
    filename = Path(args.filename)
    if filename.name != args.filename or filename.suffix.lower() != ".csv":
        parser.error("Provide a CSV filename, e.g. segment_001.csv")
    try:
        output = convert(Path(__file__).resolve().parent / filename)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
