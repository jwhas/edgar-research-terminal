"""Section-detection coverage across every downloaded filing.

For each filing, reports the size of MD&A and Risk Factors and how they
start, so mislabeled or missing sections are easy to spot.
"""
import json
import warnings

from build_index import html_to_lines, split_sections
from config import FILINGS_DIR

warnings.filterwarnings("ignore")


def main(verbose=False):
    manifest = json.loads((FILINGS_DIR / "manifest.json").read_text())
    missing = []
    for f in manifest:
        secs = split_sections(html_to_lines(FILINGS_DIR / f["file"]), f["form"])
        sizes = {n: len(secs.get(n, "")) for n in ("MD&A", "Risk Factors")}
        # A 10-Q's Risk Factors is often one sentence ("no material changes
        # since our 10-K"), so for 10-Qs only an empty section counts as missing.
        bad = [n for n, v in sizes.items()
               if v < (1 if (n == "Risk Factors" and f["form"] == "10-Q") else 5_000)]
        if bad:
            missing.append((f["file"], bad))
        if verbose or bad:
            print(f"{f['file']:<26} " + "  ".join(f"{n} {v/1000:>4.0f}k" for n, v in sizes.items())
                  + ("   <-- " + ", ".join(bad) if bad else ""))
            for n in ("MD&A", "Risk Factors"):
                print(f"{'':>28}{n} starts: {secs.get(n, '')[:80]!r}")
    print(f"\n{len(manifest) - len(missing)}/{len(manifest)} filings have both sections")


if __name__ == "__main__":
    import sys
    main(verbose="-v" in sys.argv)
