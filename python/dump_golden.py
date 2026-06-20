"""Dump golden values for the Octave parity tests into data/golden/."""
import os
import _ref

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "golden")

def main():
    os.makedirs(OUT, exist_ok=True)
    print("golden dir:", os.path.abspath(OUT))
    # Subsequent tasks append dump_* calls here.

if __name__ == "__main__":
    main()
