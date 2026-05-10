#!/usr/bin/env python3
"""Generate tests/fixtures/dft_xcheck.csv: a non-trivial 16-sample signal
and its numpy.fft.fft output, for the Rust dft::forward cross-check
(VERIFY-05).

Output schema: n,x_re,x_im,X_re,X_im
Where x = the input sample, X = numpy.fft.fft(x) at the same n.
"""
import sys
from pathlib import Path

import numpy as np

def main() -> int:
    # Non-trivial signal: superposition of two cosines + a phase-shifted sine
    n = 16
    t = np.arange(n)
    x = (
        1.0 * np.exp(2j * np.pi * 1 * t / n)
        + 0.5 * np.exp(2j * np.pi * 3 * t / n + 1j * 0.7)
        - 0.3 * np.exp(2j * np.pi * 5 * t / n)
    )
    X = np.fft.fft(x)

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/dft_xcheck.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("n,x_re,x_im,X_re,X_im\n")
        for i in range(n):
            f.write(f"{i},{x[i].real:.15e},{x[i].imag:.15e},{X[i].real:.15e},{X[i].imag:.15e}\n")
    print(f"wrote {out} ({n} rows)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
