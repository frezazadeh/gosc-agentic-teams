"""analyze_exact.py for the GOSC of run_c.py (value-priced confirmations): same seeds, settings and default price.

    python -m gosc_ext.analyze_exact_c --scheme gosc_w0.03 --out exactness_c.json
"""
from . import confirm  # noqa: F401  (registers the scheme, also in worker processes)
from .analyze_exact import main

if __name__ == "__main__":
    main()
