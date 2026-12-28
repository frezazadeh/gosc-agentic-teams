"""report_second.py for the GOSC of run_c.py: rescue results of run_c_side.py (validate_c_*.json), search results and
competitors as stored.  Writes table_overhead_c.tex, table_llm_main.tex, fig_noise_c.pdf and numbers_second_c.tex.

    python -m gosc_ext.report_second_c
"""
import os
import shutil
import tempfile

import numpy as np

from . import report_second as RS
from .report_main import FIG, J, two
from .validate import reference


def new(name):
    if name.startswith("validate_side_v_"):
        d = J(name.replace("side_v_", "c_"))
        return {k[:-2]: v for k, v in d.items()} if name.endswith("exact.json") else d
    return J(name)


def main():
    tmp = tempfile.mkdtemp()
    RS.J, RS.FIG = new, tmp
    RS.main()
    M, N, Q = [], new("validate_side_v_nr.json"), J("validate_nr.json")
    for st, n in (("rescue-W100", "Wh"), ("rescue-snr-5", "Low")):
        m, target = reference(st)
        e = RS.cmp(N[f"{st}/-"], Q[st]["periodic"], m, target)
        M.append((f"NrC{n}", f"{two(e['ratio'])} [{two(e['ci'][0])}, {two(e['ci'][1])}]"))
        print("nr", st, e)
    x, o = J("validate_c_overhead.json")["rescue-snr-5/H64"], J("validate_side_v_overhead.json")["rescue-snr-5/H64"]
    M.append(("OhOldR", f"{np.mean(x['symbols']) / np.mean(o['symbols']):.1f}"))
    with open(os.path.join(tmp, "numbers_second.tex"), "a") as f:
        f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M)
    for a, b in (("table_overhead_main.tex", "table_overhead_c.tex"), ("fig_noise_main.pdf", "fig_noise_c.pdf"), ("numbers_second.tex", "numbers_second_c.tex"),
                 ("table_llm_main.tex", "table_llm_main.tex")):
        shutil.copy(os.path.join(tmp, a), os.path.join(FIG, b))


if __name__ == "__main__":
    main()
