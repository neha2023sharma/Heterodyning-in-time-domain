#!/usr/bin/env python
# coding: utf-8
"""
Run a script of Examples/ from start to end with short sampler settings, with this checkout or an earlier commit since the refactor.

    run_examples.py SCRIPT WHICH FOLDER [optimise]       WHICH: branch, upstream or fixed

pycbc is stubbed if it is not installed. With `optimise`, the commented block that optimises the fiducial parameters is run as well.
PE_relative_binning_22_mode_H1_time.py fails with UPSTREAM, which has a KeyError in its call of log_likelihood_ratio().
"""
import json
import re
import sys
import types

from common import *

if __name__ == "__main__":
    script, which, folder = sys.argv[1:4]
    os.makedirs(folder, exist_ok=True)
    root = ROOT
    if which != "branch":
        root = tempfile.mkdtemp()
        archive = subprocess.check_output(["git", "-C", ROOT, "archive", commit_hash(which), "Examples", "Relative_binning_class", "ACF_noise_and_covariance_matrix_data"])
        subprocess.run(["tar", "-x", "-C", root], input=archive, check=True)
    path = os.path.join(root, "Examples", script)
    with open(path) as f:
        code = f.read()
    replace = [("nlive=500", "nlive=40, dlogz=50, check_point_plot=False, resume=False"), ("naccept=60", "naccept=3"), ("npool=16", "npool=1")]
    for old, new in replace:
        assert old in code, old
        code = code.replace(old, new)
    if "optimise" in sys.argv:
        code, n = re.subn(r'"""\n(Maximum_likelihood_parameters_obj.*?)\n"""', r"\1", code, flags=re.S)
        assert n == 1
    with open(os.path.join(folder, "injection.json"), "w") as f:
        json.dump(dict(chirp_mass=28.0, mass_ratio=0.8, chi_1=0.1, chi_2=-0.1, luminosity_distance=900.0, theta_jn=0.6, phase=1.1, psi=0.7, ra=1.3, dec=-0.4, H1_time=T0), f)
    waveform = types.ModuleType("pycbc.waveform")
    waveform.get_td_waveform = None
    sys.modules.setdefault("pycbc.waveform", waveform)
    os.chdir(folder)
    sys.argv = [script, "injection.json"]
    np.random.seed(1)
    scope = {"__name__": "__main__", "__file__": path}
    exec(compile(code, script, "exec"), scope)
    likelihood, result = scope["Likelihood_obj"], scope["result"]
    module = sys.modules[type(likelihood).__module__]
    assert os.path.realpath(module.__file__).startswith(os.path.realpath(root))
    print(f"RESULT {script} {which}: {len(result.posterior)} posterior samples, ln Z {result.log_evidence:.1f}, ln L at the injection {lnl(likelihood, [scope['injection_parameters']])[0]:.4f}, "
          f"class from {module.__name__}")
