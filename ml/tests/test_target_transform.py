import numpy as np
import pandas as pd

from thermo_ml_benchmark.run_paper_benchmark import model_target


def test_viscosity_target_is_natural_log_and_exp_inverts_it():
    frame = pd.DataFrame({"viscosity_40c": [1.0, 10.0, 56.3]})
    transformed = model_target(frame, "viscosity_40c")
    np.testing.assert_allclose(transformed, np.log([1.0, 10.0, 56.3]))
    np.testing.assert_allclose(np.exp(transformed), [1.0, 10.0, 56.3])


def test_non_viscosity_target_is_untransformed():
    frame = pd.DataFrame({"density_40c": [0.75, 1.4]})
    np.testing.assert_allclose(model_target(frame, "density_40c"), [0.75, 1.4])
