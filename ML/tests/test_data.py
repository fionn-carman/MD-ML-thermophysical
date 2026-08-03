import pandas as pd

from thermo_ml_benchmark.data import first_present


def test_first_present_prefers_first_available_alias():
    frame = pd.DataFrame({"a": ["1.0", "2.0"], "b": ["3.0", "4.0"]})
    assert first_present(frame, ("missing", "a", "b")).tolist() == [1.0, 2.0]
