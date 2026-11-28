# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Tests for the TempoParameters module.
"""

import pytest
import numpy as np

import oqupy as tempo

def test_tempo_parameters():
    tempo_param = tempo.TempoParameters(
        dt=0.1,
        epsrel=1.0e-5,
        rank=None,
        tcut=None,
        dkmax=None,
        add_correlation_time=None,
        liouvillian_epsrel=2.0e-5,
        liouvillian_subdiv_limit=None,
        name="rough",
        description="bla")
    str(tempo_param)
    assert tempo_param.dt == 0.1
    assert tempo_param.epsrel == 1.0e-5
    assert tempo_param.rank == np.inf
    assert tempo_param.tcut == None
    assert tempo_param.dkmax == None
    assert tempo_param.add_correlation_time == None
    assert tempo_param.liouvillian_epsrel == 2.0e-5
    assert tempo_param.liouvillian_subdiv_limit == None
    assert tempo.TempoParameters(dt=0.1, epsrel=1.0e-5, rank=7).rank == 7
    with pytest.raises(AttributeError):
        tempo_param.dt = 0.05
    with pytest.raises(AttributeError):
        del tempo_param.dt
    with pytest.raises(AttributeError):
        tempo_param.tcut = 1
    with pytest.raises(AttributeError):
        del tempo_param.tcut
    with pytest.raises(AttributeError):
        tempo_param.epsrel = 1.0e-6
    with pytest.raises(AttributeError):
        del tempo_param.epsrel
    with pytest.raises(AttributeError):
        tempo_param.rank = 3
    with pytest.raises(AttributeError):
        del tempo_param.rank
    with pytest.raises(AttributeError):
        tempo_param.liouvillian_subdiv_limit = 256
    with pytest.raises(AttributeError):
        del tempo_param.liouvillian_subdiv_limit
    with pytest.raises(AttributeError):
        tempo_param.liouvillian_epsrel = 2.0e-6
    with pytest.raises(AttributeError):
        del tempo_param.liouvillian_epsrel

def _make_params(**kwargs):
    """Create TempoParameters with valid defaults, overridden by kwargs."""
    params = dict(dt=0.1, epsrel=1.0e-5, name="rough", description="bla")
    params.update(kwargs)
    return tempo.TempoParameters(**params)

@pytest.mark.parametrize("bad_input, error", [
    (dict(dt="x"), TypeError),
    (dict(dt=-0.1), ValueError),
    (dict(epsrel="x"), TypeError),
    (dict(epsrel=-1.0e-10), ValueError),
    (dict(rank="x"), TypeError),
    (dict(rank=0), ValueError),
    (dict(rank=-3), ValueError),
    (dict(tcut="x"), TypeError),
    (dict(tcut=-0.5), ValueError),
    (dict(dkmax="x"), TypeError),
    (dict(dkmax=-5), ValueError),
    (dict(tcut=1.0, dkmax=1), AssertionError),
    (dict(add_correlation_time="x"), TypeError),
    (dict(add_correlation_time=-99), ValueError),
    (dict(liouvillian_epsrel="x"), TypeError),
    (dict(liouvillian_epsrel=-2.0e-6), ValueError),
    (dict(liouvillian_subdiv_limit="x"), TypeError),
    (dict(liouvillian_subdiv_limit=-1), ValueError),
])
def test_tempo_parameters_bad_input(bad_input, error):
    with pytest.raises(error):
        _make_params(**bad_input)
