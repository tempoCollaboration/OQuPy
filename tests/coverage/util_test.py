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
Tests for the time_evovling_mpo.util module.
"""

import pytest

import numpy as np

from oqupy.util import BaseProgress, ProgressBar, create_delta


@pytest.mark.parametrize("axes", [
    [1, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1],
    [1, 0, -1, 0, 1], [0, 0], [],
])
def test_create_delta(axes):
    """Compare with the elementwise definition on a non-contiguous input."""
    tensor = (np.arange(6).reshape(3, 2) + 1j).T
    expected = np.zeros(tuple(tensor.shape[i] for i in axes), dtype=tensor.dtype)
    for index in np.ndindex(tensor.shape):
        expected[tuple(index[i] for i in axes)] = tensor[index]

    result = create_delta(tensor, axes)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == tensor.dtype
    assert not np.shares_memory(result, tensor)


def test_create_delta_mpo():
    """Expanding the physical leg preserves every bond slice."""
    tensor = np.arange(24).reshape(2, 3, 4)
    result = create_delta(tensor, [0, 1, 2, 2])
    expected = tensor[..., None] * np.eye(4, dtype=tensor.dtype)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == tensor.dtype


def test_base_progress():
    prog = BaseProgress()
    with pytest.raises(NotImplementedError):
        prog.__enter__()
    with pytest.raises(NotImplementedError):
        prog.__exit__(None, None, None)
    with pytest.raises(NotImplementedError):
        prog.update(4)

def test_progess_bar():
    with ProgressBar(10) as prog_bar:
        prog_bar.update(None)
    with ProgressBar(0) as prog_bar:
        prog_bar.update(None)
