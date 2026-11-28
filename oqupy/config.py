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
Module to define global configuration for the oqupy package.
"""

from numpy import float64, complex128, pi

# Numpy datatype
NpDtype = complex128
NpDtypeReal = float64

# Separator string for __str__ functions
SEPERATOR = "----------------------------------------------\n"

# relative precision for np.integrate.quad()
INTEGRATE_EPSREL = 2**(-26)

# maximal number of subdivision for adaptive np.integrate.quad()
SUBDIV_LIMIT = 256

# 'silent', 'simple' or 'bar' as a default to show the progress of computations
PROGRESS_TYPE = 'bar'


# -- TEMPO --------------------------------------------------------------------

# default TEMPO backend configuration
TEMPO_BACKEND_CONFIG = {}

# maximal dkmax for tempo parameter guessing function
MAX_DKMAX = 256

# max number of samples for parameter guessing function to determine max
# system frequency
MAX_SYS_SAMPLES = 5000

# default tolerances for tempo parameter guessing function
DEFAULT_TOLERANCE = 3.9e-3

# default subdiv_limit for integrating a time-dependent Liouvillian
LIOUVILLIAN_SUBDIV_LIMIT = SUBDIV_LIMIT

# default epsrel for integrating a time-dependent Liouvillian
LIOUVILLIAN_EPSREL = INTEGRATE_EPSREL

# -- PT_TEMPO -----------------------------------------------------------------

# default PT-TEMPO backend configuration
PT_TEMPO_BACKEND_CONFIG = {}

# maximal dkmax for process tensor tempo parameter guessing function
PT_MAX_DKMAX = 256

# default tolerance for process tensor tempo parameter guessing function
PT_DEFAULT_TOLERANCE = 3.9e-3


# -- PT_TEBD -----------------------------------------------------------------

# Default Trotter splitting order
PT_TEBD_DEFAULT_ORDER = 2

# Default relative singular value truncation tolerance
PT_TEBD_DEFAULT_EPSREL = 1.0e-5


# -- TTI_TEMPO ---------------------------------------------------------------

# Default TTI-TEMPO backend configuration
TTI_TEMPO_BACKEND_CONFIG = {"itol": 1e-13}


# -- BATH --------------------------------------------------------------------


# default tolerance for degeneracy checking (how many decimals to round to)
DEFAULT_TOLERANCE_DEGENERACY = 12


# -- BATH_CORRELATIONS -------------------------------------------------------

# default subdiv_limit for integrating bath correlations
BATH_SUBDIV_LIMIT = SUBDIV_LIMIT

# default epsrel for integrating bath correlations
BATH_EPSREL = INTEGRATE_EPSREL

# threshold for using an weighted quadratuer for the eta(tau) integral
OMEGA_TAU_THRESHOLD = 2 * pi * 3.0
