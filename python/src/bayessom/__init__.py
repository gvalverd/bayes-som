"""bayes-som: SOM bayesiano de una y dos capas (Valverde y Mira).

La especificación del modelo está en spec/MODELO.md del repositorio; la versión
Scala/Spark implementa la misma especificación.
"""

from . import quality
from .model import BayesSOM, Priors
from .two_layer import TwoLayerBayesSOM

__all__ = ["BayesSOM", "Priors", "TwoLayerBayesSOM", "quality"]
__version__ = "0.2.0"
