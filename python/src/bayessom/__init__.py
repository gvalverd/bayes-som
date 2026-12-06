"""bayes-som: SOM bayesiano de una y dos capas (Valverde y Mira).

La especificación del modelo está en spec/MODELO.md del repositorio; la versión
Scala/Spark implementa la misma especificación.
"""

from .model import BayesSOM, Priors
from .two_layer import TwoLayerBayesSOM

__all__ = ["BayesSOM", "Priors", "TwoLayerBayesSOM"]
__version__ = "0.1.0.dev0"
