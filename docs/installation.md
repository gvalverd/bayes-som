# Installation

`bayes-som` needs Python 3.10 or later, NumPy and SciPy. Until the first release on PyPI,
install it from GitHub:

```bash
pip install "git+https://github.com/gvalverd/bayes-som.git#subdirectory=python"
```

Once on PyPI it will be `pip install bayes-som`. For development (tests, linting and the
benchmarks against MiniSom):

```bash
git clone https://github.com/gvalverd/bayes-som.git
cd bayes-som
pip install -e "python[dev,benchmarks]"
pytest python/tests
```

The Scala/Spark version needs JDK 17 and sbt; see
[Large data](guide/spark.md).
