# Large data: Scala and Apache Spark

The Scala version implements the same specification on Apache Spark. Each Gibbs iteration
reads the data once, as a `mapPartitions` followed by a `treeReduce`; everything else runs
on the driver with K x K matrices.

```scala
import io.github.gvalverd.bayessom._

val model = new BayesSOM(rows = 10, cols = 10).fit(df, "features")
model.transform(df, "features")   // adds the columns `node` and `unknownProfile`

new TwoLayerBayesSOM(new BayesSOM(4, 4), new BayesSOM(8, 8))
  .fit(df, "features", "stratum")
```

Build and test with JDK 17 and sbt: `cd scala && sbt test`. The test suite checks that,
on the same data, the Scala results stay within fixed tolerances of the Python reference.
The Maven Central release (`io.github.gvalverd:bayes-som-spark_2.13`) is pending.
