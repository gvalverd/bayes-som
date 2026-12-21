package io.github.gvalverd.bayessom

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions.col

/** SOM bayesiano de dos capas por estratos (spec/MODELO.md, §5).
  *
  * Primera capa: un mapa por estrato, en Spark. Segunda capa: un mapa en memoria sobre los
  * prototipos, con el mismo peso total por estrato, para que uno pequeño no se diluya.
  */
class TwoLayerBayesSOM(val first: BayesSOM, val second: BayesSOM) extends Serializable {

  def fit(df: DataFrame, featuresCol: String, strataCol: String): TwoLayerBayesSOMModel = {
    val rdd: RDD[(String, Array[Double])] = df.select(col(strataCol).cast("string"), col(featuresCol)).rdd
      .map(r => (r.getString(0), BayesSOM.toArray(r.get(1)))).cache()
    try {
      val dim = rdd.first()._2.length
      val (mean, std) = BayesSOM.moments(rdd.map(t => (t._2, 1.0)), dim)
      val scaled = rdd.mapValues(x => x.indices.map(j => (x(j) - mean(j)) / std(j)).toArray).cache()
      val strata = scaled.keys.distinct().collect().sorted
      val noStd = (b: BayesSOM) => new BayesSOM(b.rows, b.cols, b.topology, b.nIter, b.burnIn, b.thin,
        b.ellGrid, b.warmupFixedEll, b.priors, standardize = false, b.unknownQuantile, b.seed)
      val firstModels = strata.map { h =>
        h -> noStd(first).fitRdd(scaled.filter(_._1 == h).map(t => (t._2, 1.0)))
      }.toMap
      scaled.unpersist()
      val kTotal = firstModels.values.map(_.weightsMean.length).sum.toDouble
      val perStratum = kTotal / strata.length
      val protos = strata.flatMap(h => firstModels(h).weightsMean)
      val weights = strata.flatMap { h => val kh = firstModels(h).weightsMean.length; Array.fill(kh)(perStratum / kh) }
      val secondModel = noStd(second).fitLocal(protos, Some(weights))
      TwoLayerBayesSOMModel(mean, std, firstModels, secondModel)
    } finally rdd.unpersist()
  }
}

final case class TwoLayerBayesSOMModel(mean: Array[Double], std: Array[Double],
                                       first: Map[String, BayesSOMModel], second: BayesSOMModel) {

  /** P(nodo2 = k | x) = Σ_l P(nodo1 = l | x) P(nodo2 = k | prototipo l). */
  def predictProba(x: Array[Double], stratum: String): Array[Double] = {
    val m1 = first.getOrElse(stratum, throw new IllegalArgumentException(s"stratum not seen in fit: $stratum"))
    val xs = x.indices.map(j => (x(j) - mean(j)) / std(j)).toArray
    val p1 = m1.predictProba(xs)
    val p2 = m1.weightsMean.map(second.predictProba)
    val k2 = p2.head.length
    Array.tabulate(k2)(k => p1.indices.map(l => p1(l) * p2(l)(k)).sum)
  }

  def predict(x: Array[Double], stratum: String): Int = {
    val p = predictProba(x, stratum)
    p.indices.maxBy(i => p(i))
  }
}
