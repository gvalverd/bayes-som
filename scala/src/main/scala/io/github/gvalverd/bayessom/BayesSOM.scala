package io.github.gvalverd.bayessom

import org.apache.commons.math3.distribution.GammaDistribution
import org.apache.commons.math3.random.{MersenneTwister, RandomGenerator}
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions.{col, udf}

import Linalg._

/** Hiperparámetros del prior (spec/MODELO.md, §2). */
final case class Priors(a0: Double = 1.0, aTau: Double = 1.0, bTau: Double = 1.0,
                        aS: Double = 2.0, bS: Double = 1.0, mVar: Double = 100.0)

/** SOM bayesiano de una capa. Mismo Gibbs que la versión Python; solo cambia el paso por los datos.
  *
  * {{{
  * val model = new BayesSOM(rows = 10, cols = 10).fit(df, "features")
  * model.transform(df)          // añade "node" y "unknownProfile"
  * model.nodeCorrelation        // C(ℓ̂), prior de vecindad para otros modelos
  * }}}
  */
class BayesSOM(val rows: Int = 10, val cols: Int = 10, val topology: String = "rectangular",
               val nIter: Int = 300, val burnIn: Int = 150, val thin: Int = 5,
               val ellGrid: Option[Array[Double]] = None, val warmupFixedEll: Int = 30,
               val priors: Priors = Priors(), val standardize: Boolean = true,
               val unknownQuantile: Double = 0.01, val seed: Long = 0L) extends Serializable {
  require(burnIn < nIter, "burnIn must be smaller than nIter")

  /** Ajuste distribuido: columna de vectores (Array[Double] o ml.linalg.Vector) y peso opcional. */
  def fit(df: DataFrame, featuresCol: String, weightCol: Option[String] = None): BayesSOMModel = {
    val rdd: RDD[(Array[Double], Double)] = df.select((col(featuresCol) +: weightCol.map(col).toSeq): _*)
      .rdd.map { r =>
        val x = BayesSOM.toArray(r.get(0))
        val v = if (weightCol.isDefined) r.getDouble(1) else 1.0
        (x, v)
      }.cache()
    try fitRdd(rdd) finally rdd.unpersist()
  }

  def fitRdd(data: RDD[(Array[Double], Double)]): BayesSOMModel = {
    val dim = data.first()._1.length
    val (mean, std) = if (standardize) BayesSOM.moments(data, dim) else (Array.fill(dim)(0.0), Array.fill(dim)(1.0))
    val sc = data.sparkContext
    val scaled = data.map { case (x, v) => (x.indices.map(j => (x(j) - mean(j)) / std(j)).toArray, v) }.cache()
    try {
      val init = BayesSOM.pcaPlane(scaled.takeSample(withReplacement = false, 20000, seed + 17L), Grid.coordinates(rows, cols, topology))
      val dataPass = (p: StepParams, it: Int) => {
        val bp = sc.broadcast(p)
        val out = scaled.mapPartitionsWithIndex { (idx, rows) =>
          Iterator(Stats.pass(rows, bp.value, seed * 1000003L + it * 7919L + idx))
        }.treeReduce(_ merge _)
        bp.destroy()
        out
      }
      val sample = scaled.takeSample(withReplacement = false, 50000, seed).map(_._1)
      gibbs(dim, init, dataPass, mean, std, sample)
    } finally scaled.unpersist()
  }

  /** Ajuste en memoria (sin Spark), con la misma inferencia. Lo usa la segunda capa. */
  def fitLocal(x: Array[Array[Double]], weights: Option[Array[Double]] = None): BayesSOMModel = {
    require(x.length >= 2, "hacen falta al menos dos puntos")
    val dim = x.head.length
    val v = weights.getOrElse(Array.fill(x.length)(1.0))
    require(v.length == x.length && v.forall(_ > 0), "pesos positivos y de longitud n")
    val (mean, std) = if (standardize) BayesSOM.momentsLocal(x, v) else (Array.fill(dim)(0.0), Array.fill(dim)(1.0))
    val xs = x.map(r => r.indices.map(j => (r(j) - mean(j)) / std(j)).toArray)
    val init = BayesSOM.pcaPlane(xs.zip(v), Grid.coordinates(rows, cols, topology))
    val dataPass = (p: StepParams, it: Int) => Stats.pass(xs.iterator.zip(v.iterator), p, seed * 1000003L + it * 7919L)
    gibbs(dim, init, dataPass, mean, std, xs.take(50000))
  }

  private def gibbs(dim: Int, init: Array[Array[Double]], dataPass: (StepParams, Int) => SuffStats,
                    mean: Array[Double], std: Array[Double], sample: Array[Array[Double]]): BayesSOMModel = {
    val rng: RandomGenerator = new MersenneTwister(seed)
    val coords = Grid.coordinates(rows, cols, topology)
    val dist = Grid.distances(coords)
    val k = coords.length
    val ells = ellGrid.getOrElse(Grid.defaultEllGrid(rows, cols))
    val chols = ells.map(e => cholesky(Grid.correlation(dist, e)))
    val cinvs = ells.map(e => inverse(Grid.correlation(dist, e)))
    val logdets = chols.map(logDet)
    val ones = Array.fill(k)(1.0)

    val w = init.map(_.clone())
    var tau2 = Array.fill(dim)(1.0)
    val s2 = Array.fill(dim)(1.0)
    val m = Array.fill(dim)(0.0)
    var logPi = Array.fill(k)(-math.log(k))
    var ellIdx = ells.length - 1
    val keepW = scala.collection.mutable.ArrayBuffer.empty[Array[Array[Double]]]
    val keepTau = scala.collection.mutable.ArrayBuffer.empty[Array[Double]]
    val keepPi = scala.collection.mutable.ArrayBuffer.empty[Array[Double]]
    val keepEll = scala.collection.mutable.ArrayBuffer.empty[Double]

    def gamma(shape: Double, rate: Double): Double = new GammaDistribution(rng, shape, 1.0 / rate).sample()

    for (it <- 0 until nIter) {
      // 1-2. pertenencia y estadísticos suficientes
      val st = dataPass(StepParams(w.map(_.clone()), tau2.clone(), logPi.clone()), it)
      val nTot = st.n.sum
      // 3. proporciones (Dirichlet vía gammas)
      val g = st.n.map(nk => gamma(priors.a0 + nk, 1.0))
      val gs = g.sum
      logPi = g.map(x => math.log(math.max(x / gs, 1e-300)))
      // 4. pesos, conjugado por dimensión
      val ci = cinvs(ellIdx)
      for (j <- 0 until dim) {
        val prec = Array.tabulate(k, k)((a, b) => ci(a)(b) / s2(j) + (if (a == b) st.n(a) / tau2(j) else 0.0))
        val l = cholesky(prec)
        val ciOnes = matVec(ci, ones)
        val rhs = Array.tabulate(k)(a => ciOnes(a) * m(j) / s2(j) + st.s(a)(j) / tau2(j))
        val mu = cholSolve(l, rhs)
        val eps = Array.fill(k)(rng.nextGaussian())
        val dev = solveUpperT(l, eps)
        for (a <- 0 until k) w(a)(j) = mu(a) + dev(a)
      }
      // 5. ruido
      tau2 = Array.tabulate(dim)(j => 1.0 / gamma(priors.aTau + nTot / 2, priors.bTau + st.q(j) / 2))
      // 6-7. escala y media del campo
      for (j <- 0 until dim) {
        val r = Array.tabulate(k)(a => w(a)(j) - m(j))
        s2(j) = 1.0 / gamma(priors.aS + k / 2.0, priors.bS + quad(ci, r) / 2)
        val precM = 1.0 / priors.mVar + quad(ci, ones) / s2(j)
        val meanM = (dot(ones, matVec(ci, Array.tabulate(k)(a => w(a)(j)))) / s2(j)) / precM
        m(j) = meanM + rng.nextGaussian() / math.sqrt(precM)
      }
      // 8. escala de vecindad sobre la rejilla, tras el calentamiento
      if (it >= warmupFixedEll) {
        val lp = ells.indices.map { gIdx =>
          (0 until dim).map { j =>
            val r = Array.tabulate(k)(a => w(a)(j) - m(j))
            -0.5 * (k * math.log(s2(j)) + logdets(gIdx)) - 0.5 * quad(cinvs(gIdx), r) / s2(j)
          }.sum
        }.toArray
        val z = Stats.logSumExp(lp)
        ellIdx = Stats.sample(lp.map(x => math.exp(x - z)), rng)
      }
      if (it >= burnIn && (it - burnIn) % thin == 0) {
        keepW += w.map(_.clone()); keepTau += tau2.clone(); keepPi += logPi.clone(); keepEll += ells(ellIdx)
      }
    }
    val model = new BayesSOMModel(rows, cols, topology, dist, mean, std,
      keepW.toArray, keepTau.toArray, keepPi.toArray, keepEll.toArray, Double.NegativeInfinity)
    val lpTrain = sample.map(model.logPredictiveScaled).sorted
    val thr = lpTrain(math.min(lpTrain.length - 1, math.floor(unknownQuantile * lpTrain.length).toInt))
    model.copy(unknownThreshold = thr)
  }
}

object BayesSOM {
  def toArray(any: Any): Array[Double] = any match {
    case v: org.apache.spark.ml.linalg.Vector => v.toArray
    case s: scala.collection.Seq[_]          => s.map(_.asInstanceOf[Number].doubleValue()).toArray
    case a: Array[Double]                     => a
    case other => throw new IllegalArgumentException(s"columna de características no soportada: ${other.getClass}")
  }

  def moments(data: RDD[(Array[Double], Double)], dim: Int): (Array[Double], Array[Double]) = {
    val (sw, s1, s2) = data.treeAggregate((0.0, new Array[Double](dim), new Array[Double](dim)))(
      { case ((w, a, b), (x, v)) => for (j <- 0 until dim) { a(j) += v * x(j); b(j) += v * x(j) * x(j) }; (w + v, a, b) },
      { case ((w1, a1, b1), (w2, a2, b2)) => (w1 + w2, a1.zip(a2).map(t => t._1 + t._2), b1.zip(b2).map(t => t._1 + t._2)) })
    val mean = s1.map(_ / sw)
    val sd = s2.indices.map(j => math.sqrt(math.max(s2(j) / sw - mean(j) * mean(j), 0.0))).map(s => if (s > 0) s else 1.0).toArray
    (mean, sd)
  }

  def momentsLocal(x: Array[Array[Double]], v: Array[Double]): (Array[Double], Array[Double]) = {
    val dim = x.head.length
    val sw = v.sum
    val mean = Array.tabulate(dim)(j => x.indices.map(i => v(i) * x(i)(j)).sum / sw)
    val sd = Array.tabulate(dim) { j =>
      val s = math.sqrt(x.indices.map(i => v(i) * math.pow(x(i)(j) - mean(j), 2)).sum / sw)
      if (s > 0) s else 1.0
    }
    (mean, sd)
  }

  /** Plano de las dos primeras componentes principales, por iteración de potencias. */
  def pcaPlane(data: Array[(Array[Double], Double)], coords: Array[Array[Double]]): Array[Array[Double]] = {
    val dim = data.head._1.length
    val sw = data.map(_._2).sum
    val mu = Array.tabulate(dim)(j => data.map { case (x, v) => v * x(j) }.sum / sw)
    val cov = Array.tabulate(dim, dim)((a, b) => data.map { case (x, v) => v * (x(a) - mu(a)) * (x(b) - mu(b)) }.sum / sw)
    def power(c: Array[Array[Double]]): (Double, Array[Double]) = {
      var vec = Array.tabulate(dim)(i => 1.0 + i * 1e-3)
      for (_ <- 0 until 200) { val nv = matVec(c, vec); val nn = math.sqrt(dot(nv, nv)); vec = if (nn > 0) nv.map(_ / nn) else vec }
      (dot(vec, matVec(c, vec)), vec)
    }
    val (l1, e1) = power(cov)
    val deflated = Array.tabulate(dim, dim)((a, b) => cov(a)(b) - l1 * e1(a) * e1(b))
    val (l2, e2) = if (dim > 1) power(deflated) else (0.0, Array.fill(dim)(0.0))
    val mins = Array(coords.map(_(0)).min, coords.map(_(1)).min)
    val spans = Array(coords.map(_(0)).max - mins(0), coords.map(_(1)).max - mins(1)).map(s => if (s == 0) 1.0 else s)
    coords.map { c =>
      val u0 = 2 * (c(0) - mins(0)) / spans(0) - 1
      val u1 = 2 * (c(1) - mins(1)) / spans(1) - 1
      Array.tabulate(dim)(j => mu(j) + u0 * math.sqrt(math.max(l1, 0)) * e1(j) + u1 * math.sqrt(math.max(l2, 0)) * e2(j))
    }
  }
}

/** Modelo ajustado: muestras a posteriori y utilidades. Todo en escala original salvo indicación. */
final case class BayesSOMModel(rows: Int, cols: Int, topology: String, dist: Array[Array[Double]],
                               mean: Array[Double], std: Array[Double],
                               wSamples: Array[Array[Array[Double]]], tauSamples: Array[Array[Double]],
                               logPiSamples: Array[Array[Double]], ellPosterior: Array[Double],
                               unknownThreshold: Double) {
  private def scale(x: Array[Double]): Array[Double] = x.indices.map(j => (x(j) - mean(j)) / std(j)).toArray
  private def params: Seq[StepParams] = wSamples.indices.map(s => StepParams(wSamples(s), tauSamples(s), logPiSamples(s)))

  lazy val weightsMean: Array[Array[Double]] = {
    val k = wSamples.head.length; val dim = mean.length; val s = wSamples.length
    Array.tabulate(k, dim)((a, j) => wSamples.map(_(a)(j)).sum / s * std(j) + mean(j))
  }

  def logPredictiveScaled(xs: Array[Double]): Double = {
    val per = params.map(p => Stats.logSumExp(Stats.logMembership(xs, p))).toArray
    Stats.logSumExp(per) - math.log(per.length) - std.map(math.log).sum
  }

  def logPredictive(x: Array[Double]): Double = logPredictiveScaled(scale(x))
  def unknownProfile(x: Array[Double]): Boolean = logPredictive(x) < unknownThreshold

  def predictProba(x: Array[Double]): Array[Double] = {
    val xs = scale(x)
    val ps = params.map(p => Stats.membership(xs, p))
    ps.head.indices.map(k => ps.map(_(k)).sum / ps.length).toArray
  }

  def predict(x: Array[Double]): Int = { val p = predictProba(x); p.indices.maxBy(i => p(i)) }

  /** Coordenadas (K × 2) de los nodos en el mapa (python: `coords_`). */
  lazy val coords: Array[Array[Double]] = Grid.coordinates(rows, cols, topology)

  /** C(ℓ̂) con ℓ̂ la mediana a posteriori (media de los dos centrales si hay un número par, como np.median). */
  def nodeCorrelation: Array[Array[Double]] = {
    val sorted = ellPosterior.sorted
    val n = sorted.length
    val median = if (n % 2 == 1) sorted(n / 2) else (sorted(n / 2 - 1) + sorted(n / 2)) / 2
    Grid.correlation(dist, median)
  }

  def topologyPreservation: Double = {
    val k = weightsMean.length
    val pairs = for (a <- 0 until k; b <- a + 1 until k) yield
      (dist(a)(b), math.sqrt(weightsMean(a).indices.map(j => math.pow(weightsMean(a)(j) - weightsMean(b)(j), 2)).sum))
    BayesSOMModel.spearman(pairs.map(_._1).toArray, pairs.map(_._2).toArray)
  }

  /** Añade "node" (nodo más probable) y "unknownProfile" a un DataFrame.
    * La columna puede ser un vector de spark.ml o un array de dobles.
    */
  def transform(df: DataFrame, featuresCol: String): DataFrame = {
    val model = this
    val isVector = df.schema(featuresCol).dataType.typeName == "vector"
    val (nodeUdf, unkUdf) =
      if (isVector) (udf((v: org.apache.spark.ml.linalg.Vector) => model.predict(v.toArray)),
                     udf((v: org.apache.spark.ml.linalg.Vector) => model.unknownProfile(v.toArray)))
      else (udf((s: Seq[Double]) => model.predict(s.toArray)),
            udf((s: Seq[Double]) => model.unknownProfile(s.toArray)))
    df.withColumn("node", nodeUdf(col(featuresCol))).withColumn("unknownProfile", unkUdf(col(featuresCol)))
  }
}

object BayesSOMModel {
  private def ranks(a: Array[Double]): Array[Double] = {
    val idx = a.indices.sortBy(i => a(i))
    val r = new Array[Double](a.length)
    var i = 0
    while (i < idx.length) {
      var j = i
      while (j + 1 < idx.length && a(idx(j + 1)) == a(idx(i))) j += 1
      val avg = (i + j) / 2.0 + 1
      for (t <- i to j) r(idx(t)) = avg
      i = j + 1
    }
    r
  }

  def spearman(a: Array[Double], b: Array[Double]): Double = {
    val ra = ranks(a); val rb = ranks(b)
    val ma = ra.sum / ra.length; val mb = rb.sum / rb.length
    val cov = ra.indices.map(i => (ra(i) - ma) * (rb(i) - mb)).sum
    cov / math.sqrt(ra.map(x => (x - ma) * (x - ma)).sum * rb.map(x => (x - mb) * (x - mb)).sum)
  }
}
