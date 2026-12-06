package io.github.gvalverd.bayessom

import org.apache.commons.math3.random.{MersenneTwister, RandomGenerator}

/** Parámetros que necesitan los ejecutores en cada iteración (se difunden con broadcast). */
final case class StepParams(w: Array[Array[Double]], tau2: Array[Double], logPi: Array[Double])

/** Estadísticos suficientes (spec §3, paso 2): n_k, S_kj y Q_j, ponderados. */
final case class SuffStats(n: Array[Double], s: Array[Array[Double]], q: Array[Double]) {
  def merge(o: SuffStats): SuffStats = SuffStats(
    n.indices.map(k => n(k) + o.n(k)).toArray,
    s.indices.map(k => s(k).indices.map(j => s(k)(j) + o.s(k)(j)).toArray).toArray,
    q.indices.map(j => q(j) + o.q(j)).toArray
  )
}

object SuffStats {
  def zero(k: Int, p: Int): SuffStats = SuffStats(new Array[Double](k), Array.ofDim[Double](k, p), new Array[Double](p))
}

/** Pasos que recorren los datos. Mismas fórmulas que python/src/bayessom/stats.py. */
object Stats {

  /** log P(z = k | x) normalizado, para un punto. */
  def logMembership(x: Array[Double], p: StepParams): Array[Double] = {
    val k = p.w.length
    val dim = x.length
    var const = 0.0
    var j = 0
    while (j < dim) { const += -0.5 * math.log(2 * math.Pi * p.tau2(j)); j += 1 }
    val lp = new Array[Double](k)
    var node = 0
    while (node < k) {
      var s = 0.0
      j = 0
      while (j < dim) { val d = x(j) - p.w(node)(j); s += d * d / p.tau2(j); j += 1 }
      lp(node) = p.logPi(node) - 0.5 * s + const
      node += 1
    }
    lp
  }

  def logSumExp(a: Array[Double]): Double = {
    val m = a.max
    if (m.isNegInfinity) m else m + math.log(a.map(v => math.exp(v - m)).sum)
  }

  def membership(x: Array[Double], p: StepParams): Array[Double] = {
    val lp = logMembership(x, p)
    val z = logSumExp(lp)
    lp.map(v => math.exp(v - z))
  }

  def sample(prob: Array[Double], rng: RandomGenerator): Int = {
    val u = rng.nextDouble()
    var acc = 0.0
    var k = 0
    while (k < prob.length - 1) { acc += prob(k); if (u < acc) return k; k += 1 }
    prob.length - 1
  }

  /** Pasos 1 y 2 sobre un iterador de (x, v): una partición en Spark o todos los datos en local. */
  def pass(rows: Iterator[(Array[Double], Double)], p: StepParams, seed: Long): SuffStats = {
    val k = p.w.length
    val dim = p.tau2.length
    val rng = new MersenneTwister(seed)
    val acc = SuffStats.zero(k, dim)
    rows.foreach { case (x, v) =>
      val z = sample(membership(x, p), rng)
      acc.n(z) += v
      var j = 0
      while (j < dim) {
        acc.s(z)(j) += v * x(j)
        val d = x(j) - p.w(z)(j)
        acc.q(j) += v * d * d
        j += 1
      }
    }
    acc
  }
}
