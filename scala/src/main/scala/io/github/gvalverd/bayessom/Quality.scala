package io.github.gvalverd.bayessom

import org.apache.commons.math3.optim.linear.{LinearConstraint, LinearConstraintSet, LinearObjectiveFunction, NonNegativeConstraint, Relationship, SimplexSolver}
import org.apache.commons.math3.optim.nonlinear.scalar.GoalType
import org.apache.commons.math3.optim.MaxIter
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions.col

import Linalg.Mat

/** Comparación entre la matriz de distancias originales y la del mapa (python: MetricConservation). */
final case class MetricConservation(sumAbsDiff: Double,       // como en la tabla 5.3 (escala original)
                                    frobeniusScaled: Double,  // ‖D/mean(D) − M/mean(M)‖_F / n
                                    spearman: Double,         // orden de las distancias conservado
                                    stressScaled: Double = Double.NaN) // stress-1 con escala óptima

/** Ajustes con que se calculó un informe. */
final case class QualitySettings(nPoints: Int, alpha: Double, diagonals: Boolean, centred: Boolean,
                                 path: String = "shortest", softMembership: Boolean = true)

/** Informe de conservación: una comparación por medida (mismos nombres que en Python). */
final case class QualityReport(measures: Map[String, MetricConservation], settings: QualitySettings) {
  def apply(name: String): MetricConservation = measures(name)
}

/** Conservación del espacio métrico: distancias de imagen y de grafo de la tesis (v0.2) y la
  * imagen bayesiana (v0.3). Port de python/src/bayessom/quality.py, que es la referencia: las
  * ambigüedades del texto original se resuelven igual que allí (véase su cabecera).
  *
  * Las matrices son locales (muestras de unos cientos de puntos y K ≤ unos cientos de nodos):
  * todo corre en el driver con Array[Array[Double]]. Convenciones: `coords` son las coordenadas
  * (K × 2) de `Grid.coordinates`, `weights` los pesos de los nodos (K × p), `winners` el nodo
  * ganador de cada punto e `images` la pertenencia de cada punto a cada nodo (n × K).
  */
object Quality {

  val ThesisLevels: Array[Double] = Array(1.0, 0.75, 0.5, 0.25)

  // ------------------------------------------------------------------ utilidades internas

  private def euclid(a: Array[Double], b: Array[Double]): Double = {
    var s = 0.0; var j = 0
    while (j < a.length) { val d = a(j) - b(j); s += d * d; j += 1 }
    math.sqrt(s)
  }

  private def pairwise(x: Mat): Mat = Array.tabulate(x.length, x.length)((i, j) => euclid(x(i), x(j)))

  private def matMul(a: Mat, b: Mat): Mat = {
    val n = a.length; val m = b.head.length; val inner = b.length
    val out = Array.ofDim[Double](n, m)
    var i = 0
    while (i < n) {
      val ai = a(i); val oi = out(i)
      var k = 0
      while (k < inner) {
        val aik = ai(k)
        if (aik != 0.0) { val bk = b(k); var j = 0; while (j < m) { oi(j) += aik * bk(j); j += 1 } }
        k += 1
      }
      i += 1
    }
    out
  }

  private def transpose(a: Mat): Mat = Array.tabulate(a.head.length, a.length)((i, j) => a(j)(i))

  /** P C Pᵀ. */
  private def sandwich(p: Mat, c: Mat): Mat = matMul(matMul(p, c), transpose(p))

  /** d(x, y) − (d(x, x) + d(y, y)) / 2. */
  private def centre(d: Mat): Mat = {
    val diag = d.indices.map(i => d(i)(i)).toArray
    Array.tabulate(d.length, d.length)((i, j) => d(i)(j) - (diag(i) + diag(j)) / 2)
  }

  /** np.round(x, 6): numpy multiplica, redondea a par y divide. */
  private def round6(x: Double): Double = math.rint(x * 1e6) / 1e6

  /** Coordenadas enteras (fila, columna) para la distancia de Manhattan en el mapa. */
  def gridIndex(coords: Mat): Array[Array[Int]] = {
    val integer = coords.forall(_.forall(v => math.abs(v - math.rint(v)) <= 1e-8 + 1e-5 * math.abs(math.rint(v))))
    if (integer) coords.map(_.map(v => math.rint(v).toInt))
    else {
      // rejilla hexagonal: se recupera (fila, columna) del orden de los nodos
      val rows = coords.map(c => round6(c(0))).distinct.sorted
      coords.map { c =>
        val r = java.util.Arrays.binarySearch(rows, round6(c(0)))
        Array(r, math.floor(c(1)).toInt)
      }
    }
  }

  private def manhattan(a: Array[Int], b: Array[Int]): Int = math.abs(a(0) - b(0)) + math.abs(a(1) - b(1))

  /** Distancia Manhattan en el mapa dividida por el lado (máxima coordenada entera + 1). */
  private def mapCost(coords: Mat): Mat = {
    val g = gridIndex(coords)
    val side = g.map(_.max).max + 1
    Array.tabulate(g.length, g.length)((k, l) => manhattan(g(k), g(l)).toDouble / side)
  }

  // ------------------------------------------------------------------ tesis, sección 5.3

  /** Imagen de cada punto, (n, K): intensidad según la distancia Manhattan al ganador. */
  def intensity(coords: Mat, winners: Array[Int], levels: Array[Double] = ThesisLevels): Mat = {
    val g = gridIndex(coords)
    winners.map(w => g.map(gl => levels(math.min(manhattan(g(w), gl), levels.length - 1))))
  }

  /** δ(k, l) = α · d_D(k, l) + β · GR(k, l), con β = 1 − α (d_D: Manhattan / lado del mapa;
    * GR: distancia euclídea entre pesos dividida por la máxima).
    */
  def deltaMatrix(weights: Mat, coords: Mat, alpha: Double = 0.5): Mat = {
    require(alpha >= 0 && alpha <= 1, "alpha debe estar en [0, 1]")
    val dMap = mapCost(coords)
    val dW = pairwise(weights)
    val mx = dW.map(_.max).max
    Array.tabulate(dW.length, dW.length) { (k, l) =>
      val gr = if (mx > 0) dW(k)(l) / mx else dW(k)(l)
      alpha * dMap(k)(l) + (1 - alpha) * gr
    }
  }

  /** Matriz (n, n) de distancias de imagen: GD = 2 / (K (K − 1)) · I Δ Iᵀ. */
  def imageDistance(weights: Mat, coords: Mat, winners: Array[Int], alpha: Double = 0.5,
                    centred: Boolean = false, levels: Array[Double] = ThesisLevels): Mat = {
    val k = weights.length
    val f = 2.0 / (k.toDouble * (k - 1))
    val d = sandwich(intensity(coords, winners, levels), deltaMatrix(weights, coords, alpha)).map(_.map(_ * f))
    if (centred) centre(d) else d
  }

  /** Grafo del mapa como matriz densa (K, K): aristas entre vecinos inmediatos (con o sin
    * diagonales) con peso la distancia entre pesos; 0 = sin arista. Un peso nulo se sube a
    * 1e-12 para no confundirlo con "sin arista", como en Python.
    */
  def nodeGraph(weights: Mat, coords: Mat, diagonals: Boolean = false): Mat = {
    val limit = if (diagonals) math.sqrt(2) + 1e-9 else 1.0 + 1e-9
    Array.tabulate(coords.length, coords.length) { (k, l) =>
      val dg = euclid(coords(k), coords(l))
      if (dg > 0 && dg <= limit) math.max(euclid(weights(k), weights(l)), 1e-12) else 0.0
    }
  }

  /** Caminos mínimos entre todos los nodos (Floyd–Warshall; grafo no dirigido, 0 = sin arista,
    * ∞ si no hay camino). K es de unos cientos, así que O(K³) basta.
    */
  def shortestPaths(graph: Mat): Mat = {
    val k = graph.length
    val d = Array.tabulate(k, k) { (a, b) =>
      if (a == b) 0.0
      else {
        val w = Seq(graph(a)(b), graph(b)(a)).filter(_ != 0.0)
        if (w.isEmpty) Double.PositiveInfinity else w.min
      }
    }
    var m = 0
    while (m < k) {
      val dm = d(m)
      var a = 0
      while (a < k) {
        val dam = d(a)(m)
        if (!dam.isInfinite) {
          val da = d(a); var b = 0
          while (b < k) { val alt = dam + dm(b); if (alt < da(b)) da(b) = alt; b += 1 }
        }
        a += 1
      }
      m += 1
    }
    d
  }

  /** Árbol de expansión mínimo de Kruskal, como matriz simétrica (0 = sin arista).
    * Con aristas empatadas el árbol puede diferir del de scipy (y con él las distancias "mst").
    */
  def minimumSpanningTree(graph: Mat): Mat = {
    val k = graph.length
    val edges = (for (a <- 0 until k; b <- a + 1 until k) yield {
      val w = Seq(graph(a)(b), graph(b)(a)).filter(_ != 0.0)
      if (w.isEmpty) None else Some((w.min, a, b))
    }).flatten.sortBy(_._1)
    val parent = Array.tabulate(k)(identity)
    def find(i: Int): Int = { var r = i; while (parent(r) != r) r = parent(r); parent(i) = r; r }
    val out = Array.ofDim[Double](k, k)
    for ((w, a, b) <- edges) {
      val ra = find(a); val rb = find(b)
      if (ra != rb) { parent(ra) = rb; out(a)(b) = w; out(b)(a) = w }
    }
    out
  }

  /** Matriz (n, n): longitud del camino entre los nodos ganadores de cada par de puntos
    * (`path` = "shortest", camino mínimo; "mst", camino dentro del árbol de Kruskal).
    */
  def graphDistance(weights: Mat, coords: Mat, winners: Array[Int], diagonals: Boolean = false,
                    path: String = "shortest"): Mat = {
    val g0 = nodeGraph(weights, coords, diagonals)
    val g = path match {
      case "shortest" => g0
      case "mst"      => minimumSpanningTree(g0)
      case _          => throw new IllegalArgumentException("path debe ser 'shortest' o 'mst'")
    }
    val sp = shortestPaths(g)
    winners.map(a => winners.map(b => sp(a)(b)))
  }

  /** Compara la matriz de distancias euclídeas entre los puntos `x` con `dMap` (triángulo superior). */
  def conservation(x: Mat, dMap: Mat): MetricConservation = {
    val n = x.length
    val dOrig = pairwise(x)
    val pairs = for (i <- 0 until n; j <- i + 1 until n) yield (dOrig(i)(j), dMap(i)(j))
    val a = pairs.map(_._1).toArray; val b = pairs.map(_._2).toArray
    val ma = a.sum / a.length; val mb = b.sum / b.length
    val ss = a.indices.map { t => val d = a(t) / ma - b(t) / mb; d * d }.sum
    val sad = a.indices.map(t => math.abs(a(t) - b(t))).sum
    // stress-1 de Kruskal con el mapa reescalado al mejor factor (no depende de la escala del mapa)
    val ab = a.indices.map(t => a(t) * b(t)).sum; val bb = b.map(v => v * v).sum; val aa = a.map(v => v * v).sum
    val s = if (bb > 0) ab / bb else 0.0
    val stress = math.sqrt(a.indices.map { t => val d = a(t) - s * b(t); d * d }.sum / aa)
    MetricConservation(sad * 2, math.sqrt(ss * 2) / n, BayesSOMModel.spearman(a, b), stress)
  }

  // ------------------------------------------------------------------ imagen bayesiana (v0.3)

  /** Imagen 0/1 en el nodo ganador, (n, K): la de un SOM sin pertenencia blanda. */
  def hardMembership(winners: Array[Int], k: Int): Mat =
    winners.map { w => val r = new Array[Double](k); r(w) = 1.0; r }

  /** Comprueba que cada imagen es una distribución sobre los nodos y recorta los negativos
    * diminutos (python: el final de `membership_images`).
    */
  def validateImages(p: Mat): Mat = {
    val ok = p.forall(r => r.forall(_ >= -1e-12) && math.abs(r.sum - 1.0) <= 1e-6 + 1e-5)
    if (!ok) throw new IllegalArgumentException("cada imagen debe ser una distribución de probabilidad sobre los nodos")
    p.map(_.map(v => math.max(v, 0.0)))
  }

  /** Pertenencia blanda de cada punto a cada nodo, (n, K), con un modelo ajustado. */
  def membershipImages(model: BayesSOMModel, x: Mat): Mat = validateImages(x.map(model.predictProba))

  /** Coste C(k, l) entre nodos: "delta" (el δ de la tesis), "graph" (camino mínimo en el grafo
    * del mapa) o "map" (Manhattan / lado).
    */
  def nodeCost(weights: Mat, coords: Mat, cost: String = "delta", alpha: Double = 0.5,
               diagonals: Boolean = false): Mat = cost match {
    case "delta" => deltaMatrix(weights, coords, alpha)
    case "graph" => shortestPaths(nodeGraph(weights, coords, diagonals))
    case "map"   => mapCost(coords)
    case _       => throw new IllegalArgumentException("cost debe ser 'delta', 'graph' o 'map'")
  }

  /** Variante (a) con la pertenencia como intensidad: P C Pᵀ, (n, n). */
  def expectedDistance(images: Mat, cost: Mat, centred: Boolean = false): Mat = {
    val d = sandwich(images, cost)
    if (centred) centre(d) else d
  }

  /** Variante (b) de la tesis: Σ_kl (p_ik p_jk)(p_il p_jl) C(k, l), (n, n). Experimental. */
  def jointImageDistance(images: Mat, cost: Mat): Mat = {
    val n = images.length; val k = cost.length
    Array.tabulate(n, n) { (i, j) =>
      val q = Array.tabulate(k)(a => images(i)(a) * images(j)(a))
      var s = 0.0; var a = 0
      while (a < k) {
        if (q(a) != 0.0) { var b = 0; var t = 0.0; while (b < k) { t += q(b) * cost(a)(b); b += 1 }; s += q(a) * t }
        a += 1
      }
      s
    }
  }

  /** Coste de transporte del plan de Sinkhorn entre dos imágenes (python: `_sinkhorn_cost`). */
  private def sinkhornCost(a: Array[Double], b: Array[Double], kern: Mat, kc: Mat, nIter: Int): Double = {
    val tiny = 1e-300
    val k = a.length
    val u = Array.fill(k)(1.0); val v = Array.fill(k)(1.0)
    var it = 0
    while (it < nIter) {
      var r = 0
      while (r < k) {                 // u = a / max(v Kᵀ, tiny)
        val kr = kern(r); var s = 0.0; var l = 0
        while (l < k) { s += v(l) * kr(l); l += 1 }
        u(r) = a(r) / math.max(s, tiny); r += 1
      }
      var l = 0
      while (l < k) {                 // v = b / max(u K, tiny)
        var s = 0.0; var q = 0
        while (q < k) { s += u(q) * kern(q)(l); q += 1 }
        v(l) = b(l) / math.max(s, tiny); l += 1
      }
      it += 1
    }
    var out = 0.0; var r = 0
    while (r < k) {
      val kr = kc(r); var s = 0.0; var l = 0
      while (l < k) { s += v(l) * kr(l); l += 1 }
      out += u(r) * s; r += 1
    }
    out
  }

  /** W-1 exacto entre dos imágenes por programación lineal (símplex de commons-math3). */
  def exactW1(a: Array[Double], b: Array[Double], cost: Mat): Double = {
    val k = a.length
    val obj = new LinearObjectiveFunction(Array.tabulate(k * k)(t => cost(t / k)(t % k)), 0.0)
    val rowsC = (0 until k).map { r =>
      new LinearConstraint(Array.tabulate(k * k)(t => if (t / k == r) 1.0 else 0.0), Relationship.EQ, a(r))
    }
    // la última restricción de columnas es redundante (las dos masas suman 1)
    val colsC = (0 until k - 1).map { c =>
      new LinearConstraint(Array.tabulate(k * k)(t => if (t % k == c) 1.0 else 0.0), Relationship.EQ, b(c))
    }
    import scala.jdk.CollectionConverters._
    val sol = new SimplexSolver(1e-9, 10, 1e-14).optimize(new MaxIter(100000), obj,
      new LinearConstraintSet((rowsC ++ colsC).asJava), GoalType.MINIMIZE, new NonNegativeConstraint(true))
    sol.getValue
  }

  /** Wasserstein-1 entre imágenes con coste C, (n, n).
    *
    * Por defecto, divergencia de Sinkhorn S(a, b) = W_ε(a, b) − (W_ε(a, a) + W_ε(b, b)) / 2 con
    * ε = reg · max(C), mismo algoritmo y valores por defecto que Python (reg = 0,02, 300
    * iteraciones). Los pares se reparten entre los núcleos del driver. `exact = true` resuelve el
    * transporte por programación lineal (lento; para validar con pocos puntos).
    */
  def wassersteinDistance(images: Mat, cost: Mat, reg: Double = 0.02, nIter: Int = 300,
                          exact: Boolean = false): Mat = {
    val n = images.length
    val out = Array.ofDim[Double](n, n)
    val pairs = (for (i <- 0 until n; j <- i + 1 until n) yield (i, j)).toArray
    if (exact) {
      for ((i, j) <- pairs) { val w = exactW1(images(i), images(j), cost); out(i)(j) = w; out(j)(i) = w }
      return out
    }
    val cmax = cost.map(_.max).max
    val eps = reg * (if (cmax > 0) cmax else 1.0)
    val kern = cost.map(_.map(c => math.exp(-c / eps)))
    val kc = Array.tabulate(cost.length, cost.length)((a, b) => kern(a)(b) * cost(a)(b))
    val selfCost = new Array[Double](n)
    java.util.stream.IntStream.range(0, n).parallel().forEach { i =>
      selfCost(i) = sinkhornCost(images(i), images(i), kern, kc, nIter)
    }
    java.util.stream.IntStream.range(0, pairs.length).parallel().forEach { t =>
      val (i, j) = pairs(t)
      val w = math.max(sinkhornCost(images(i), images(j), kern, kc, nIter) - (selfCost(i) + selfCost(j)) / 2, 0.0)
      out(i)(j) = w; out(j)(i) = w
    }
    out
  }

  /** IMED: sqrt((p_i − p_j)ᵀ G (p_i − p_j)), (n, n), con G simétrica semidefinida positiva
    * (por ejemplo `BayesSOMModel.nodeCorrelation`). Con G = I es la euclídea entre imágenes.
    */
  def imedDistance(images: Mat, metric: Mat): Mat = {
    val q = sandwich(images, metric)
    Array.tabulate(q.length, q.length)((i, j) => math.sqrt(math.max(q(i)(i) + q(j)(j) - 2 * q(i)(j), 0.0)))
  }

  /** Núcleo gaussiano entre nodos, exp(−d² / 2σ²): la G de IMED para mapas sin C(ℓ̂). */
  def gridKernel(coords: Mat, sigma: Double = 1.0): Mat =
    Array.tabulate(coords.length, coords.length) { (k, l) =>
      val d = euclid(coords(k), coords(l)); math.exp(-d * d / (2 * sigma * sigma))
    }

  // ------------------------------------------------------------------ informes

  /** Muestra local de una columna de características (vector de spark.ml o array de dobles). */
  def collectSample(df: DataFrame, featuresCol: String, sample: Int, seed: Long = 0L): Mat =
    df.select(col(featuresCol)).rdd.takeSample(withReplacement = false, sample, seed).map(r => BayesSOM.toArray(r.get(0)))

  private def subsample(x: Mat, sample: Int, seed: Long): Mat =
    if (x.length <= sample) x
    else new scala.util.Random(seed).shuffle(x.indices.toVector).take(sample).map(x).toArray

  /** Las dos medidas de la tesis (imagen y grafo) para un modelo ajustado, sobre una muestra. */
  def thesisReport(model: BayesSOMModel, x: Mat, sample: Int = 500, alpha: Double = 0.5,
                   diagonals: Boolean = false, path: String = "shortest", centred: Boolean = false,
                   seed: Long = 0L): QualityReport = {
    val xs = subsample(x, sample, seed)
    val (w, c) = (model.weightsMean, model.coords)
    val win = xs.map(model.predict)
    QualityReport(Map(
      "image" -> conservation(xs, imageDistance(w, c, win, alpha = alpha, centred = centred)),
      "graph" -> conservation(xs, graphDistance(w, c, win, diagonals = diagonals, path = path))),
      QualitySettings(xs.length, alpha, diagonals, centred, path))
  }

  /** Conservación del espacio métrico con las imágenes de pertenencia (python: `bayesian_report`):
    * la imagen de la tesis desde el ganador, la de pertenencia en sus variantes (a) y (b), el
    * grafo esperado, IMED con C(ℓ̂) y, si `wasserstein`, Wasserstein con el δ de la tesis.
    */
  def bayesianReport(model: BayesSOMModel, x: Mat, sample: Int = 300, alpha: Double = 0.5,
                     diagonals: Boolean = false, centred: Boolean = true, wasserstein: Boolean = true,
                     seed: Long = 0L): QualityReport = {
    val xs = subsample(x, sample, seed)
    val (w, c) = (model.weightsMean, model.coords)
    val img = membershipImages(model, xs)
    val delta = nodeCost(w, c, "delta", alpha)
    val graph = nodeCost(w, c, "graph", diagonals = diagonals)
    val winners = img.map(r => r.indices.maxBy(r))      // argmax: primer máximo, como numpy
    val maps = Seq(
      "image_thesis" -> imageDistance(w, c, winners, alpha = alpha, centred = centred),
      "image_membership" -> expectedDistance(img, delta, centred = centred),
      "image_membership_joint" -> jointImageDistance(img, delta),
      "graph_expected" -> expectedDistance(img, graph, centred = centred),
      "imed" -> imedDistance(img, model.nodeCorrelation)
    ) ++ (if (wasserstein) Seq("wasserstein" -> wassersteinDistance(img, delta)) else Nil)
    QualityReport(maps.map { case (name, d) => name -> conservation(xs, d) }.toMap,
      QualitySettings(xs.length, alpha, diagonals, centred))
  }

  /** `bayesianReport` sobre una muestra de un DataFrame (se toma en el driver con `takeSample`). */
  def bayesianReport(model: BayesSOMModel, df: DataFrame, featuresCol: String, sample: Int, alpha: Double,
                     diagonals: Boolean, centred: Boolean, wasserstein: Boolean, seed: Long): QualityReport =
    bayesianReport(model, collectSample(df, featuresCol, sample, seed), sample, alpha, diagonals, centred,
      wasserstein, seed)
}
