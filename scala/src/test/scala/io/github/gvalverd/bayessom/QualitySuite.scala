package io.github.gvalverd.bayessom

import com.fasterxml.jackson.databind.{JsonNode, ObjectMapper}
import org.scalatest.funsuite.AnyFunSuite

import scala.jdk.CollectionConverters._
import scala.util.Random

import Linalg.Mat
import Quality._

/** Las pruebas de python/tests/test_quality.py y test_bayesian_image.py, más la paridad numérica
  * con fixtures/quality_expected.json (python fixtures/make_quality_fixtures.py).
  */
class QualitySuite extends AnyFunSuite {

  // Ejemplo de juguete de la tesis (5.3.3): mapa 3 x 3 con estos pesos
  private val Toy: Mat = Array(Array(9.0, 8, 9), Array(8.0, 8, 8), Array(8.0, 7, 7),
    Array(8.0, 9, 8), Array(8.0, 7, 8), Array(7.0, 8, 6),
    Array(7.0, 7, 7), Array(7.0, 6, 5), Array(5.0, 5, 5))
  private val Coords: Mat = Grid.coordinates(3, 3)

  private def maxAbs(a: Mat, b: Mat): Double = {
    assert(a.length == b.length && a.indices.forall(i => a(i).length == b(i).length), "dimensiones distintas")
    a.indices.flatMap(i => a(i).indices.map(j => math.abs(a(i)(j) - b(i)(j)))).foldLeft(0.0)(math.max)
  }

  private def assertClose(a: Mat, b: Mat, tol: Double, what: String = ""): Unit = {
    val e = maxAbs(a, b)
    assert(e <= tol, s"$what: diferencia máxima $e > $tol")
  }

  /** Imágenes aleatorias de Dirichlet(0,5): solo para propiedades, no para paridad. */
  private def randomImages(n: Int, k: Int, seed: Int): Mat = {
    val rng = new org.apache.commons.math3.random.MersenneTwister(seed)
    val gamma = new org.apache.commons.math3.distribution.GammaDistribution(rng, 0.5, 1.0)
    Array.fill(n) { val g = Array.fill(k)(gamma.sample()); val s = g.sum; g.map(_ / s) }
  }

  private def symmetric(d: Mat): Boolean = d.indices.forall(i => d.indices.forall(j => math.abs(d(i)(j) - d(j)(i)) < 1e-12))

  // ------------------------------------------------------------------ test_quality.py

  test("stress con escala óptima: cero si el mapa es proporcional e invariante a la escala") {
    val rng = new scala.util.Random(0)
    val x = Array.fill(30, 3)(rng.nextGaussian())
    def dist(a: Array[Double], b: Array[Double]) = math.sqrt(a.zip(b).map { case (u, v) => (u - v) * (u - v) }.sum)
    val d = Array.tabulate(30, 30)((i, j) => dist(x(i), x(j)))
    assert(Quality.conservation(x, d.map(_.map(_ * 0.1))).stressScaled < 1e-12)
    val noise = Array.tabulate(30, 30)((i, j) => 0.5 * math.abs(math.sin(i * 31 + j * 17)))
    val noisy = Array.tabulate(30, 30)((i, j) => d(i)(j) + noise(math.min(i, j))(math.max(i, j)))
    val s1 = Quality.conservation(x, noisy).stressScaled
    val s7 = Quality.conservation(x, noisy.map(_.map(_ * 7))).stressScaled
    assert(s1 > 0 && s1 < 1 && math.abs(s1 - s7) < 1e-12)
  }

  test("imagen del nodo (1,1) del ejemplo de juguete, como en la tesis") {
    val img = intensity(Coords, Array(0, 8))
    assertClose(Array(img(0)), Array(Array(1, .75, .5, .75, .5, .25, .5, .25, .25)), 1e-12)
    assertClose(Array(img(1)), Array(Array(.25, .25, .5, .25, .5, .75, .5, .75, 1)), 1e-12)
  }

  test("camino de la tesis en el ejemplo de juguete (8,2984) y camino mínimo") {
    val g = nodeGraph(Toy, Coords)
    val path = Seq(0, 1, 2, 5, 8)                 // (1,1) (1,2) (1,3) (2,3) (3,3)
    val length = path.zip(path.tail).map { case (a, b) => g(a)(b) }.sum
    assert(math.abs(length - 8.2984) < 0.01)
    val shortest = graphDistance(Toy, Coords, Array(0, 8))(0)(1)
    assert(shortest <= length + 1e-9)
    assert(graphDistance(Toy, Coords, Array(0, 8), path = "mst")(0)(1) >= shortest - 1e-9)
  }

  test("distancia de imagen: simétrica, sin centrar d(x, x) > 0 y centrada con diagonal cero") {
    val win = Array(0, 8, 0)
    val d = imageDistance(Toy, Coords, win)
    assert(symmetric(d))
    assert(d(0)(2) > 0)
    val dc = imageDistance(Toy, Coords, win, centred = true)
    assert(dc.indices.forall(i => math.abs(dc(i)(i)) < 1e-12) && math.abs(dc(0)(2)) < 1e-12)
    assert(dc(0)(1) > 0)
  }

  // ------------------------------------------------------------------ test_bayesian_image.py

  for (cost <- Seq("delta", "graph", "map"))
    test(s"imágenes 0/1 se reducen al coste entre ganadores ($cost)") {
      val c = nodeCost(Toy, Coords, cost)
      val win = Array(0, 8, 4, 0)
      val img = hardMembership(win, 9)
      val expected = win.map(a => win.map(b => c(a)(b)))
      assertClose(expectedDistance(img, c), expected, 1e-12, "esperada")
      assertClose(wassersteinDistance(img, c), expected, 1e-9, "Wasserstein")
    }

  test("distancia esperada: simétrica, diagonal positiva y centrada con diagonal cero") {
    val p = randomImages(6, 9, 0)
    val c = nodeCost(Toy, Coords, "delta")
    val d = expectedDistance(p, c)
    assert(symmetric(d) && d.indices.forall(i => d(i)(i) > 0))
    val dc = expectedDistance(p, c, centred = true)
    assert(dc.indices.forall(i => math.abs(dc(i)(i)) < 1e-12))
  }

  test("variante conjunta: cero sin solapamiento") {
    val d = jointImageDistance(hardMembership(Array(0, 8), 9), nodeCost(Toy, Coords, "delta"))
    assert(d(0)(1) == 0.0)
  }

  test("divergencia de Sinkhorn ≈ Wasserstein exacto") {
    val p = randomImages(5, 9, 3)
    val c = nodeCost(Toy, Coords, "map")
    val approx = wassersteinDistance(p, c, reg = 0.005, nIter = 3000)
    val exact = wassersteinDistance(p, c, exact = true)
    assert(approx.indices.forall(i => approx(i)(i) == 0.0) && symmetric(approx))
    assert(maxAbs(approx, exact) < 0.05 * c.map(_.max).max)
  }

  test("IMED con la identidad es la euclídea; con la correlación, una métrica") {
    val p = randomImages(5, 9, 1)
    val eye = Array.tabulate(9, 9)((a, b) => if (a == b) 1.0 else 0.0)
    val eucl = Array.tabulate(5, 5)((i, j) => math.sqrt(p(i).indices.map(k => math.pow(p(i)(k) - p(j)(k), 2)).sum))
    assertClose(imedDistance(p, eye), eucl, 1e-12)
    val d = imedDistance(p, Grid.correlation(Grid.distances(Coords), 1.5))
    assert(d.indices.forall(i => d(i)(i) < 1e-12))
    assert((for (i <- 0 until 5; j <- i + 1 until 5) yield d(i)(j)).forall(_ > 0))
  }

  test("validación de las imágenes de pertenencia") {
    assertClose(validateImages(hardMembership(Array(0, 0, 0), 9)), hardMembership(Array(0, 0, 0), 9), 0.0)
    assertThrows[IllegalArgumentException](validateImages(Array.fill(2)(Array.fill(9)(0.5))))
  }

  test("informes de la tesis y bayesiano sobre un mapa ajustado (en local)") {
    val rnd = new Random(1)
    val centres = Array(Array(0.0, 0, 0), Array(6.0, 0, 0), Array(0.0, 6, 0), Array(6.0, 6, 3))
    val x = Array.fill(400)(centres(rnd.nextInt(4)).map(_ + 0.6 * rnd.nextGaussian()))
    val model = new BayesSOM(rows = 6, cols = 6, nIter = 200, burnIn = 100, thin = 4, warmupFixedEll = 40, seed = 3L)
      .fitLocal(x)
    val thesis = thesisReport(model, x, sample = 200)
    assert(thesis.settings.nPoints == 200)
    assert(thesis("graph").spearman > 0.5)
    // la distancia de imagen tal cual (no centrada) conserva peor el orden que la centrada
    val centredRep = thesisReport(model, x, sample = 200, centred = true)
    assert(centredRep("image").spearman > math.max(0.5, thesis("image").spearman))
    assert(thesisReport(model, x, sample = 100, path = "mst")("graph").sumAbsDiff > 0)
    val rep = bayesianReport(model, x, sample = 120)
    val names = Set("image_thesis", "image_membership", "image_membership_joint", "graph_expected", "imed", "wasserstein")
    assert(names.subsetOf(rep.measures.keySet) && rep.settings.softMembership)
    names.foreach(n => assert(rep(n).spearman >= -1 && rep(n).spearman <= 1, n))
    assert(rep("graph_expected").spearman > 0.5)
    assert(rep("wasserstein").spearman > 0.5)
  }

  // ------------------------------------------------------------------ paridad con Python

  private lazy val fixture: Option[JsonNode] = {
    val f = new java.io.File("../fixtures/quality_expected.json")
    if (f.exists) Some(new ObjectMapper().readTree(f)) else None
  }

  private def mat(n: JsonNode): Mat = n.elements().asScala.map(r => r.elements().asScala.map(_.asDouble()).toArray).toArray
  private def ints(n: JsonNode): Array[Int] = n.elements().asScala.map(_.asInt()).toArray

  for (name <- Seq("toy", "hex"))
    test(s"paridad numérica con Python: caso $name") {
      assume(fixture.isDefined, "genera el fichero con python fixtures/make_quality_fixtures.py")
      val c = fixture.get.get(name)
      def e(key: String): Mat = mat(c.get(key))
      val (w, xy, win, p, x) = (e("weights"), e("coords"), ints(c.get("winners")), e("images"), e("x"))
      val tol = 1e-9
      val sk = 1e-6
      assertClose(intensity(xy, win), e("intensity"), tol, "intensity")
      assertClose(deltaMatrix(w, xy, 0.5), e("delta_05"), tol, "delta 0,5")
      assertClose(deltaMatrix(w, xy, 0.3), e("delta_03"), tol, "delta 0,3")
      assertClose(imageDistance(w, xy, win), e("image_distance"), tol, "imagen")
      assertClose(imageDistance(w, xy, win, centred = true), e("image_distance_centred"), tol, "imagen centrada")
      assertClose(imageDistance(w, xy, win, alpha = 0.3), e("image_distance_alpha03"), tol, "imagen α 0,3")
      assertClose(nodeGraph(w, xy), e("node_graph"), tol, "grafo")
      assertClose(nodeGraph(w, xy, diagonals = true), e("node_graph_diagonals"), tol, "grafo con diagonales")
      assertClose(graphDistance(w, xy, win), e("graph_distance"), tol, "distancia de grafo")
      assertClose(graphDistance(w, xy, win, diagonals = true), e("graph_distance_diagonals"), tol, "grafo diagonales")
      assertClose(graphDistance(w, xy, win, path = "mst"), e("graph_distance_mst"), tol, "grafo mst")
      assertClose(nodeCost(w, xy, "delta"), e("node_cost_delta"), tol, "coste delta")
      assertClose(nodeCost(w, xy, "graph"), e("node_cost_graph"), tol, "coste grafo")
      assertClose(nodeCost(w, xy, "graph", diagonals = true), e("node_cost_graph_diagonals"), tol, "coste grafo diag.")
      assertClose(nodeCost(w, xy, "map"), e("node_cost_map"), tol, "coste mapa")
      assertClose(hardMembership(win, w.length), e("hard_membership"), 0.0, "0/1")
      val delta = nodeCost(w, xy, "delta"); val graph = nodeCost(w, xy, "graph"); val cmap = nodeCost(w, xy, "map")
      assertClose(expectedDistance(p, delta), e("expected_delta"), tol, "esperada")
      assertClose(expectedDistance(p, delta, centred = true), e("expected_delta_centred"), tol, "esperada centrada")
      assertClose(expectedDistance(p, graph, centred = true), e("expected_graph_centred"), tol, "grafo esperado")
      assertClose(jointImageDistance(p, delta), e("joint_delta"), tol, "conjunta")
      assertClose(wassersteinDistance(p, delta), e("wasserstein_delta"), sk, "Sinkhorn delta")
      assertClose(wassersteinDistance(p, cmap), e("wasserstein_map"), sk, "Sinkhorn mapa")
      assertClose(wassersteinDistance(hardMembership(win, w.length), delta), e("wasserstein_hard_delta"), sk, "Sinkhorn 0/1")
      assertClose(wassersteinDistance(p, cmap, exact = true), e("wasserstein_map_exact"), 1e-7, "W1 exacto mapa")
      assertClose(wassersteinDistance(p, delta, exact = true), e("wasserstein_delta_exact"), 1e-7, "W1 exacto delta")
      assertClose(gridKernel(xy), e("grid_kernel"), tol, "núcleo")
      assertClose(gridKernel(xy, 2.0), e("grid_kernel_s2"), tol, "núcleo σ 2")
      val corr = Grid.correlation(Grid.distances(xy), 1.5)
      assertClose(corr, e("correlation_15"), tol, "correlación")
      assertClose(imedDistance(p, Array.tabulate(w.length, w.length)((a, b) => if (a == b) 1.0 else 0.0)),
        e("imed_identity"), tol, "IMED identidad")
      assertClose(imedDistance(p, corr), e("imed_correlation"), tol, "IMED correlación")
      assertClose(imedDistance(p, gridKernel(xy)), e("imed_kernel"), tol, "IMED núcleo")
      // empates teóricos rotos por el redondeo: los dos lados redondean a 10 decimales (véase el generador)
      def round10(d: Mat): Mat = d.map(_.map(v => math.rint(v * 1e10) / 1e10))
      for ((key, pts, d) <- Seq(
             ("conservation_image", x, round10(imageDistance(w, xy, win))),
             ("conservation_graph", x, round10(graphDistance(w, xy, win))),
             ("conservation_expected", e("x_images"), expectedDistance(p, delta, centred = true)))) {
        val got = conservation(pts, d)
        val exp = c.get(key)
        assert(math.abs(got.sumAbsDiff - exp.get("sum_abs_diff").asDouble()) < tol, key)
        assert(math.abs(got.frobeniusScaled - exp.get("frobenius_scaled").asDouble()) < tol, key)
        assert(math.abs(got.spearman - exp.get("spearman").asDouble()) < tol, key)
      }
    }
}
