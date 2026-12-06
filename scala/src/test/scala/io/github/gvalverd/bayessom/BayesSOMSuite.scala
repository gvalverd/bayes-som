package io.github.gvalverd.bayessom

import org.apache.spark.sql.SparkSession
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import scala.io.Source
import scala.util.Random

/** Mismas comprobaciones que python/tests, más la paridad con la versión Python. */
class BayesSOMSuite extends AnyFunSuite with BeforeAndAfterAll {

  private var spark: SparkSession = _
  private val fast = (r: Int, c: Int) =>
    new BayesSOM(rows = r, cols = c, nIter = 200, burnIn = 100, thin = 4, warmupFixedEll = 40, seed = 3L)

  override def beforeAll(): Unit = {
    spark = SparkSession.builder().master("local[2]").appName("bayes-som-test")
      .config("spark.ui.enabled", "false").getOrCreate()
  }

  override def afterAll(): Unit = if (spark != null) spark.stop()

  private def mixture(n: Int, seed: Int): (Array[Array[Double]], Array[Int]) = {
    val rnd = new Random(seed)
    val centres = Array(Array(0.0, 0, 0), Array(6.0, 0, 0), Array(0.0, 6, 0), Array(6.0, 6, 3))
    val lab = Array.fill(n)(rnd.nextInt(4))
    (lab.map(l => centres(l).map(c => c + 0.6 * rnd.nextGaussian())), lab)
  }

  private def purity(nodes: Array[Int], lab: Array[Int]): Double = {
    val groups = nodes.indices.groupBy(i => nodes(i))
    groups.values.map { idx => idx.groupBy(i => lab(i)).values.map(_.size).max.toDouble / idx.size }.sum / groups.size
  }

  test("rejilla hexagonal: vecinos a distancia 1") {
    val d = Grid.distances(Grid.coordinates(4, 5, "hexagonal"))
    val nb = Grid.neighbours(d)
    assert(nb.map(_.count(identity)).max == 6)
    for (i <- d.indices; j <- d.indices if nb(i)(j)) assert(math.abs(d(i)(j) - 1.0) < 1e-9)
  }

  test("estadísticos suficientes ponderados coinciden con el cálculo directo") {
    val rnd = new Random(0)
    val x = Array.fill(50)(Array.fill(3)(rnd.nextGaussian()))
    val v = Array.fill(50)(0.5 + rnd.nextDouble())
    val p = StepParams(Array.fill(4)(Array.fill(3)(rnd.nextGaussian())), Array.fill(3)(1.0), Array.fill(4)(math.log(0.25)))
    val st = Stats.pass(x.iterator.zip(v.iterator), p, 1L)
    assert(math.abs(st.n.sum - v.sum) < 1e-9)
    assert(math.abs(st.s.map(_(0)).sum - x.indices.map(i => v(i) * x(i)(0)).sum) < 1e-9)
  }

  test("recupera una mezcla y conserva la topología (Spark)") {
    val (x, lab) = mixture(600, 1)
    val df = spark.createDataFrame(x.map(r => Tuple1(r.toSeq)).toSeq).toDF("features")
    val model = fast(6, 6).fit(df, "features")
    val nodes = x.map(model.predict)
    assert(purity(nodes, lab) > 0.95)
    assert(model.topologyPreservation > 0.5)
    assert(model.unknownProfile(Array(30.0, -30.0, 30.0)))
    assert(x.count(model.unknownProfile).toDouble / x.length < 0.05)
    val c = model.nodeCorrelation
    Linalg.cholesky(c)
  }

  test("dos capas: el estrato pequeño no se contamina") {
    val rnd = new Random(5)
    val big = Array.fill(950)(Array(rnd.nextGaussian(), rnd.nextGaussian()))
    val small = Array.fill(50)(Array(2.0 + 0.4 * rnd.nextGaussian(), 2.0 + 0.4 * rnd.nextGaussian()))
    val rows = big.map(r => (r.toSeq, "big")) ++ small.map(r => (r.toSeq, "small"))
    val df = spark.createDataFrame(rows.toSeq).toDF("features", "stratum")
    val two = new TwoLayerBayesSOM(fast(3, 3), fast(6, 6)).fit(df, "features", "stratum")
    val nodes = rows.map { case (f, s) => two.predict(f.toArray, s) }
    val contamination = (950 until 1000).map { i =>
      val same = nodes.indices.filter(j => nodes(j) == nodes(i))
      same.count(_ < 950).toDouble / same.size
    }.sum / 50
    assert(contamination < 0.05)
  }

  test("paridad con la versión Python sobre los mismos datos") {
    val dataFile = new java.io.File("../fixtures/mixture.csv")
    val expFile = new java.io.File("../fixtures/expected_python.txt")
    assume(dataFile.exists && expFile.exists, "genera los ficheros con python fixtures/make_fixtures.py")
    val lines = Source.fromFile(dataFile).getLines().drop(1).map(_.split(",").map(_.toDouble)).toArray
    val x = lines.map(_.take(3))
    val lab = lines.map(_(3).toInt)
    val expected = Source.fromFile(expFile).getLines().map(_.split("=")).map(a => a(0) -> a(1).toDouble).toMap
    val model = fast(6, 6).fitLocal(x)
    assert(purity(x.map(model.predict), lab) >= expected("purity") - 0.03)
    assert(math.abs(model.topologyPreservation - expected("topology_preservation")) < 0.15)
  }
}
