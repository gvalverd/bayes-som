package io.github.gvalverd.bayessom

/** Rejilla del mapa: coordenadas, distancias y correlación del campo (spec/MODELO.md, §2). */
object Grid {
  val Jitter: Double = 1e-6

  def coordinates(rows: Int, cols: Int, topology: String = "rectangular"): Array[Array[Double]] = {
    require(rows >= 1 && cols >= 1, "rows y cols deben ser >= 1")
    val out = for (r <- 0 until rows; c <- 0 until cols) yield topology match {
      case "rectangular" => Array(r.toDouble, c.toDouble)
      case "hexagonal"   => Array(r * math.sqrt(3) / 2, c + 0.5 * (r % 2))
      case other         => throw new IllegalArgumentException(s"topología desconocida: $other")
    }
    out.toArray
  }

  def distances(coords: Array[Array[Double]]): Array[Array[Double]] =
    coords.map(a => coords.map(b => math.sqrt((a(0) - b(0)) * (a(0) - b(0)) + (a(1) - b(1)) * (a(1) - b(1)))))

  def correlation(dist: Array[Array[Double]], ell: Double): Array[Array[Double]] = {
    require(ell > 0, "ell debe ser > 0")
    dist.indices.map { i =>
      dist(i).indices.map(j => math.exp(-dist(i)(j) / ell) + (if (i == j) Jitter else 0.0)).toArray
    }.toArray
  }

  def neighbours(dist: Array[Array[Double]]): Array[Array[Boolean]] =
    dist.map(_.map(d => d > 0 && d < 1.0 + 1e-9))

  def defaultEllGrid(rows: Int, cols: Int, m: Int = 12): Array[Double] = {
    val hi = math.max(math.max(rows, cols), 2).toDouble
    val lo = 0.5
    (0 until m).map(i => lo * math.pow(hi / lo, i.toDouble / (m - 1))).toArray
  }
}
