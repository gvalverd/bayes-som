package io.github.gvalverd.bayessom

/** Álgebra lineal mínima para matrices K x K (K del orden de cientos). Sin dependencias. */
object Linalg {
  type Mat = Array[Array[Double]]

  /** Factor de Cholesky inferior L con A = L Lᵀ. */
  def cholesky(a: Mat): Mat = {
    val n = a.length
    val l = Array.ofDim[Double](n, n)
    var i = 0
    while (i < n) {
      var j = 0
      while (j <= i) {
        var s = a(i)(j)
        var k = 0
        while (k < j) { s -= l(i)(k) * l(j)(k); k += 1 }
        if (i == j) {
          require(s > 0, s"matriz no definida positiva en la fila $i")
          l(i)(i) = math.sqrt(s)
        } else l(i)(j) = s / l(j)(j)
        j += 1
      }
      i += 1
    }
    l
  }

  /** Resuelve L y = b con L triangular inferior. */
  def solveLower(l: Mat, b: Array[Double]): Array[Double] = {
    val n = b.length
    val y = new Array[Double](n)
    var i = 0
    while (i < n) {
      var s = b(i)
      var k = 0
      while (k < i) { s -= l(i)(k) * y(k); k += 1 }
      y(i) = s / l(i)(i)
      i += 1
    }
    y
  }

  /** Resuelve Lᵀ x = y con L triangular inferior. */
  def solveUpperT(l: Mat, y: Array[Double]): Array[Double] = {
    val n = y.length
    val x = new Array[Double](n)
    var i = n - 1
    while (i >= 0) {
      var s = y(i)
      var k = i + 1
      while (k < n) { s -= l(k)(i) * x(k); k += 1 }
      x(i) = s / l(i)(i)
      i -= 1
    }
    x
  }

  def cholSolve(l: Mat, b: Array[Double]): Array[Double] = solveUpperT(l, solveLower(l, b))

  def inverse(a: Mat): Mat = {
    val l = cholesky(a)
    val n = a.length
    val cols = (0 until n).map { j => val e = new Array[Double](n); e(j) = 1.0; cholSolve(l, e) }
    Array.tabulate(n, n)((i, j) => cols(j)(i))
  }

  def logDet(l: Mat): Double = 2.0 * l.indices.map(i => math.log(l(i)(i))).sum

  def matVec(a: Mat, x: Array[Double]): Array[Double] =
    a.map(row => { var s = 0.0; var k = 0; while (k < x.length) { s += row(k) * x(k); k += 1 }; s })

  def dot(a: Array[Double], b: Array[Double]): Double = {
    var s = 0.0; var k = 0
    while (k < a.length) { s += a(k) * b(k); k += 1 }
    s
  }

  def quad(a: Mat, x: Array[Double]): Double = dot(x, matVec(a, x))
}
