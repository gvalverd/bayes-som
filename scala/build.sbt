// bayes-som para Spark (Scala 2.13). Implementa spec/MODELO.md, igual que la versión Python.
// Autores: Gabriel Antonio Valverde Castilla y José Manuel Mira McWilliams. Licencia dual: MIT o GPL-3.0 o posterior.
ThisBuild / organization := "io.github.gvalverd"
ThisBuild / version      := "0.1.0-SNAPSHOT"
ThisBuild / scalaVersion := "2.13.14"
ThisBuild / licenses     := Seq(
  "MIT"              -> url("https://opensource.org/license/mit"),
  "GPL-3.0-or-later" -> url("https://www.gnu.org/licenses/gpl-3.0.html")
)
ThisBuild / homepage     := Some(url("https://github.com/gvalverd/bayes-som"))
ThisBuild / scmInfo      := Some(ScmInfo(url("https://github.com/gvalverd/bayes-som"),
                                         "scm:git@github.com:gvalverd/bayes-som.git"))
ThisBuild / developers   := List(
  Developer("gvalverd", "Gabriel Antonio Valverde Castilla", "", url("https://github.com/gvalverd")),
  Developer("jmira", "José Manuel Mira McWilliams", "", url("https://orcid.org/0000-0001-6105-8714"))
)

val sparkVersion = "3.5.3"

lazy val root = (project in file("."))
  .settings(
    name := "bayes-som-spark",
    libraryDependencies ++= Seq(
      "org.apache.spark" %% "spark-sql"   % sparkVersion % Provided,
      "org.apache.spark" %% "spark-mllib" % sparkVersion % Provided,
      "org.apache.commons" % "commons-math3" % "3.6.1",
      "org.scalatest"    %% "scalatest"  % "3.2.19" % Test   // Provided ya está en el classpath de test
    ),
    Test / fork := true,
    Test / javaOptions ++= Seq(
      "-Xmx2g",
      // Spark 3.5 en Java 17+
      "--add-opens=java.base/java.lang=ALL-UNNAMED",
      "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",   // Kryo serializa lambdas
      "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
      "--add-opens=java.base/java.io=ALL-UNNAMED",
      "--add-opens=java.base/java.net=ALL-UNNAMED",
      "--add-opens=java.base/java.nio=ALL-UNNAMED",
      "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED",
      "--add-opens=java.base/sun.nio.cs=ALL-UNNAMED",
      "--add-opens=java.base/sun.security.action=ALL-UNNAMED",
      "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED",
      "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
      "--add-opens=java.base/java.util=ALL-UNNAMED"
    ),
    Test / parallelExecution := false
  )
