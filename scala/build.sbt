// bayes-som para Spark (Scala 2.13). Implementa spec/MODELO.md, igual que la versión Python.
// Licencia y autores pendientes de la decisión D2: no publicar hasta resolverla.
ThisBuild / organization := "io.github.gvalverd"
ThisBuild / version      := "0.1.0-SNAPSHOT"
ThisBuild / scalaVersion := "2.13.14"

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
      "--add-opens=java.base/java.nio=ALL-UNNAMED",
      "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
      "--add-opens=java.base/java.util=ALL-UNNAMED"
    ),
    Test / parallelExecution := false
  )
