pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "BokbokDemo"
include(":app")

// Builds the library from this repository. Your own app leaves this out, and takes the library from Maven Central.
includeBuild("../../android") {
    dependencySubstitution {
        for (name in listOf("bokbok", "bokbok-download")) {
            substitute(module("io.github.whyisitworking:$name")).using(project(":$name"))
        }
    }
}
