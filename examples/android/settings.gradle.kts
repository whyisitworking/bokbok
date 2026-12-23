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

rootProject.name = "KittenDemo"
include(":app")

// Builds the library from this repository. Your own app leaves this out, and takes the library from Maven Central.
includeBuild("../../android") {
    dependencySubstitution {
        for (name in listOf("kitten-oxide", "kitten-oxide-download")) {
            substitute(module("io.github.whyisitworking:$name")).using(project(":$name"))
        }
    }
}
