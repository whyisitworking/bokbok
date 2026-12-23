pluginManagement {
    repositories {
        google()
        mavenCentral()
    }
}
dependencyResolutionManagement {
    repositories {
        // Our packages come from the files of the release, and from nowhere else.
        exclusiveContent {
            forRepository { maven(uri(providers.gradleProperty("release.files").get())) }
            filter { includeGroup("io.github.whyisitworking") }
        }
        google()
        mavenCentral()
    }
}

rootProject.name = "Customer"
