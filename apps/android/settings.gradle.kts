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
        // A library that is not published yet: see the plan. An app is only released with a published one.
        providers.gradleProperty("bokbokMaven").orNull?.let { folder ->
            maven(url = uri(folder)) { content { includeGroup("io.github.whyisitworking") } }
        }
        google()
        mavenCentral()
    }
}

rootProject.name = "BokbokApp"
include(":app")
