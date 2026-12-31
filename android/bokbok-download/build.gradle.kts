plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.maven.publish)
}

description = "Downloads the models of Bokbok, English text to speech for Android"

android {
    namespace = "io.github.whyisitworking.bokbok.download"
    sourceSets {
        // The HTTP client of a phone is not the one of the JDK, so the same tests run on both.
        val shared = listOf("src/sharedTest/java", "../bokbok/src/sharedTest/java")
        named("test") { kotlin.directories += shared }
        named("androidTest") { kotlin.directories += shared }
    }
    testOptions {
        unitTests.all {
            val models = providers.environmentVariable("BB_MODELS").getOrElse("models")
            it.systemProperty("bokbok.models", rootProject.file("..").resolve(models).path)
            it.systemProperty("bokbok.allModels", providers.gradleProperty("bokbok.allModels").isPresent)
        }
    }
}

dependencies {
    api(project(":bokbok"))
    testImplementation(libs.junit)
    androidTestImplementation(libs.junit)
    androidTestImplementation(libs.androidx.test.runner)
}
