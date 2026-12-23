import org.jetbrains.kotlin.gradle.dsl.KotlinVersion

plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.maven.publish)
}

description = "Downloads the models of kitten-oxide, English text to speech for Android"

android {
    namespace = "io.github.whyisitworking.kittenoxide.download"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        minSdk = 26
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        aarMetadata { minCompileSdk = 26 } // otherwise 37, also for the apps
    }
    sourceSets {
        // The HTTP client of a phone is not the one of the JDK, so the same tests run on both.
        named("test") { kotlin.directories += "src/sharedTest/java" }
        named("androidTest") { kotlin.directories += "src/sharedTest/java" }
    }
    testOptions {
        unitTests.all {
            val models = providers.environmentVariable("KT_MODELS").getOrElse("engine/models")
            it.systemProperty("kitten.models", rootProject.file("..").resolve(models).path)
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    explicitApi()
    // Apps with an older Kotlin can then use the package.
    compilerOptions {
        languageVersion = KotlinVersion.KOTLIN_2_2
        apiVersion = KotlinVersion.KOTLIN_2_2
    }
}

dependencies {
    api(project(":kitten-oxide"))
    testImplementation(libs.junit)
    androidTestImplementation(libs.junit)
    androidTestImplementation(libs.androidx.test.runner)
}
