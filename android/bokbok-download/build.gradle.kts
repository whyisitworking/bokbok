import org.jetbrains.kotlin.gradle.dsl.KotlinVersion

plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.maven.publish)
}

description = "Downloads the models of Bokbok, English text to speech for Android"

android {
    namespace = "io.github.whyisitworking.bokbok.download"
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
        val shared = listOf("src/sharedTest/java", "../bokbok/src/sharedTest/java")
        named("test") { kotlin.directories += shared }
        named("androidTest") { kotlin.directories += shared }
    }
    testOptions {
        unitTests.all {
            val models = providers.environmentVariable("BB_MODELS").getOrElse("models")
            it.systemProperty("bokbok.models", rootProject.file("..").resolve(models).path)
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
    api(project(":bokbok"))
    testImplementation(libs.junit)
    androidTestImplementation(libs.junit)
    androidTestImplementation(libs.androidx.test.runner)
}
