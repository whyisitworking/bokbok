// Older than what the packages are built with, because an app may be too: these versions show that it can use them.
plugins {
    id("com.android.application") version "8.10.1"
    id("org.jetbrains.kotlin.android") version "2.2.0"
}

android {
    namespace = "com.example.customer"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.customer"
        minSdk = 26
        targetSdk = 35
    }
    buildTypes {
        release {
            // Shrinking can break native libraries, which find classes by name.
            isMinifyEnabled = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
            signingConfig = signingConfigs["debug"]
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions { jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17 }
}

dependencies {
    implementation("io.github.whyisitworking:kitten-oxide-download:" + providers.gradleProperty("release.version").get())
}
