plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

// The kitten-oxide checkout to build the library from and take the models of.
val kitten: File = rootProject.file(providers.gradleProperty("kitten.root").getOrElse("../.."))
val rustTarget = "aarch64-linux-android"
val generated = layout.buildDirectory.dir("kitten")

android {
    namespace = "com.example.kittendemo"
    compileSdk {
        version = release(37)
    }
    ndkVersion = "29.0.14206865"

    defaultConfig {
        applicationId = "com.example.kittendemo"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" } // the library runs on nothing else
        externalNativeBuild {
            cmake {
                arguments += "-DKITTEN_INCLUDE=$kitten/engine/include"
                arguments += "-DKITTEN_LIBRARY=${generated.get()}/jniLibs/arm64-v8a/libkitten_oxide.so"
            }
        }
    }
    buildTypes {
        release {
            // Enough for your own phone. A published app needs a key of its own.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    externalNativeBuild {
        cmake { path = file("src/main/cpp/CMakeLists.txt") }
    }
    sourceSets.getByName("main") {
        assets.directories += "${generated.get()}/assets"
        jniLibs.directories += "${generated.get()}/jniLibs"
    }
    androidResources { noCompress += listOf("ktw", "ktv", "ktf") } // weights do not compress
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures { compose = true }
}

val buildRustLibrary by tasks.registering(Exec::class) {
    description = "Builds the Rust library. Cargo itself knows what is up to date."
    val host = if (System.getProperty("os.name").startsWith("Mac")) "darwin-x86_64" else "linux-x86_64"
    val ndk = androidComponents.sdkComponents.ndkDirectory.get().asFile
    val cargo = File(System.getProperty("user.home"), ".cargo/bin/cargo")
    workingDir = File(kitten, "rust")
    environment(
        "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER",
        "$ndk/toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android26-clang",
    )
    commandLine(
        if (cargo.exists()) cargo.path else "cargo",
        "build", "--release", "--lib", "--features", "vulkan", "--target", rustTarget,
        "--target-dir", "$kitten/rust/target", // wherever the user's settings say
    )
}

val copyRustLibrary by tasks.registering(Copy::class) {
    dependsOn(buildRustLibrary)
    from(File(kitten, "rust/target/$rustTarget/release/libkitten_oxide.so"))
    into(generated.map { it.dir("jniLibs/arm64-v8a") })
}

val copyAssets by tasks.registering(Sync::class) {
    description = "Puts the model files and licence texts into the app."
    val models = listOf("nano.ktw", "nano_en.ktv", "en_frontend.ktf").map { File(kitten, "engine/models/$it") }
    val licences = listOf("engine/licenses", "engine/THIRD_PARTY_NOTICES.md").map { File(kitten, it) }
    doFirst {
        val missing = (models + licences).filterNot { it.exists() }
        if (missing.isNotEmpty()) {
            throw GradleException("Missing: $missing. Download the models as the quick start in README.md shows.")
        }
    }
    into(generated.map { it.dir("assets") })
    from(models) { into("models") }
    from(licences) { into("licences") }
    from(File(kitten, "LICENSE")) {
        into("licences")
        rename { "Apache-2.0-kitten-oxide.txt" }
    }
}

tasks.named("preBuild") { dependsOn(copyRustLibrary, copyAssets) }

dependencies {
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
}
