import org.jetbrains.kotlin.gradle.dsl.KotlinVersion

plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.maven.publish)
}

description = "Bokbok: English text to speech with KittenTTS 2 and Kokoro, on the device and without a network"

val repository: File = rootProject.file("..")
val rustTarget = "aarch64-linux-android"
val generated = layout.buildDirectory.dir("bokbok")

android {
    namespace = "io.github.whyisitworking.bokbok"
    compileSdk {
        version = release(37)
    }
    ndkVersion = "29.0.14206865"

    defaultConfig {
        minSdk = 26
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        consumerProguardFiles("consumer-rules.pro")
        aarMetadata { minCompileSdk = 26 } // otherwise 37, also for the apps
        ndk { abiFilters += "arm64-v8a" } // the library runs on nothing else
        externalNativeBuild {
            cmake {
                arguments += "-DBOKBOK_INCLUDE=$repository/include"
                arguments += "-DBOKBOK_LIBRARY=${generated.get()}/jniLibs/arm64-v8a/libbokbok.so"
            }
        }
    }
    externalNativeBuild {
        cmake { path = file("src/main/cpp/CMakeLists.txt") }
    }
    sourceSets {
        named("main") { jniLibs.directories += "${generated.get()}/jniLibs" }
        named("test") { kotlin.directories += "src/sharedTest/java" }
        named("androidTest") {
            kotlin.directories += "src/sharedTest/java"
            assets.directories += "${generated.get()}/testAssets"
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

val buildRustLibrary by tasks.registering(Exec::class) {
    description = "Builds the Rust library. Cargo itself knows what is up to date."
    val host = if (System.getProperty("os.name").startsWith("Mac")) "darwin-x86_64" else "linux-x86_64"
    val ndk = androidComponents.sdkComponents.ndkDirectory.get().asFile
    val home = System.getProperty("user.home")
    val cargo = File(home, ".cargo/bin/cargo")
    workingDir = repository
    environment(
        "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER",
        "$ndk/toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android26-clang",
    )
    // Keeps the builder's name out of messages.
    environment("CARGO_ENCODED_RUSTFLAGS", "--remap-path-prefix=$home=/build")
    commandLine(
        if (cargo.exists()) cargo.path else "cargo",
        // Only this crate type: cargo skips link-time optimisation when it makes a Rust library along with it.
        "rustc", "--locked", "--release", "--lib", "--crate-type", "cdylib", "--features", "vulkan", "--target", rustTarget,
        "--target-dir", "$repository/target/android-package", // not the one of the demo and of other builds
    )
}

val copyRustLibrary by tasks.registering(Copy::class) {
    dependsOn(buildRustLibrary)
    from(File(repository, "target/android-package/$rustTarget/release/libbokbok.so"))
    into(generated.map { it.dir("jniLibs/arm64-v8a") })
}

val modelFolder = repository.resolve(providers.environmentVariable("BB_MODELS").getOrElse("models"))

val copyTestModel by tasks.registering {
    description = "Puts pico into the tests, from the folder BB_MODELS."
    val models = listOf("pico.ktw", "pico_en.ktv", "en_frontend.ktf").map { File(modelFolder, it) }
    val output = generated.map { it.dir("testAssets/models") }
    inputs.files(models)
    outputs.dir(output)
    // Not a Copy task, which Gradle skips without a word if no file is there.
    doLast {
        val missing = models.filterNot { it.exists() }
        if (missing.isNotEmpty()) {
            throw GradleException("Missing: $missing. Run scripts/fetch-models.sh.")
        }
        models.forEach { it.copyTo(output.get().file(it.name).asFile, overwrite = true) }
    }
}

// With several devices, ANDROID_SERIAL has to name one, for Gradle as for adb.
val adb = androidComponents.sdkComponents.adb.get().asFile.path
val largeModels = "/data/local/tmp/bokbok-models" // as in TestSupport.kt

val pushLargeModels by tasks.registering(Exec::class) {
    description = "Puts nano, mini and Kokoro onto the device. In the tests, their 765 MB would be there several times."
    val models = listOf(
        "nano.ktw", "nano_en.ktv", "mini.ktw", "mini_en.ktv", "kokoro.ktw", "kokoro_en.ktv", "en_frontend.ktf",
    )
    commandLine(
        listOf("sh", "-ec", "adb=\$1; to=\$2; shift 2; \"\$adb\" shell mkdir -p \"\$to\"; \"\$adb\" push \"\$@\" \"\$to/\"")
            + listOf("sh", adb, largeModels) + models.map { File(modelFolder, it).path }
    )
}

val removeLargeModels by tasks.registering(Exec::class) {
    description = "Takes nano, mini and Kokoro off the device again."
    commandLine(adb, "shell", "rm", "-rf", largeModels)
}

tasks.named("preBuild") { dependsOn(copyRustLibrary) }
tasks.matching { it.name == "preDebugAndroidTestBuild" }.configureEach { dependsOn(copyTestModel) }
tasks.matching { it.name == "connectedDebugAndroidTest" }.configureEach {
    dependsOn(pushLargeModels)
    finalizedBy(removeLargeModels)
}

dependencies {
    api(libs.kotlinx.coroutines.core)
    testImplementation(libs.junit)
    androidTestImplementation(libs.kotlinx.coroutines.android) // the main thread
    androidTestImplementation(libs.junit)
    androidTestImplementation(libs.androidx.test.runner)
}
