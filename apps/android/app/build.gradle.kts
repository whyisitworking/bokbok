plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.ksp)
}

// The upload key for Google Play, in ~/.gradle/gradle.properties. play/README.md says how to make it.
val uploadKey: String? = providers.gradleProperty("BOKBOK_UPLOAD_STORE_FILE").orNull

android {
    namespace = "io.github.whyisitworking.bokbok.app"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "io.github.whyisitworking.bokbok.app"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += "arm64-v8a" } // the library runs on nothing else
        // Anyone can add a report there, and only the owner can read them.
        buildConfigField("String", "REPORT_URL", "\"https://firestore.googleapis.com/v1/projects/zero-alpha-play/databases/(default)/documents/bokbok-reports\"")
    }
    signingConfigs {
        if (uploadKey != null) create("upload") {
            storeFile = file(uploadKey)
            storePassword = providers.gradleProperty("BOKBOK_UPLOAD_STORE_PASSWORD").get()
            keyAlias = providers.gradleProperty("BOKBOK_UPLOAD_KEY_ALIAS").get()
            keyPassword = providers.gradleProperty("BOKBOK_UPLOAD_KEY_PASSWORD").get()
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            // Without the upload key, the debug one: enough for your own phone, and Google Play refuses it.
            signingConfig = signingConfigs.findByName("upload") ?: signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    testOptions { unitTests.isReturnDefaultValues = true }
}

val copyPico by tasks.registering(Copy::class) {
    description = "Puts Kitten Pico into the app. The library's fromAssets looks for it in assets/bokbok."
    val folder = providers.gradleProperty("bokbokModels").orNull
        ?: throw GradleException("Set bokbokModels in ~/.gradle/gradle.properties to the folder with pico.ktw.")
    val names = listOf("pico.ktw", "pico_en.ktv", "en_frontend.ktf")
    names.forEach { require(File(folder, it).exists()) { "$folder has no $it. Run scripts/fetch-models.sh pico." } }
    from(names.map { File(folder, it) })
    into(layout.buildDirectory.dir("pico/bokbok"))
}
android.sourceSets.named("main") { assets.directories += layout.buildDirectory.dir("pico").get().asFile.path }
tasks.named("preBuild") { dependsOn(copyPico) }

dependencies {
    implementation(platform(libs.compose.bom))
    androidTestImplementation(platform(libs.compose.bom))
    implementation(libs.compose.material3)
    implementation(libs.core.ktx)
    implementation(libs.activity.compose)
    implementation(libs.lifecycle.compose)
    implementation(libs.compose.ui.tooling.preview)
    implementation(libs.coroutines.android)
    implementation(libs.navigation3.runtime)
    implementation(libs.navigation3.ui)
    implementation(libs.media3.session)
    implementation(libs.work)
    implementation(libs.room.runtime)
    implementation(libs.datastore)
    implementation(libs.jsoup)
    implementation(libs.pdfbox)
    implementation(libs.bokbok)
    implementation(libs.bokbok.download)
    ksp(libs.room.compiler)
    debugImplementation(libs.compose.ui.tooling)
    debugImplementation(libs.compose.ui.test.manifest)
    testImplementation(libs.junit)
    testImplementation(libs.coroutines.test)
    androidTestImplementation(libs.junit)
    androidTestImplementation(libs.test.runner)
    androidTestImplementation(libs.test.rules)
    androidTestImplementation(libs.coroutines.test)
    androidTestImplementation(libs.compose.ui.test)
}
