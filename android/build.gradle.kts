import com.android.build.api.dsl.LibraryExtension
import com.vanniktech.maven.publish.AndroidSingleVariantLibrary
import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.MavenPublishBaseExtension
import com.vanniktech.maven.publish.SourcesJar
import org.jetbrains.kotlin.gradle.dsl.KotlinAndroidProjectExtension
import org.jetbrains.kotlin.gradle.dsl.KotlinVersion

plugins {
    alias(libs.plugins.android.library) apply false
    alias(libs.plugins.maven.publish) apply false
}

// How both packages are compiled.
subprojects {
    pluginManager.withPlugin("com.android.library") {
        extensions.configure<LibraryExtension> {
            compileSdk {
                version = release(37)
            }
            defaultConfig {
                minSdk = 26
                testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
                aarMetadata { minCompileSdk = 26 } // otherwise 37, also for the apps
            }
            compileOptions {
                sourceCompatibility = JavaVersion.VERSION_17
                targetCompatibility = JavaVersion.VERSION_17
            }
        }
        extensions.configure<KotlinAndroidProjectExtension> {
            explicitApi()
            // Apps with an older Kotlin can then use the package.
            compilerOptions {
                languageVersion = KotlinVersion.KOTLIN_2_2
                apiVersion = KotlinVersion.KOTLIN_2_2
            }
        }
    }
}

// The packages have the version of the library in them.
val libraryVersion = providers.fileContents(layout.projectDirectory.file("../Cargo.toml")).asText.get()
    .lineSequence().first { it.startsWith("version = ") }.substringAfter('"').substringBefore('"')

// Publishing, the same for both packages. scripts/make-maven.sh writes the files to dist/maven and checks them; only
// .github/workflows/release.yml uploads them.
subprojects {
    group = "io.github.whyisitworking"
    version = libraryVersion

    // From ORG_GRADLE_PROJECT_signingInMemoryKey. Local files need no signature.
    val signed = providers.gradleProperty("signingInMemoryKey").isPresent

    pluginManager.withPlugin("com.vanniktech.maven.publish.base") {
        extensions.configure<PublishingExtension> {
            repositories.maven {
                name = "dist"
                url = uri(rootProject.file("../dist/maven"))
            }
            // Where release.yml signs them, to try the key before anything is uploaded.
            repositories.maven {
                name = "signed"
                url = uri(rootProject.layout.buildDirectory.dir("signed"))
            }
        }
        extensions.configure<MavenPublishBaseExtension> {
            publishToMavenCentral(automaticRelease = false) // the upload waits until somebody presses Publish
            if (signed) signAllPublications()
            // Editors show the documentation from the sources. Maven Central wants the other jar too.
            configure(AndroidSingleVariantLibrary(JavadocJar.Empty(), SourcesJar.Sources(), "release"))
            pom {
                name = project.name
                description = provider { project.description }
                inceptionYear = "2026"
                url = "https://github.com/whyisitworking/bokbok"
                licenses {
                    license {
                        name = "The Apache License, Version 2.0"
                        url = "https://www.apache.org/licenses/LICENSE-2.0.txt"
                        distribution = "repo"
                    }
                }
                developers {
                    developer {
                        id = "whyisitworking"
                        name = "Suhel Chakraborty"
                        url = "https://github.com/whyisitworking"
                    }
                }
                scm {
                    url = "https://github.com/whyisitworking/bokbok"
                    connection = "scm:git:https://github.com/whyisitworking/bokbok.git"
                    developerConnection = "scm:git:ssh://git@github.com/whyisitworking/bokbok.git"
                }
            }
        }
        // make-maven.sh has checked the files in dist/maven, so only these may leave. The plugin uploads at the end of
        // the build, and not if a task has failed.
        tasks.withType<PublishToMavenRepository>().matching { !it.name.endsWith("ToDistRepository") }.configureEach {
            doLast {
                fun files(root: File) = root.resolve("io/github/whyisitworking/${project.name}/$version").walk()
                    .filter { it.isFile && it.extension !in setOf("asc", "md5", "sha1", "sha256", "sha512") }
                    .associateBy { it.name }

                val checked = files(rootProject.file("../dist/maven"))
                val sent = files(File(repository.url))
                if (checked.size != 5 || checked.keys != sent.keys) {
                    throw GradleException("dist/maven has ${checked.keys}, and these would be sent: ${sent.keys}")
                }
                for ((name, file) in checked) {
                    if (!file.readBytes().contentEquals(sent.getValue(name).readBytes())) {
                        throw GradleException("$name is not the one in dist/maven, which has been checked.")
                    }
                }
            }
        }
        // Otherwise Maven Central would refuse the files only after the upload.
        if (!signed) {
            tasks.matching { it.name == "prepareMavenCentralPublishing" }.configureEach {
                doFirst { throw GradleException("An upload to Maven Central needs signingInMemoryKey.") }
            }
        }
    }
}
