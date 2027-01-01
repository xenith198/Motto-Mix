plugins {
    id("com.android.application") version "9.0.1"
    id("org.jetbrains.kotlin.android") version "2.3.21"
    id("org.jetbrains.kotlin.plugin.compose") version "2.3.21"
    id("com.chaquo.python") version "17.2.0"
}
android {
    namespace = "com.skyline.mottomix"
    compileSdk = 36
    defaultConfig {
        applicationId = "com.skyline.mottomix"
        minSdk = 29
        targetSdk = 36
        versionCode = 3
        versionName = "0.1.1"
        ndk { abiFilters += providers.gradleProperty("abi").getOrElse("arm64-v8a") }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    sourceSets["main"].jniLibs.srcDir("build/jniLibs")
    sourceSets["main"].assets.srcDir("build/mixAssets")
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging { jniLibs { useLegacyPackaging = true } }
    lint { checkReleaseBuilds = false }
}
kotlin { jvmToolchain(17) }
chaquopy {
    sourceSets { getByName("main") { srcDir("build/engine") } }
    defaultConfig {
        version = "3.10"
        pip {
            install("numpy==1.23.3")
            install("scipy==1.8.1")
            install("soundfile==0.13.1")
            install("pyloudnorm==0.1.1")
        }
    }
}
dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.02.00"))
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.9.4")
    implementation("androidx.compose.foundation:foundation")
    implementation("io.github.feice11:mochi-compose:0.8.1")
    implementation("io.github.feice11:mochi-ios:0.8.1")
    implementation("io.github.feice11:mochi-icons:0.8.1")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
}
