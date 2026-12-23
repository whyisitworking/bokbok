package io.github.whyisitworking.kittenoxide

import android.content.ContentProvider
import android.content.ContentValues
import android.net.Uri
import android.os.Bundle
import android.os.Process
import kotlinx.coroutines.runBlocking

/** Copies pico in another process of the app, for [AssetsTest]. */
class OtherProcess : ContentProvider() {
    override fun call(method: String, arg: String?, extras: Bundle?) = Bundle().apply {
        putInt("process", Process.myPid())
        try {
            runBlocking { KittenModel.PICO.fromAssets(context!!, "models") }
        } catch (e: Exception) {
            putString("error", e.toString())
        }
    }

    override fun onCreate() = true
    override fun query(
        uri: Uri, projection: Array<String>?, selection: String?, selectionArgs: Array<String>?, sortOrder: String?,
    ) = null
    override fun getType(uri: Uri) = null
    override fun insert(uri: Uri, values: ContentValues?) = null
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<String>?) = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<String>?) = 0

    companion object {
        val address: Uri = Uri.parse("content://io.github.whyisitworking.kittenoxide.test.other")
    }
}
