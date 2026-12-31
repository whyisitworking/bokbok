package com.example.bokbokdemo

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels

class MainActivity : ComponentActivity() {
    private val model: SpeechModel by viewModels()
    private val clone: CloneModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            BokbokTheme {
                if (clone.isOpen) CloneScreen(clone, model) else SpeechScreen(model, clone::open)
            }
        }
    }
}
