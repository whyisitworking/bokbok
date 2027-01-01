package io.github.whyisitworking.bokbok.app.data

import android.content.Context
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.Update
import kotlinx.coroutines.flow.Flow

@Entity(tableName = "items")
data class ItemRow(
    @PrimaryKey(autoGenerate = true) val id: Long = 0, val isBook: Boolean, val title: String, val usedAt: Long,
    val seconds: Int, val chapter: Int = 0, val sentence: Int = 0, val voice: String? = null, val speed: Float? = null,
    val toldSpeed: Boolean = false, val isRemoved: Boolean = false,
)

@Entity(tableName = "chapters", primaryKeys = ["itemId", "number"])
data class ChapterRow(val itemId: Long, val number: Int, val title: String, val characters: Int)

@Entity(tableName = "voices", primaryKeys = ["model", "name"])
data class VoiceRow(val model: String, val name: String, val label: String, val file: String?, val createdAt: Long)

@Dao
interface ItemDao {
    @Query("SELECT * FROM items WHERE isRemoved = 0 ORDER BY usedAt DESC, id DESC")
    fun recent(): Flow<List<ItemRow>>

    @Query("SELECT * FROM items WHERE id = :id")
    suspend fun find(id: Long): ItemRow?

    @Insert
    suspend fun insert(item: ItemRow): Long

    @Update
    suspend fun update(item: ItemRow)

    @Query("UPDATE items SET isRemoved = :isRemoved WHERE id = :id")
    suspend fun setRemoved(id: Long, isRemoved: Boolean)

    @Query("SELECT id FROM items WHERE isRemoved = 1")
    suspend fun removed(): List<Long>

    @Query("DELETE FROM items WHERE id = :id")
    suspend fun delete(id: Long)

    @Insert
    suspend fun insertChapters(chapters: List<ChapterRow>)

    @Query("SELECT * FROM chapters WHERE itemId = :itemId ORDER BY number")
    suspend fun chapters(itemId: Long): List<ChapterRow>

    @Query("DELETE FROM chapters WHERE itemId = :itemId")
    suspend fun deleteChapters(itemId: Long)
}

@Dao
interface VoiceDao {
    @Query("SELECT * FROM voices ORDER BY createdAt")
    suspend fun all(): List<VoiceRow>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(voice: VoiceRow)

    @Query("DELETE FROM voices WHERE model = :model AND name = :name")
    suspend fun delete(model: String, name: String)
}

@Database(entities = [ItemRow::class, ChapterRow::class, VoiceRow::class], version = 1, exportSchema = false)
abstract class BokbokDatabase : RoomDatabase() {
    abstract fun items(): ItemDao
    abstract fun voices(): VoiceDao
}

/** @param name Null: in memory, for tests. */
fun openDatabase(context: Context, name: String? = "bokbok.db"): BokbokDatabase {
    val app = context.applicationContext
    val builder = if (name == null) {
        Room.inMemoryDatabaseBuilder(app, BokbokDatabase::class.java)
    } else {
        Room.databaseBuilder(app, BokbokDatabase::class.java, name)
    }
    return builder.build()
}
