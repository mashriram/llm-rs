//! Chats in an SQLite file.

use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection};
use serde::Serialize;

pub struct Store(Connection);

#[derive(Serialize)]
pub struct Chat {
    id: i64,
    title: String,
    model: String,
    updated: i64,
}

#[derive(Serialize, Debug, PartialEq)]
pub struct Message {
    role: String,
    content: String,
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        }
        let db = Connection::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        // Conversations are private to the user.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
        db.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS chats (
                 id INTEGER PRIMARY KEY, title TEXT NOT NULL, model TEXT NOT NULL,
                 updated INTEGER NOT NULL DEFAULT (unixepoch()));
             CREATE TABLE IF NOT EXISTS messages (
                 id INTEGER PRIMARY KEY, chat INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                 role TEXT NOT NULL, content TEXT NOT NULL, created INTEGER NOT NULL DEFAULT (unixepoch()));
             CREATE INDEX IF NOT EXISTS messages_of_chat ON messages(chat, id);",
        )
        .with_context(|| format!("{} is not a usable chat file", path.display()))?;
        Ok(Self(db))
    }

    pub fn chats(&self) -> Result<Vec<Chat>> {
        let mut q = self.0.prepare("SELECT id, title, model, updated FROM chats ORDER BY updated DESC, id DESC")?;
        let rows = q.query_map([], |r| Ok(Chat { id: r.get(0)?, title: r.get(1)?, model: r.get(2)?, updated: r.get(3)? }))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn create(&self, title: &str, model: &str) -> Result<i64> {
        self.0.execute("INSERT INTO chats (title, model) VALUES (?1, ?2)", params![title, model])?;
        Ok(self.0.last_insert_rowid())
    }

    pub fn messages(&self, chat: i64) -> Result<Vec<Message>> {
        let mut q = self.0.prepare("SELECT role, content FROM messages WHERE chat = ?1 ORDER BY id")?;
        let rows = q.query_map([chat], |r| Ok(Message { role: r.get(0)?, content: r.get(1)? }))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Whether the chat exists and the message was added.
    pub fn add(&mut self, chat: i64, role: &str, content: &str) -> Result<bool> {
        let t = self.0.transaction()?;
        if t.execute("UPDATE chats SET updated = unixepoch() WHERE id = ?1", [chat])? == 0 {
            return Ok(false);
        }
        t.execute("INSERT INTO messages (chat, role, content) VALUES (?1, ?2, ?3)", params![chat, role, content])?;
        t.commit()?;
        Ok(true)
    }

    pub fn delete(&self, chat: i64) -> Result<()> {
        self.0.execute("DELETE FROM chats WHERE id = ?1", [chat])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chats_survive_reopening_and_delete_with_their_messages() -> Result<()> {
        let path = std::env::temp_dir().join(format!("llm_chats_{}.sqlite", std::process::id()));
        let mut s = Store::open(&path)?;
        let (a, b) = (s.create("first", "m")?, s.create("it's; DROP TABLE chats", "m")?);
        assert!(s.add(a, "user", "hi 'there'")? && s.add(a, "assistant", "héllo\n")? && s.add(b, "user", "x")?);
        assert!(!s.add(999, "user", "nobody")?);
        drop(s);
        let s = Store::open(&path)?;
        assert_eq!(s.chats()?.len(), 2);
        assert_eq!(s.messages(a)?.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(), ["hi 'there'", "héllo\n"]);
        s.delete(a)?;
        assert_eq!((s.chats()?.len(), s.messages(a)?.len(), s.messages(b)?.len()), (1, 0, 1));
        drop(s);
        for end in ["", "-wal", "-shm"] {
            std::fs::remove_file(format!("{}{end}", path.display())).ok();
        }
        Ok(())
    }
}
