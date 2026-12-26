//! Chats in an SQLite file.

use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub struct Store(Connection);

/// Marks a chat as changed, if nobody else changed it since `rev`.
const CHANGE: &str = "UPDATE chats SET updated = unixepoch(), rev = rev + 1 WHERE id = ?1 AND rev = ?2";

#[derive(Serialize)]
pub struct Chat {
    pub id: i64,
    pub title: String,
    pub model: String,
    updated: i64,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// Thinking, tool calls and what they belong to, as in the chat API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Value>,
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        }
        if !path.exists() {
            super::private_file(path)?;
        }
        let db = Connection::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        // Conversations are private to the user, in older files too.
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
        // Older files lack these columns. `rev` grows with every change, so
        // that a page showing an older state cannot write over a newer one.
        if db.prepare("SELECT rev FROM chats LIMIT 0").is_err() {
            db.execute_batch("ALTER TABLE chats ADD COLUMN rev INTEGER NOT NULL DEFAULT 0")?;
        }
        if db.prepare("SELECT extra FROM messages LIMIT 0").is_err() {
            db.execute_batch("ALTER TABLE messages ADD COLUMN extra TEXT")?;
        }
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
        let mut q = self.0.prepare("SELECT role, content, extra FROM messages WHERE chat = ?1 ORDER BY id")?;
        let rows = q.query_map([chat], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, Option<String>>(2)?)))?;
        let read = |(role, content, extra): (_, _, Option<String>)| Ok(Message { role, content, extra: extra.map(|e| serde_json::from_str(&e)).transpose()? });
        rows.map(|r| read(r?)).collect()
    }

    /// How often the chat was changed.
    pub fn rev(&self, chat: i64) -> Result<Option<i64>> {
        Ok(self.0.query_row("SELECT rev FROM chats WHERE id = ?1", [chat], |r| r.get(0)).optional()?)
    }

    /// Whether the chat exists as of `rev` and the message was added.
    pub fn add(&mut self, chat: i64, rev: i64, m: &Message) -> Result<bool> {
        let t = self.0.transaction()?;
        if t.execute(CHANGE, [chat, rev])? == 0 {
            return Ok(false);
        }
        t.execute("INSERT INTO messages (chat, role, content, extra) VALUES (?1, ?2, ?3, ?4)", params![chat, m.role, m.content, m.extra.as_ref().map(Value::to_string)])?;
        t.commit()?;
        Ok(true)
    }

    /// Puts `all` in place of a chat's messages, wholly or not at all.
    pub fn replace(&mut self, chat: i64, rev: i64, all: &[Message]) -> Result<bool> {
        let t = self.0.transaction()?;
        if t.execute(CHANGE, [chat, rev])? == 0 {
            return Ok(false);
        }
        t.execute("DELETE FROM messages WHERE chat = ?1", [chat])?;
        for m in all {
            t.execute("INSERT INTO messages (chat, role, content, extra) VALUES (?1, ?2, ?3, ?4)", params![chat, m.role, m.content, m.extra.as_ref().map(Value::to_string)])?;
        }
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
        let say = |role: &str, content: &str| Message { role: role.into(), content: content.into(), extra: None };
        assert!(s.add(a, 0, &say("user", "hi 'there'"))? && s.add(b, 0, &say("user", "x"))?);
        // As a file from before these columns.
        s.0.execute_batch("ALTER TABLE messages DROP COLUMN extra; ALTER TABLE chats DROP COLUMN rev")?;
        drop(s);
        let mut s = Store::open(&path)?;
        let extra = Some(serde_json::json!({ "reasoning_content": "hm" }));
        assert!(s.add(a, 0, &Message { extra: extra.clone(), ..say("assistant", "héllo\n") })?);
        assert!(!s.add(999, 0, &say("user", "nobody"))?);
        drop(s);
        let s = Store::open(&path)?;
        assert_eq!(s.chats()?.len(), 2);
        assert_eq!(s.messages(a)?.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(), ["hi 'there'", "héllo\n"]);
        assert_eq!(s.messages(a)?[1].extra, extra);
        let mut s = s;
        let new = vec![Message { extra: extra.clone(), ..say("user", "again") }, say("assistant", "yes")];
        assert!(s.replace(a, 1, &new)? && !s.replace(999, 0, &new)?);
        // Another tab that still shows revision 1.
        assert!(!s.replace(a, 1, &[])? && !s.add(a, 1, &say("user", "late"))?);
        assert_eq!((s.rev(a)?, s.rev(999)?), (Some(2), None));
        assert_eq!((s.messages(a)?, s.messages(b)?.len()), (new, 1));
        s.delete(a)?;
        assert_eq!((s.chats()?.len(), s.messages(a)?.len(), s.messages(b)?.len()), (1, 0, 1));
        drop(s);
        for end in ["", "-wal", "-shm"] {
            std::fs::remove_file(format!("{}{end}", path.display())).ok();
        }
        Ok(())
    }
}
