//! SQLite inbox and agent state. All state lives here (Ralph-style ticks).

use rusqlite::{params, Connection, OptionalExtension, Row};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    author_id INTEGER NOT NULL,
    author TEXT NOT NULL,
    content TEXT NOT NULL,
    reply_to INTEGER,
    created_at INTEGER NOT NULL,
    mentions_me INTEGER NOT NULL DEFAULT 0,
    read INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS reactions (
    message_id INTEGER NOT NULL,
    emoji TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    PRIMARY KEY (message_id, emoji, user_id)
);
CREATE TABLE IF NOT EXISTS bot_messages (
    id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    content TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS threads (id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL, created_at INTEGER);
CREATE TABLE IF NOT EXISTS pending_reactions (
    message_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    emoji TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    user TEXT NOT NULL,
    seen INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (message_id, emoji, user_id)
);
CREATE TABLE IF NOT EXISTS schedules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id INTEGER NOT NULL,
    prompt TEXT NOT NULL,
    next_at INTEGER NOT NULL,
    repeat TEXT NOT NULL DEFAULT 'none',
    created_by TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id INTEGER,
    guild_id INTEGER,
    content TEXT NOT NULL,
    expires_at INTEGER,
    created_by TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
";

const DAY_MS: i64 = 86_400_000;

/// A task the agent runs at `next_at` (unix ms) in `channel_id`.
/// `repeat` is `none` | `daily` | `weekly`.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    pub id: i64,
    pub channel_id: u64,
    pub prompt: String,
    pub next_at: i64,
    pub repeat: String,
    pub created_by: String,
}

fn schedule_from_row(r: &Row) -> rusqlite::Result<Schedule> {
    Ok(Schedule {
        id: r.get(0)?,
        channel_id: r.get::<_, i64>(1)? as u64,
        prompt: r.get(2)?,
        next_at: r.get(3)?,
        repeat: r.get(4)?,
        created_by: r.get(5)?,
    })
}

/// A fact the agent keeps. Exactly one of `channel_id` (channel scope) / `guild_id`
/// (server scope) is set; `expires_at` is unix ms, `None` = never.
#[derive(Debug, Clone, PartialEq)]
pub struct Memory {
    pub id: i64,
    pub channel_id: Option<u64>,
    pub guild_id: Option<u64>,
    pub content: String,
    pub expires_at: Option<i64>,
    pub created_by: String,
    pub created_at: i64,
}

const MEMORY_COLS: &str = "id, channel_id, guild_id, content, expires_at, created_by, created_at";

/// A memory is visible from `channel` (guild `?2`, may be NULL) at time `?3` unless expired.
const MEMORY_VISIBLE: &str = "(channel_id = ?1 OR (?2 IS NOT NULL AND guild_id = ?2)) AND (expires_at IS NULL OR expires_at > ?3)";

fn memory_from_row(r: &Row) -> rusqlite::Result<Memory> {
    Ok(Memory {
        id: r.get(0)?,
        channel_id: r.get::<_, Option<i64>>(1)?.map(|c| c as u64),
        guild_id: r.get::<_, Option<i64>>(2)?.map(|g| g as u64),
        content: r.get(3)?,
        expires_at: r.get(4)?,
        created_by: r.get(5)?,
        created_at: r.get(6)?,
    })
}

const SCHEDULE_COLS: &str = "id, channel_id, prompt, next_at, repeat, created_by";

/// Acknowledgement emoji: stored as reactions but never wake the agent.
const ACK_EMOJI: &[&str] = &["👍", "❤️", "✅", "🙏", "👌", "🎉", "😄", "😊"];

/// Strips variation selectors (U+FE0F) and skin tones (U+1F3FB..U+1F3FF).
fn normalize_emoji(e: &str) -> String {
    e.chars().filter(|c| *c != '\u{FE0F}' && !('\u{1F3FB}'..='\u{1F3FF}').contains(c)).collect()
}

pub fn is_ack_emoji(e: &str) -> bool {
    let e = normalize_emoji(e);
    ACK_EMOJI.iter().any(|a| normalize_emoji(a) == e)
}

/// A reaction on one of the bot's messages that the agent has not seen yet.
#[derive(Debug)]
pub struct PendingReaction {
    pub user: String,
    pub emoji: String,
    pub message_id: u64,
    /// content of the bot message that was reacted to
    pub content: String,
}

/// An incoming message. Snowflakes fit in i64; `created_at` is unix ms.
#[derive(Debug, Clone, PartialEq)]
pub struct Msg {
    pub id: u64,
    pub channel_id: u64,
    pub author_id: u64,
    pub author: String,
    pub content: String,
    pub reply_to: Option<u64>,
    pub created_at: i64,
    pub mentions_me: bool,
}

/// Consecutive messages from one author in one channel, answered as one thought.
#[derive(Debug)]
pub struct Block {
    pub channel_id: u64,
    pub author_id: u64,
    pub author: String,
    pub messages: Vec<Msg>,
}

const BURST_GAP_MS: i64 = 60_000;

/// Merges consecutive messages (same channel, same author, gap <= 60s) into blocks.
pub fn group_bursts(msgs: Vec<Msg>) -> Vec<Block> {
    let mut blocks: Vec<Block> = Vec::new();
    for m in msgs {
        if let Some(b) = blocks.last_mut() {
            let last = b.messages.last().expect("blocks are never empty");
            if b.channel_id == m.channel_id
                && b.author_id == m.author_id
                && m.created_at - last.created_at <= BURST_GAP_MS
            {
                b.messages.push(m);
                continue;
            }
        }
        blocks.push(Block {
            channel_id: m.channel_id,
            author_id: m.author_id,
            author: m.author.clone(),
            messages: vec![m],
        });
    }
    blocks
}

pub struct Store {
    conn: Connection,
}

fn msg_from_row(r: &Row) -> rusqlite::Result<Msg> {
    Ok(Msg {
        id: r.get::<_, i64>(0)? as u64,
        channel_id: r.get::<_, i64>(1)? as u64,
        author_id: r.get::<_, i64>(2)? as u64,
        author: r.get(3)?,
        content: r.get(4)?,
        reply_to: r.get::<_, Option<i64>>(5)?.map(|v| v as u64),
        created_at: r.get(6)?,
        mentions_me: r.get(7)?,
    })
}

/// Starts the stored text of what the channel's chat (main) wrote to one of its threads.
pub const FROM_MAIN: &str = "[from main] ";

/// A thread kiki made. `state`: queued | working | done | failed, or empty for one without a job.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreadRow {
    pub id: u64,
    pub parent: u64,
    pub title: String,
    pub state: String,
    pub report: String,
    /// The LLM model and reasoning effort asked for this thread; empty: the default.
    pub model: String,
    pub effort: String,
}

impl ThreadRow {
    /// A job is waiting or running: it, not the ticks, reads the thread.
    pub fn busy(&self) -> bool {
        matches!(self.state.as_str(), "queued" | "working")
    }
}

/// Starts the stored text of what was said in a voice call (`messages` and `bot_messages`).
pub const SPOKEN: &str = "🔊 ";

/// A row id for spoken words, which have no Discord message: laid out like a snowflake, so it sorts by time.
pub fn spoken_id(now_ms: i64) -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    const DISCORD_EPOCH_MS: i64 = 1_420_070_400_000;
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 0x3f_ffff;
    ((now_ms - DISCORD_EPOCH_MS).max(0) as u64) << 22 | n
}

pub const BOT_AUTHOR: &str = "you (bot)";

const MSG_COLS: &str = "id, channel_id, author_id, author, content, reply_to, created_at, mentions_me";

impl Store {
    pub fn open(path: &str) -> rusqlite::Result<Self> {
        let conn = Connection::open(path)?;
        conn.execute_batch(SCHEMA)?;
        // columns of thread jobs, added to tables made before them (fails when already there)
        for column in ["title TEXT", "state TEXT", "report TEXT", "model TEXT", "effort TEXT"] {
            let _ = conn.execute(&format!("ALTER TABLE threads ADD COLUMN {column}"), []);
        }
        Ok(Self { conn })
    }

    pub fn insert_message(&self, m: &Msg) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO messages (id, channel_id, author_id, author, content, reply_to, created_at, mentions_me)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                m.id as i64,
                m.channel_id as i64,
                m.author_id as i64,
                m.author,
                m.content,
                m.reply_to.map(|v| v as i64),
                m.created_at,
                m.mentions_me
            ],
        )?;
        Ok(())
    }

    /// Oldest unread first, so a `limit` leaves the newest ones unread for the next read.
    pub fn unread(&self, channel: Option<u64>, limit: usize) -> rusqlite::Result<Vec<Msg>> {
        let mut st = self.conn.prepare(&format!(
            "SELECT {MSG_COLS} FROM messages WHERE read = 0 AND (?1 IS NULL OR channel_id = ?1)
             ORDER BY created_at, id LIMIT ?2"
        ))?;
        let rows = st.query_map(params![channel.map(|c| c as i64), limit as i64], msg_from_row)?;
        rows.collect()
    }

    /// Newest `limit` messages of a channel (read or not), returned oldest first.
    pub fn recent(&self, channel: u64, limit: usize) -> rusqlite::Result<Vec<Msg>> {
        let mut st = self.conn.prepare(&format!(
            "SELECT {MSG_COLS} FROM
               (SELECT * FROM messages WHERE channel_id = ?1 ORDER BY created_at DESC, id DESC LIMIT ?2)
             ORDER BY created_at, id"
        ))?;
        let rows = st.query_map(params![channel as i64, limit as i64], msg_from_row)?;
        rows.collect()
    }

    /// Newest `limit` already-handled messages of a channel (read user messages plus the
    /// bot's own from `bot_messages`), oldest first. Bot messages get author_id 0 and
    /// `BOT_AUTHOR`. Only messages at or after `since_ms`. Both `created_at` columns are unix ms.
    pub fn context(&self, channel: u64, limit: usize, since_ms: i64) -> rusqlite::Result<Vec<Msg>> {
        let mut st = self.conn.prepare(&format!(
            "SELECT * FROM (
               SELECT {MSG_COLS} FROM messages WHERE channel_id = ?1 AND read = 1 AND created_at >= ?4
               UNION ALL
               SELECT id, channel_id, 0, ?3, content, NULL, created_at, 0 FROM bot_messages WHERE channel_id = ?1 AND created_at >= ?4
               ORDER BY created_at DESC, id DESC LIMIT ?2)
             ORDER BY created_at, id"
        ))?;
        let rows = st.query_map(params![channel as i64, limit as i64, BOT_AUTHOR, since_ms], msg_from_row)?;
        rows.collect()
    }

    /// Unread messages plus unseen pending reactions.
    pub fn unread_count(&self, channel: Option<u64>) -> rusqlite::Result<usize> {
        self.conn.query_row(
            "SELECT (SELECT COUNT(*) FROM messages WHERE read = 0 AND (?1 IS NULL OR channel_id = ?1))
                  + (SELECT COUNT(*) FROM pending_reactions WHERE seen = 0 AND (?1 IS NULL OR channel_id = ?1))",
            params![channel.map(|c| c as i64)],
            |r| r.get::<_, i64>(0).map(|n| n as usize),
        )
    }

    pub fn mark_read(&self, ids: &[u64]) -> rusqlite::Result<()> {
        let mut st = self.conn.prepare("UPDATE messages SET read = 1 WHERE id = ?1")?;
        for id in ids {
            st.execute(params![*id as i64])?;
        }
        Ok(())
    }

    pub fn add_reaction(&self, message_id: u64, emoji: &str, user_id: u64) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO reactions (message_id, emoji, user_id) VALUES (?1, ?2, ?3)",
            params![message_id as i64, emoji, user_id as i64],
        )?;
        Ok(())
    }

    /// Stores a reaction; a non-ack reaction on a bot message also becomes pending.
    /// Returns the bot message's channel when newly pending (the caller wakes it).
    pub fn record_reaction(&self, message_id: u64, emoji: &str, user_id: u64, user: &str) -> rusqlite::Result<Option<u64>> {
        self.add_reaction(message_id, emoji, user_id)?;
        if is_ack_emoji(emoji) {
            return Ok(None);
        }
        let n = self.conn.execute(
            "INSERT OR IGNORE INTO pending_reactions (message_id, channel_id, emoji, user_id, user)
             SELECT id, channel_id, ?2, ?3, ?4 FROM bot_messages WHERE id = ?1",
            params![message_id as i64, emoji, user_id as i64, user],
        )?;
        if n == 0 {
            return Ok(None);
        }
        self.bot_message_channel(message_id)
    }

    pub fn add_thread(&self, id: u64, parent_id: u64, created_at: i64) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO threads (id, parent_id, created_at) VALUES (?1, ?2, ?3)",
            params![id as i64, parent_id as i64, created_at],
        )?;
        Ok(())
    }

    /// The channel a thread kiki created hangs off; None for any other id.
    pub fn thread_parent(&self, id: u64) -> rusqlite::Result<Option<u64>> {
        self.conn
            .query_row("SELECT parent_id FROM threads WHERE id = ?1", params![id as i64], |r| r.get::<_, i64>(0))
            .optional()
            .map(|p| p.map(|p| p as u64))
    }

    /// Names a thread's job and marks it waiting to run; a running one stays running.
    pub fn queue_thread(&self, id: u64, title: Option<&str>) -> rusqlite::Result<()> {
        self.conn.execute(
            "UPDATE threads SET state = CASE WHEN state = 'working' THEN state ELSE 'queued' END, title = COALESCE(?2, title) WHERE id = ?1",
            params![id as i64, title],
        )?;
        Ok(())
    }

    /// `None` keeps what the thread has.
    pub fn set_thread_llm(&self, id: u64, model: Option<&str>, effort: Option<&str>) -> rusqlite::Result<()> {
        self.conn.execute(
            "UPDATE threads SET model = COALESCE(?2, model), effort = COALESCE(?3, effort) WHERE id = ?1",
            params![id as i64, model, effort],
        )?;
        Ok(())
    }

    /// An empty report keeps the earlier one.
    pub fn set_thread_state(&self, id: u64, state: &str, report: &str) -> rusqlite::Result<()> {
        self.conn.execute(
            "UPDATE threads SET state = ?2, report = CASE WHEN ?3 = '' THEN report ELSE ?3 END WHERE id = ?1",
            params![id as i64, state, report],
        )?;
        Ok(())
    }

    pub fn thread(&self, id: u64) -> rusqlite::Result<Option<ThreadRow>> {
        Ok(self.select_threads("id = ?1", id, 1)?.pop())
    }

    /// The threads of `parent`, newest first.
    pub fn threads_of(&self, parent: u64, limit: usize) -> rusqlite::Result<Vec<ThreadRow>> {
        self.select_threads("parent_id = ?1", parent, limit)
    }

    fn select_threads(&self, filter: &str, id: u64, limit: usize) -> rusqlite::Result<Vec<ThreadRow>> {
        let mut q = self.conn.prepare(&format!(
            "SELECT id, parent_id, COALESCE(title, ''), COALESCE(state, ''), COALESCE(report, ''), COALESCE(model, ''), COALESCE(effort, '') FROM threads
             WHERE {filter} ORDER BY created_at DESC, id DESC LIMIT {limit}"
        ))?;
        let rows = q.query_map(params![id as i64], |r| {
            Ok(ThreadRow { id: r.get::<_, i64>(0)? as u64, parent: r.get::<_, i64>(1)? as u64, title: r.get(2)?, state: r.get(3)?, report: r.get(4)?, model: r.get(5)?, effort: r.get(6)? })
        })?;
        rows.collect()
    }

    /// Jobs that were waiting or running when the process stopped: nothing will finish them.
    pub fn fail_unfinished_threads(&self) -> rusqlite::Result<usize> {
        self.conn.execute("UPDATE threads SET state = 'failed' WHERE state IN ('queued', 'working')", [])
    }

    /// What the bot posted in `channel` at or after `since`, oldest first, as one text.
    pub fn posted_since(&self, channel: u64, since: i64) -> rusqlite::Result<String> {
        let mut q = self.conn.prepare("SELECT content FROM bot_messages WHERE channel_id = ?1 AND created_at >= ?2 ORDER BY id")?;
        let rows = q.query_map(params![channel as i64, since], |r| r.get::<_, String>(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?.join("\n"))
    }

    /// `ch` itself, or its parent when it is a kiki thread: where guild and bot name are looked up.
    pub fn root_channel(&self, ch: u64) -> rusqlite::Result<u64> {
        Ok(self.thread_parent(ch)?.unwrap_or(ch))
    }

    /// `ch` is an allowlisted channel or a thread kiki created in one.
    pub fn is_allowed(&self, allowed: &[u64], ch: u64) -> bool {
        allowed.contains(&ch) || self.thread_parent(ch).ok().flatten().is_some_and(|p| allowed.contains(&p))
    }

    pub fn bot_message_channel(&self, id: u64) -> rusqlite::Result<Option<u64>> {
        self.conn
            .query_row("SELECT channel_id FROM bot_messages WHERE id = ?1", params![id as i64], |r| r.get::<_, i64>(0))
            .optional()
            .map(|c| c.map(|c| c as u64))
    }

    pub fn edit_bot_message(&self, id: u64, content: &str) -> rusqlite::Result<()> {
        self.conn.execute("UPDATE bot_messages SET content = ?2 WHERE id = ?1", params![id as i64, content])?;
        Ok(())
    }

    pub fn delete_bot_message(&self, id: u64) -> rusqlite::Result<()> {
        self.conn.execute("DELETE FROM bot_messages WHERE id = ?1", params![id as i64])?;
        Ok(())
    }

    #[cfg(test)]
    pub fn pending_reaction_count(&self, channel: u64) -> rusqlite::Result<usize> {
        self.conn.query_row(
            "SELECT COUNT(*) FROM pending_reactions WHERE seen = 0 AND channel_id = ?1",
            params![channel as i64],
            |r| r.get::<_, i64>(0).map(|n| n as usize),
        )
    }

    /// Unseen pending reactions of a channel, oldest first; marks them seen.
    pub fn take_pending_reactions(&self, channel: u64) -> rusqlite::Result<Vec<PendingReaction>> {
        let mut st = self.conn.prepare(
            "SELECT p.user, p.emoji, p.message_id, b.content FROM pending_reactions p
             JOIN bot_messages b ON b.id = p.message_id
             WHERE p.seen = 0 AND p.channel_id = ?1 ORDER BY p.rowid",
        )?;
        let rows = st.query_map(params![channel as i64], |r| {
            Ok(PendingReaction {
                user: r.get(0)?,
                emoji: r.get(1)?,
                message_id: r.get::<_, i64>(2)? as u64,
                content: r.get(3)?,
            })
        })?;
        let out = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        self.conn.execute("UPDATE pending_reactions SET seen = 1 WHERE seen = 0 AND channel_id = ?1", params![channel as i64])?;
        Ok(out)
    }

    /// (emoji, count) for one message, in first-seen order.
    pub fn reactions(&self, message_id: u64) -> rusqlite::Result<Vec<(String, u32)>> {
        let mut st = self.conn.prepare(
            "SELECT emoji, COUNT(*) FROM reactions WHERE message_id = ?1 GROUP BY emoji ORDER BY MIN(rowid)",
        )?;
        let rows = st.query_map(params![message_id as i64], |r| Ok((r.get(0)?, r.get(1)?)))?;
        rows.collect()
    }

    pub fn record_bot_message(&self, id: u64, channel_id: u64, content: &str, created_at: i64) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO bot_messages (id, channel_id, content, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![id as i64, channel_id as i64, content, created_at],
        )?;
        Ok(())
    }

    /// Most recent bot messages, oldest first: (id, channel_id, content). Without what was said in calls:
    /// nobody can react to it, and `notes` are about writing.
    pub fn recent_bot_messages(&self, limit: usize) -> rusqlite::Result<Vec<(u64, u64, String)>> {
        let mut st = self.conn.prepare(
            "SELECT id, channel_id, content FROM
               (SELECT * FROM bot_messages WHERE content NOT LIKE ?2 || '%' ORDER BY created_at DESC, id DESC LIMIT ?1)
             ORDER BY created_at, id",
        )?;
        let rows = st.query_map(params![limit as i64, SPOKEN], |r| {
            Ok((r.get::<_, i64>(0)? as u64, r.get::<_, i64>(1)? as u64, r.get(2)?))
        })?;
        rows.collect()
    }

    /// Counts what `recent_bot_messages` returns.
    pub fn bot_messages_since(&self, since_ms: i64) -> rusqlite::Result<usize> {
        self.conn.query_row(
            "SELECT COUNT(*) FROM bot_messages WHERE created_at > ?1 AND content NOT LIKE ?2 || '%'",
            params![since_ms, SPOKEN],
            |r| r.get::<_, i64>(0).map(|n| n as usize),
        )
    }

    pub fn replies_to(&self, message_id: u64) -> rusqlite::Result<Vec<Msg>> {
        let mut st = self
            .conn
            .prepare(&format!("SELECT {MSG_COLS} FROM messages WHERE reply_to = ?1 ORDER BY created_at, id"))?;
        let rows = st.query_map(params![message_id as i64], msg_from_row)?;
        rows.collect()
    }

    pub fn get_kv(&self, key: &str) -> rusqlite::Result<Option<String>> {
        self.conn
            .query_row("SELECT value FROM kv WHERE key = ?1", params![key], |r| r.get(0))
            .optional()
    }

    pub fn set_kv(&self, key: &str, value: &str) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT INTO kv (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn add_schedule(
        &self,
        channel: u64,
        prompt: &str,
        next_at: i64,
        repeat: &str,
        created_by: &str,
        created_at: i64,
    ) -> rusqlite::Result<i64> {
        self.conn.execute(
            "INSERT INTO schedules (channel_id, prompt, next_at, repeat, created_by, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![channel as i64, prompt, next_at, repeat, created_by, created_at],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// A channel's schedules, soonest first.
    pub fn list_schedules(&self, channel: u64) -> rusqlite::Result<Vec<Schedule>> {
        let mut st = self
            .conn
            .prepare(&format!("SELECT {SCHEDULE_COLS} FROM schedules WHERE channel_id = ?1 ORDER BY next_at, id"))?;
        let rows = st.query_map(params![channel as i64], schedule_from_row)?;
        rows.collect()
    }

    /// Deletes schedule `id` only if it belongs to `channel`; returns whether it did.
    pub fn cancel_schedule(&self, id: i64, channel: u64) -> rusqlite::Result<bool> {
        let n = self.conn.execute("DELETE FROM schedules WHERE id = ?1 AND channel_id = ?2", params![id, channel as i64])?;
        Ok(n > 0)
    }

    /// Inserts a memory in channel scope (`channel` set) or server scope (`guild` set).
    pub fn add_memory(
        &self,
        channel: Option<u64>,
        guild: Option<u64>,
        content: &str,
        expires_at: Option<i64>,
        created_by: &str,
        now_ms: i64,
    ) -> rusqlite::Result<i64> {
        self.conn.execute(
            "INSERT INTO memories (channel_id, guild_id, content, expires_at, created_by, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)",
            params![channel.map(|c| c as i64), guild.map(|g| g as i64), content, expires_at, created_by, now_ms],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Unexpired memories visible from `channel` (its own plus its guild's), newest first.
    pub fn visible_memories(&self, channel: u64, guild: Option<u64>, now_ms: i64) -> rusqlite::Result<Vec<Memory>> {
        let mut st = self
            .conn
            .prepare(&format!("SELECT {MEMORY_COLS} FROM memories WHERE {MEMORY_VISIBLE} ORDER BY id DESC"))?;
        let rows = st.query_map(params![channel as i64, guild.map(|g| g as i64), now_ms], memory_from_row)?;
        rows.collect()
    }

    pub fn memory_count(&self, channel: u64, guild: Option<u64>, now_ms: i64) -> rusqlite::Result<usize> {
        self.conn.query_row(
            &format!("SELECT COUNT(*) FROM memories WHERE {MEMORY_VISIBLE}"),
            params![channel as i64, guild.map(|g| g as i64), now_ms],
            |r| r.get::<_, i64>(0).map(|n| n as usize),
        )
    }

    /// Number of memories stored in exactly this scope (for the per-scope cap).
    pub fn scope_memory_count(&self, channel: Option<u64>, guild: Option<u64>) -> rusqlite::Result<usize> {
        self.conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE channel_id IS ?1 AND guild_id IS ?2",
            params![channel.map(|c| c as i64), guild.map(|g| g as i64)],
            |r| r.get::<_, i64>(0).map(|n| n as usize),
        )
    }

    /// Edits a memory visible from `channel` in place. `expires_at`: `None` keeps it,
    /// `Some(None)` clears it. Returns false when there is no such visible memory.
    pub fn update_memory(
        &self,
        id: i64,
        channel: u64,
        guild: Option<u64>,
        content: Option<&str>,
        expires_at: Option<Option<i64>>,
        now_ms: i64,
    ) -> rusqlite::Result<bool> {
        let n = self.conn.execute(
            &format!(
                "UPDATE memories SET content = COALESCE(?5, content),
                     expires_at = CASE WHEN ?6 THEN ?7 ELSE expires_at END, updated_at = ?3
                 WHERE id = ?4 AND {MEMORY_VISIBLE}"
            ),
            params![channel as i64, guild.map(|g| g as i64), now_ms, id, content, expires_at.is_some(), expires_at.flatten()],
        )?;
        Ok(n > 0)
    }

    /// Deletes a memory visible from `channel`; returns whether it existed.
    pub fn delete_memory(&self, id: i64, channel: u64, guild: Option<u64>, now_ms: i64) -> rusqlite::Result<bool> {
        let n = self.conn.execute(
            &format!("DELETE FROM memories WHERE id = ?4 AND {MEMORY_VISIBLE}"),
            params![channel as i64, guild.map(|g| g as i64), now_ms, id],
        )?;
        Ok(n > 0)
    }

    pub fn purge_expired(&self, now_ms: i64) -> rusqlite::Result<usize> {
        self.conn.execute("DELETE FROM memories WHERE expires_at <= ?1", params![now_ms])
    }

    /// Schedules with `next_at <= now_ms`, oldest first.
    pub fn due_schedules(&self, now_ms: i64) -> rusqlite::Result<Vec<Schedule>> {
        let mut st =
            self.conn.prepare(&format!("SELECT {SCHEDULE_COLS} FROM schedules WHERE next_at <= ?1 ORDER BY next_at, id"))?;
        let rows = st.query_map(params![now_ms], schedule_from_row)?;
        rows.collect()
    }

    pub fn next_schedule_at(&self) -> rusqlite::Result<Option<i64>> {
        self.conn.query_row("SELECT MIN(next_at) FROM schedules", [], |r| r.get(0))
    }

    /// After firing: a one-shot is deleted; a recurring one moves to its first slot after
    /// `now_ms` (missed slots are skipped, not caught up). Fixed UTC offset, so whole-day
    /// steps keep the wall-clock time.
    pub fn advance_schedule(&self, id: i64, now_ms: i64) -> rusqlite::Result<()> {
        let row: Option<(i64, String)> = self
            .conn
            .query_row("SELECT next_at, repeat FROM schedules WHERE id = ?1", params![id], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        let Some((next_at, repeat)) = row else { return Ok(()) };
        let step = match repeat.as_str() {
            "daily" => DAY_MS,
            "weekly" => 7 * DAY_MS,
            _ => {
                self.conn.execute("DELETE FROM schedules WHERE id = ?1", params![id])?;
                return Ok(());
            }
        };
        let next = next_at + step * ((now_ms - next_at).max(0) / step + 1);
        self.conn.execute("UPDATE schedules SET next_at = ?2 WHERE id = ?1", params![id, next])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(id: u64, author_id: u64, at_s: i64, content: &str) -> Msg {
        Msg {
            id,
            channel_id: 10,
            author_id,
            author: format!("user{author_id}"),
            content: content.into(),
            reply_to: None,
            created_at: at_s * 1000,
            mentions_me: false,
        }
    }

    #[test]
    fn insert_unread_and_mark_read() {
        let s = Store::open(":memory:").unwrap();
        s.insert_message(&msg(1, 7, 0, "a")).unwrap();
        s.insert_message(&msg(2, 7, 1, "b")).unwrap();
        let mut other = msg(3, 8, 2, "c");
        other.channel_id = 11;
        other.reply_to = Some(1);
        other.mentions_me = true;
        s.insert_message(&other).unwrap();
        // duplicate gateway delivery is ignored
        s.insert_message(&msg(1, 7, 0, "a")).unwrap();

        assert_eq!(s.unread_count(None).unwrap(), 3);
        assert_eq!(s.unread_count(Some(10)).unwrap(), 2);
        let all = s.unread(None, 50).unwrap();
        assert_eq!(all.iter().map(|m| m.id).collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(all[2], other);

        // limit takes the oldest first
        let first = s.unread(Some(10), 1).unwrap();
        assert_eq!(first[0].id, 1);

        s.mark_read(&[1, 3]).unwrap();
        assert_eq!(s.unread_count(None).unwrap(), 1);
        assert_eq!(s.unread(None, 50).unwrap()[0].id, 2);
    }

    #[test]
    fn reactions_are_counted_per_emoji() {
        let s = Store::open(":memory:").unwrap();
        s.add_reaction(1, "🎉", 7).unwrap();
        s.add_reaction(1, "🎉", 8).unwrap();
        s.add_reaction(1, "🎉", 8).unwrap(); // duplicate event
        s.add_reaction(1, "👍", 7).unwrap();
        assert_eq!(
            s.reactions(1).unwrap(),
            vec![("🎉".to_string(), 2), ("👍".to_string(), 1)]
        );
        assert!(s.reactions(2).unwrap().is_empty());
    }

    #[test]
    fn recent_returns_newest_n_oldest_first_regardless_of_read_state() {
        let s = Store::open(":memory:").unwrap();
        for (id, at) in [(1, 0), (2, 1), (3, 2), (4, 3)] {
            s.insert_message(&msg(id, 7, at, "x")).unwrap();
        }
        s.insert_message(&Msg { channel_id: 11, ..msg(5, 7, 4, "y") }).unwrap();
        s.mark_read(&[1, 2, 3]).unwrap();
        let ids: Vec<u64> = s.recent(10, 3).unwrap().iter().map(|m| m.id).collect();
        assert_eq!(ids, vec![2, 3, 4]);
        assert_eq!(s.unread_count(Some(10)).unwrap(), 1, "recent does not mark read");
    }

    #[test]
    fn context_merges_read_messages_and_bot_replies_before_unread() {
        let s = Store::open(":memory:").unwrap();
        s.insert_message(&msg(1, 7, 0, "q1")).unwrap();
        s.record_bot_message(500, 10, "a1", 1_000).unwrap();
        s.insert_message(&msg(2, 7, 2, "q2")).unwrap();
        s.record_bot_message(501, 10, "a2", 3_000).unwrap();
        s.record_bot_message(502, 11, "other channel", 3_500).unwrap();
        s.insert_message(&msg(3, 7, 4, "unread follow-up")).unwrap();
        s.mark_read(&[1, 2]).unwrap();

        let ctx = s.context(10, 10, 0).unwrap();
        let got: Vec<(&str, &str)> = ctx.iter().map(|m| (m.author.as_str(), m.content.as_str())).collect();
        assert_eq!(got, [("user7", "q1"), (BOT_AUTHOR, "a1"), ("user7", "q2"), (BOT_AUTHOR, "a2")]);
        assert_eq!(ctx[1].author_id, 0);

        // newest N, still oldest first
        let ids: Vec<u64> = s.context(10, 2, 0).unwrap().iter().map(|m| m.id).collect();
        assert_eq!(ids, [2, 501]);
        // and only from since_ms on (msg 2 is at 2_000 ms, a1 at 1_000)
        let ids: Vec<u64> = s.context(10, 10, 2_000).unwrap().iter().map(|m| m.id).collect();
        assert_eq!(ids, [2, 501]);
        assert_eq!(s.unread_count(Some(10)).unwrap(), 1, "context does not mark read");
    }

    #[test]
    fn kv_roundtrip() {
        let s = Store::open(":memory:").unwrap();
        assert_eq!(s.get_kv("notes").unwrap(), None);
        s.set_kv("notes", "be brief").unwrap();
        s.set_kv("notes", "be briefer").unwrap();
        assert_eq!(s.get_kv("notes").unwrap().as_deref(), Some("be briefer"));
    }

    #[test]
    fn same_author_within_60s_is_one_block() {
        let blocks = group_bursts(vec![
            msg(1, 7, 0, "how do I"),
            msg(2, 7, 20, "read a file"),
            msg(3, 7, 80, "in rust?"),
        ]);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].author_id, 7);
        assert_eq!(blocks[0].messages.iter().map(|m| m.id).collect::<Vec<_>>(), vec![1, 2, 3]);
    }

    #[test]
    fn other_author_or_long_gap_splits_blocks() {
        let blocks = group_bursts(vec![
            msg(1, 7, 0, "a"),
            msg(2, 8, 5, "b"),
            msg(3, 7, 10, "c"),
            msg(4, 7, 71, "d"),
        ]);
        let ids: Vec<Vec<u64>> = blocks
            .iter()
            .map(|b| b.messages.iter().map(|m| m.id).collect())
            .collect();
        assert_eq!(ids, vec![vec![1], vec![2], vec![3], vec![4]]);
    }

    #[test]
    fn different_channels_never_merge() {
        let mut b = msg(2, 7, 1, "b");
        b.channel_id = 11;
        let blocks = group_bursts(vec![msg(1, 7, 0, "a"), b]);
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn ack_emoji_on_bot_message_is_not_pending() {
        let s = Store::open(":memory:").unwrap();
        s.record_bot_message(500, 10, "done", 0).unwrap();
        for e in ["👍", "❤️", "❤", "✅", "🙏", "👌", "🎉", "😄", "😊", "👍🏽", "🙏🏻"] {
            assert_eq!(s.record_reaction(500, e, 7, "alice").unwrap(), None, "{e} must not wake");
        }
        assert_eq!(s.unread_count(Some(10)).unwrap(), 0);
        assert_eq!(s.reactions(500).unwrap()[0], ("👍".to_string(), 1), "still stored as a reaction");
    }

    #[test]
    fn question_on_bot_message_is_pending_and_counts_as_unread() {
        let s = Store::open(":memory:").unwrap();
        s.record_bot_message(500, 10, "`Arc<Mutex<T>>` で共有できます", 0).unwrap();
        assert_eq!(s.record_reaction(500, "❓", 7, "alice").unwrap(), Some(10));
        assert_eq!(s.record_reaction(500, "❓", 7, "alice").unwrap(), None, "duplicate event wakes nothing");
        assert_eq!(s.unread_count(Some(10)).unwrap(), 1, "tickable with zero unread messages");
        assert_eq!(s.unread_count(None).unwrap(), 1);
        assert_eq!(s.unread_count(Some(11)).unwrap(), 0);
        assert_eq!(s.pending_reaction_count(10).unwrap(), 1);

        let p = s.take_pending_reactions(10).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].user.as_str(), p[0].emoji.as_str(), p[0].message_id), ("alice", "❓", 500));
        assert_eq!(p[0].content, "`Arc<Mutex<T>>` で共有できます");
        assert!(s.take_pending_reactions(10).unwrap().is_empty(), "taken means seen");
        assert_eq!(s.unread_count(Some(10)).unwrap(), 0);
    }

    #[test]
    fn reaction_on_a_user_message_is_not_pending() {
        let s = Store::open(":memory:").unwrap();
        s.insert_message(&msg(1, 8, 0, "hi")).unwrap();
        s.mark_read(&[1]).unwrap();
        assert_eq!(s.record_reaction(1, "❓", 7, "alice").unwrap(), None);
        assert_eq!(s.unread_count(Some(10)).unwrap(), 0);
        assert_eq!(s.reactions(1).unwrap(), vec![("❓".to_string(), 1)]);
    }

    #[test]
    fn schedules_are_listed_and_cancelled_per_channel() {
        let s = Store::open(":memory:").unwrap();
        let a = s.add_schedule(10, "later", 5_000, "none", "alice", 0).unwrap();
        let b = s.add_schedule(10, "sooner", 2_000, "daily", "alice", 0).unwrap();
        let c = s.add_schedule(11, "elsewhere", 1_000, "none", "bob", 0).unwrap();
        let ids: Vec<i64> = s.list_schedules(10).unwrap().iter().map(|x| x.id).collect();
        assert_eq!(ids, [b, a]);
        assert_eq!(s.list_schedules(10).unwrap()[0].repeat, "daily");

        assert!(!s.cancel_schedule(c, 10).unwrap(), "another channel's schedule is refused");
        assert_eq!(s.list_schedules(11).unwrap().len(), 1);
        assert!(s.cancel_schedule(a, 10).unwrap());
        assert!(!s.cancel_schedule(a, 10).unwrap(), "already gone");
        assert_eq!(s.list_schedules(10).unwrap().len(), 1);
    }

    #[test]
    fn memories_are_visible_by_channel_or_guild_and_expire() {
        let s = Store::open(":memory:").unwrap();
        let a = s.add_memory(Some(10), None, "chan10", None, "alice", 0).unwrap();
        let g = s.add_memory(None, Some(1), "guild1", Some(5_000), "alice", 0).unwrap();
        let b = s.add_memory(Some(11), None, "chan11", None, "bob", 0).unwrap();
        let o = s.add_memory(None, Some(2), "guild2", None, "bob", 0).unwrap();
        let ids = |ch, gu, now| s.visible_memories(ch, gu, now).unwrap().iter().map(|m| m.id).collect::<Vec<_>>();
        assert_eq!(ids(10, Some(1), 0), [g, a], "own channel + own guild, newest first");
        assert_eq!(ids(11, Some(1), 0), [b, g]);
        assert_eq!(ids(10, None, 0), [a], "no guild known: channel scope only");
        assert_eq!(ids(12, Some(2), 0), [o]);
        assert_eq!(s.memory_count(10, Some(1), 0).unwrap(), 2);
        assert_eq!(ids(10, Some(1), 5_000), [a], "expires_at <= now is excluded");
        assert_eq!(s.scope_memory_count(Some(10), None).unwrap(), 1);
        assert_eq!(s.scope_memory_count(None, Some(1)).unwrap(), 1);
        assert_eq!(s.purge_expired(5_000).unwrap(), 1);
        assert_eq!(s.visible_memories(10, Some(1), 0).unwrap().len(), 1, "purged for good");
    }

    #[test]
    fn memory_update_keeps_id_and_delete_respects_visibility() {
        let s = Store::open(":memory:").unwrap();
        let id = s.add_memory(Some(10), None, "old", Some(9_000), "alice", 0).unwrap();
        assert!(!s.update_memory(id, 11, None, Some("x"), None, 1).unwrap(), "other channel");
        assert!(s.update_memory(id, 10, None, Some("new"), None, 1).unwrap());
        let m = &s.visible_memories(10, None, 1).unwrap()[0];
        assert_eq!((m.id, m.content.as_str(), m.expires_at), (id, "new", Some(9_000)), "expiry kept");
        assert!(s.update_memory(id, 10, None, None, Some(None), 2).unwrap());
        let m = &s.visible_memories(10, None, 2).unwrap()[0];
        assert_eq!((m.content.as_str(), m.expires_at), ("new", None), "expiry cleared, content kept");
        assert!(!s.delete_memory(id, 11, Some(1), 3).unwrap());
        assert!(s.delete_memory(id, 10, None, 3).unwrap());
        assert!(!s.delete_memory(id, 10, None, 3).unwrap());
    }

    #[test]
    fn due_schedules_and_next_schedule_at() {
        let s = Store::open(":memory:").unwrap();
        assert_eq!(s.next_schedule_at().unwrap(), None);
        s.add_schedule(10, "a", 3_000, "none", "x", 0).unwrap();
        s.add_schedule(11, "b", 1_000, "none", "x", 0).unwrap();
        s.add_schedule(10, "c", 9_000, "none", "x", 0).unwrap();
        assert_eq!(s.next_schedule_at().unwrap(), Some(1_000));
        let due: Vec<String> = s.due_schedules(3_000).unwrap().into_iter().map(|x| x.prompt).collect();
        assert_eq!(due, ["b", "a"]);
        assert!(s.due_schedules(999).unwrap().is_empty());
    }

    #[test]
    fn advance_deletes_one_shots_and_moves_recurring_to_the_next_future_slot() {
        let s = Store::open(":memory:").unwrap();
        let once = s.add_schedule(10, "once", 1_000, "none", "x", 0).unwrap();
        s.advance_schedule(once, 1_000).unwrap();
        assert!(s.list_schedules(10).unwrap().is_empty());

        // weekly, due at t0; the process was down for 3 weeks and a bit
        let t0 = 10 * DAY_MS + 3_600_000;
        let w = s.add_schedule(10, "weekly", t0, "weekly", "x", 0).unwrap();
        s.advance_schedule(w, t0 + 21 * DAY_MS + 5_000).unwrap();
        assert_eq!(s.list_schedules(10).unwrap()[0].next_at, t0 + 28 * DAY_MS, "same wall time, no catch-up");
        // fired on time: exactly one step
        s.advance_schedule(w, t0 + 28 * DAY_MS).unwrap();
        assert_eq!(s.list_schedules(10).unwrap()[0].next_at, t0 + 35 * DAY_MS);

        let d = s.add_schedule(11, "daily", t0, "daily", "x", 0).unwrap();
        s.advance_schedule(d, t0 + 30_000).unwrap();
        assert_eq!(s.list_schedules(11).unwrap()[0].next_at, t0 + DAY_MS);
        s.advance_schedule(999, 0).unwrap(); // missing id is a no-op
    }

    #[test]
    fn opens_a_db_with_the_old_schema() {
        let path = std::env::temp_dir().join(format!("kiki-old-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        {
            let c = Connection::open(&path).unwrap();
            c.execute_batch(
                "CREATE TABLE messages (id INTEGER PRIMARY KEY, channel_id INTEGER NOT NULL, author_id INTEGER NOT NULL,
                   author TEXT NOT NULL, content TEXT NOT NULL, reply_to INTEGER, created_at INTEGER NOT NULL,
                   mentions_me INTEGER NOT NULL DEFAULT 0, read INTEGER NOT NULL DEFAULT 0);
                 CREATE TABLE reactions (message_id INTEGER NOT NULL, emoji TEXT NOT NULL, user_id INTEGER NOT NULL,
                   PRIMARY KEY (message_id, emoji, user_id));
                 CREATE TABLE bot_messages (id INTEGER PRIMARY KEY, channel_id INTEGER NOT NULL, content TEXT NOT NULL,
                   created_at INTEGER NOT NULL);
                 CREATE TABLE kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 INSERT INTO bot_messages VALUES (500, 10, 'old reply', 0);
                 INSERT INTO reactions VALUES (500, '❓', 7);",
            )
            .unwrap();
        }
        let s = Store::open(path.to_str().unwrap()).unwrap();
        assert_eq!(s.unread_count(Some(10)).unwrap(), 0, "old reactions are not replayed");
        assert_eq!(s.record_reaction(500, "🤔", 7, "alice").unwrap(), Some(10));
        assert_eq!(s.unread_count(Some(10)).unwrap(), 1);
        drop(s);
        std::fs::remove_file(&path).unwrap();
    }
}
