//! Splitting outgoing text into Discord-sized chunks without breaking code fences.

const CLOSE: &str = "\n```";

/// Splits `text` into chunks of at most `max` chars. A ``` fence open at a chunk
/// boundary is closed there and reopened (with its language tag) in the next chunk;
/// a fence left open at the end is closed.
pub fn split_message(text: &str, max: usize) -> Vec<String> {
    let len = |s: &str| s.chars().count();
    let mut chunks = Vec::new();
    if text.is_empty() {
        return chunks;
    }
    let mut cur = String::new();
    let mut fence: Option<String> = None;

    for line in text.split('\n') {
        let is_fence = line.trim_start().starts_with("```");
        let overhead = match &fence {
            Some(f) => len(CLOSE) + len(f) + 1,
            None if is_fence => len(CLOSE),
            None => 0,
        };
        let piece_max = max.saturating_sub(overhead).max(1);
        let chars: Vec<char> = line.chars().collect();
        let pieces: Vec<String> = if chars.is_empty() {
            vec![String::new()]
        } else {
            chars.chunks(piece_max).map(|c| c.iter().collect()).collect()
        };
        let open_after = if is_fence { fence.is_none() } else { fence.is_some() };

        for (i, piece) in pieces.iter().enumerate() {
            let sep = if i == 0 && !cur.is_empty() { "\n" } else { "" };
            let reserve = if open_after { len(CLOSE) } else { 0 };
            if !cur.is_empty() && len(&cur) + len(sep) + len(piece) + reserve > max {
                if let Some(f) = &fence {
                    cur.push_str(CLOSE);
                    chunks.push(std::mem::replace(&mut cur, f.clone()));
                } else {
                    chunks.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push('\n');
                }
            } else {
                cur.push_str(sep);
            }
            cur.push_str(piece);
        }
        if is_fence {
            fence = if fence.is_some() { None } else { Some(line.trim_start().to_string()) };
        }
    }
    if fence.is_some() {
        cur.push_str(CLOSE);
    }
    chunks.push(cur);
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clen(s: &str) -> usize {
        s.chars().count()
    }

    #[test]
    fn short_message_is_one_chunk() {
        assert_eq!(split_message("hello", 2000), vec!["hello".to_string()]);
    }

    #[test]
    fn empty_message_has_no_chunks() {
        assert!(split_message("", 2000).is_empty());
    }

    #[test]
    fn long_text_splits_at_limit_and_keeps_content() {
        let text = (0..300)
            .map(|i| format!("line {i} lorem ipsum"))
            .collect::<Vec<_>>()
            .join("\n");
        let chunks = split_message(&text, 2000);
        assert!(chunks.len() >= 3);
        assert!(chunks.iter().all(|c| clen(c) <= 2000));
        assert_eq!(chunks.join("\n"), text);
    }

    #[test]
    fn fence_is_closed_and_reopened_across_chunks() {
        let body = (0..400)
            .map(|i| format!("let x{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n");
        let text = format!("Here:\n```rust\n{body}\n```\nbye");
        let chunks = split_message(&text, 2000);
        assert!(chunks.len() >= 3);
        for (i, c) in chunks.iter().enumerate() {
            assert!(clen(c) <= 2000, "chunk {i} too long");
            assert_eq!(c.matches("```").count() % 2, 0, "chunk {i} has an open fence");
            if i > 0 && i < chunks.len() - 1 {
                assert!(c.starts_with("```rust\n"), "chunk {i} does not reopen the fence");
            }
        }
        assert!(chunks.last().unwrap().ends_with("```\nbye"));
    }

    #[test]
    fn multibyte_text_without_newlines_is_split_on_char_boundaries() {
        let text = "あ".repeat(4500);
        let chunks = split_message(&text, 2000);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| clen(c) <= 2000));
        assert_eq!(chunks.concat(), text);
    }

    #[test]
    fn plain_long_line_uses_the_full_limit() {
        let chunks = split_message(&"x".repeat(2500), 2000);
        assert_eq!(chunks.iter().map(|c| c.len()).collect::<Vec<_>>(), vec![2000, 500]);
    }

    #[test]
    fn unclosed_fence_is_closed() {
        assert_eq!(split_message("```py\nprint(1)", 2000), vec!["```py\nprint(1)\n```".to_string()]);
    }
}
