//! What Discord cannot show (tables, drawings) becomes a PNG; documents become a PDF.

pub mod pdf;

use std::sync::OnceLock;

use anyhow::{anyhow, bail, Result};
use resvg::{tiny_skia, usvg};

const SVG_BYTES: usize = 100 << 10;
/// Longest side of an image, in pixels.
const MAX_SIDE: f32 = 4096.0;
/// Font size of a table; the table font (IPA Gothic) is 0.5 em wide for ASCII and 1 em otherwise.
const EM: f32 = 16.0;
const LINE: f32 = 24.0;
const PAD: f32 = 10.0;
/// A cell wider than this many half-width characters wraps.
const WRAP: usize = 40;

/// Font files from KIKI_FONTS (`:`-separated; the first is the default family), or system fonts.
pub(crate) fn font_db() -> usvg::fontdb::Database {
    let mut db = usvg::fontdb::Database::new();
    match std::env::var("KIKI_FONTS").ok().or_else(|| option_env!("KIKI_FONTS").map(String::from)) {
        Some(list) => {
            for path in list.split(':') {
                if let Err(e) = db.load_font_file(path) {
                    tracing::warn!(path, error = %e, "font not loaded");
                }
            }
        }
        None => db.load_system_fonts(),
    }
    db
}

fn fonts() -> &'static usvg::FontdbResolver {
    static FONTS: OnceLock<usvg::FontdbResolver> = OnceLock::new();
    FONTS.get_or_init(|| {
        let mut db = font_db();
        let first = db.faces().next().and_then(|f| f.families.first().map(|f| f.0.clone()));
        if let Some(name) = first {
            // whatever family a drawing asks for, text comes out
            db.set_serif_family(name.clone());
            db.set_sans_serif_family(name.clone());
            db.set_monospace_family(name);
        }
        usvg::FontdbResolver::new(move || db)
    })
}

/// Renders SVG to PNG, on white where the drawing has no background.
pub fn png(svg: &str) -> Result<Vec<u8>> {
    if svg.len() > SVG_BYTES {
        bail!("svg is too large (max {} KiB)", SVG_BYTES >> 10);
    }
    let mut resolvers = usvg::Resolvers { font: fonts(), ..Default::default() };
    // the SVG comes from the model: it must not read host files through <image href>
    resolvers.image_href.resolve_string = Box::new(|_, _, _| None);
    let tree = usvg::Tree::from_str(svg, &usvg::Options::default(), &resolvers).map_err(|e| anyhow!("invalid svg: {e}"))?;
    let size = tree.size();
    let scale = (MAX_SIDE / size.width().max(size.height())).min(2.0);
    let mut map = tiny_skia::Pixmap::new((size.width() * scale).ceil() as u32, (size.height() * scale).ceil() as u32)
        .ok_or_else(|| anyhow!("svg has no size"))?;
    map.fill(tiny_skia::Color::WHITE);
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut map.as_mut());
    Ok(map.encode_png()?)
}

#[derive(Debug, PartialEq)]
pub struct Table {
    /// header first; every row has the header's length
    pub rows: Vec<Vec<String>>,
    /// `start`, `middle` or `end` per column
    pub align: Vec<&'static str>,
    pub markdown: String,
}

fn cells(line: &str) -> Vec<String> {
    let line = line.trim().replace("\\|", "\u{0}");
    let line = line.strip_prefix('|').unwrap_or(&line);
    let line = line.strip_suffix('|').unwrap_or(line);
    line.split('|').map(|c| c.trim().replace('\u{0}', "|")).collect()
}

fn alignment(line: &str) -> Option<Vec<&'static str>> {
    if !line.contains('|') {
        return None;
    }
    cells(line)
        .iter()
        .map(|c| {
            let dashes = c.trim_start_matches(':').trim_end_matches(':');
            (!dashes.is_empty() && dashes.chars().all(|c| c == '-')).then(|| match (c.starts_with(':'), c.ends_with(':')) {
                (true, true) => "middle",
                (false, true) => "end",
                _ => "start",
            })
        })
        .collect()
}

/// Takes the Markdown tables outside code fences out of `text`, leaving `（表N）` in their place.
pub fn take_tables(text: &str) -> (String, Vec<Table>) {
    let lines: Vec<&str> = text.split('\n').collect();
    let (mut kept, mut tables, mut fenced, mut i) = (Vec::new(), Vec::new(), false, 0);
    while i < lines.len() {
        let line = lines[i];
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
        }
        let align = (!fenced && line.contains('|')).then(|| lines.get(i + 1).and_then(|l| alignment(l))).flatten();
        match align {
            Some(align) if align.len() == cells(line).len() => {
                let mut end = i + 2;
                while end < lines.len() && lines[end].contains('|') {
                    end += 1;
                }
                let rows = std::iter::once(&line)
                    .chain(&lines[i + 2..end])
                    .map(|l| {
                        let mut row = cells(l);
                        row.resize(align.len(), String::new());
                        row
                    })
                    .collect();
                tables.push(Table { rows, align, markdown: lines[i..end].join("\n") });
                kept.push(format!("（表{}）", tables.len()));
                i = end;
            }
            _ => {
                kept.push(line.to_string());
                i += 1;
            }
        }
    }
    (kept.join("\n"), tables)
}

fn width(s: &str) -> usize {
    s.chars().filter(|&c| c != '\u{fe0f}').map(|c| if c.is_ascii() { 1 } else if is_emoji(c) { 3 } else { 2 }).sum()
}

fn wrap(s: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for part in s.split("<br>") {
        let mut cur = String::new();
        for c in part.chars() {
            if !cur.is_empty() && width(&cur) + width(c.encode_utf8(&mut [0; 4])) > WRAP {
                // break at the last space, unless the line is Japanese without one
                let rest = cur.rfind(' ').map(|at| cur.split_off(at + 1)).unwrap_or_default();
                lines.push(std::mem::replace(&mut cur, rest));
            }
            cur.push(c);
        }
        lines.push(cur);
    }
    lines
}

/// Symbols the text font mostly lacks.
fn is_emoji(c: char) -> bool {
    matches!(c, '\u{2300}'..='\u{23ff}' | '\u{2600}'..='\u{27bf}' | '\u{2b00}'..='\u{2bff}' | '\u{1f000}'..)
}

/// Text content of a table line. Each emoji is its own span naming the emoji font: the
/// renderer's own fallback drops all but the first missing character of a line.
fn escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars().filter(|&c| !c.is_control() && c != '\u{fe0f}') {
        match c {
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            c if is_emoji(c) => out += &format!(r#"<tspan font-family="Noto Color Emoji">{c}</tspan>"#),
            c => out.push(c),
        }
    }
    out
}

/// The table as a dark drawing, matching Discord.
pub fn table_svg(t: &Table) -> String {
    // (wrapped lines, bold) per cell
    let rows: Vec<Vec<(Vec<String>, bool)>> = t
        .rows
        .iter()
        .enumerate()
        .map(|(r, row)| row.iter().map(|c| (wrap(&c.replace("**", "").replace('`', "")), r == 0 || c.starts_with("**"))).collect())
        .collect();
    let widths: Vec<f32> = (0..t.align.len())
        .map(|c| rows.iter().flat_map(|r| &r[c].0).map(|l| width(l)).max().unwrap_or(0) as f32 * EM / 2.0 + 2.0 * PAD)
        .collect();
    let total: f32 = widths.iter().sum();
    let (mut body, mut y) = (String::new(), 0.0);
    for (r, row) in rows.iter().enumerate() {
        let height = row.iter().map(|c| c.0.len()).max().unwrap_or(1) as f32 * LINE + PAD;
        let fill = if r == 0 { "#1e1f22" } else if r % 2 == 0 { "#2b2d31" } else { "#313338" };
        body += &format!(r##"<rect x="0" y="{y}" width="{total}" height="{height}" fill="{fill}"/>"##);
        let mut x = 0.0;
        for (c, (lines, bold)) in row.iter().enumerate() {
            let (align, w) = (t.align[c], widths[c]);
            let tx = x + match align {
                "middle" => w / 2.0,
                "end" => w - PAD,
                _ => PAD,
            };
            // the font has no bold face: thicken the strokes
            let stroke = if *bold { r##" stroke="#f2f3f5" stroke-width="0.6""## } else { "" };
            for (n, line) in lines.iter().enumerate() {
                let ty = y + PAD / 2.0 + n as f32 * LINE + 17.0;
                body += &format!(r##"<text x="{tx}" y="{ty}" text-anchor="{align}" fill="#dbdee1"{stroke}>{}</text>"##, escape(line));
            }
            body += &format!(r##"<rect x="{x}" y="{y}" width="{w}" height="{height}" fill="none" stroke="#4e5058"/>"##);
            x += w;
        }
        y += height;
    }
    format!(r##"<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="{y}" font-size="{EM}">{body}</svg>"##)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_leave_the_text_and_fenced_ones_stay() {
        let text = "前\n\n| 項目 | 価格 |\n|:---|---:|\n| 本体 | **¥1** |\n| a\\|b |\n\n後\n```\n|x|\n|-|\n```";
        let (rest, tables) = take_tables(text);
        assert_eq!(rest, "前\n\n（表1）\n\n後\n```\n|x|\n|-|\n```");
        assert_eq!(tables[0].rows, vec![vec!["項目", "価格"], vec!["本体", "**¥1**"], vec!["a|b", ""]]);
        assert_eq!(tables[0].align, ["start", "end"]);
        assert!(take_tables("a | b\n---\nc").1.is_empty());
    }

    #[test]
    fn renders_png_and_never_reads_host_files() {
        let (_, tables) = take_tables("|項目|<x>&|\n|-|-|\n|とても長い説明とても長い説明とても長い説明とても長い説明|✅|");
        assert!(png(&table_svg(&tables[0])).unwrap().starts_with(b"\x89PNG"));
        let svg = |body: &str| format!(r#"<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4">{body}</svg>"#);
        let file = std::env::temp_dir().join(format!("kiki-render-{}.svg", std::process::id()));
        std::fs::write(&file, svg(r#"<rect width="4" height="4" fill="red"/>"#)).unwrap();
        let linked = svg(&format!(r#"<image href="{}" width="4" height="4"/>"#, file.display()));
        assert_eq!(png(&linked).unwrap(), png(&svg("")).unwrap());
        std::fs::remove_file(file).unwrap();
        assert!(png("not svg").is_err());
    }
}
