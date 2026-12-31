//! Markdown documents become A4 PDF pages (light, for printing and sharing).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, bail, Result};
use krilla::color::rgb;
use krilla::geom::{PathBuilder, Point, Rect as KRect};
use krilla::metadata::Metadata;
use krilla::num::NormalizedF32;
use krilla::page::PageSettings;
use krilla::paint::{Fill, Stroke};
use krilla::text::{Font, TextDirection};
use krilla::Document;
use pulldown_cmark::{Alignment, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use resvg::usvg::fontdb;
use ttf_parser::Face;

const PAGE_W: f32 = 595.276;
const PAGE_H: f32 = 841.89;
const MARGIN_X: f32 = 56.7;
const MARGIN_TOP: f32 = 56.7;
const MARGIN_BOTTOM: f32 = 56.7;
const BODY: f32 = 10.5;
const LINE: f32 = 1.6;
const MAX_BYTES: usize = 100 << 10;
const MAX_PAGES: usize = 40;
/// Layout and drop recurse once per level; unbounded nesting overflows the stack and kills the process.
const MAX_DEPTH: usize = 50;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FontKind {
    Text,
    Emoji,
}

struct FontEntry {
    krilla: Font,
    data: Arc<Vec<u8>>,
    index: u32,
}

struct PdfFonts {
    text: FontEntry,
    emoji: Option<FontEntry>,
    ascent: f32,
    descent: f32,
    advances: Mutex<HashMap<(FontKind, char), Option<f32>>>,
}

fn entry_for(db: &fontdb::Database, id: fontdb::ID) -> Option<FontEntry> {
    db.with_face_data(id, |data, index| {
        let data = Arc::new(data.to_vec());
        let krilla = Font::new(data.clone().into(), index)?;
        Some(FontEntry { krilla, data, index })
    })?
}

impl PdfFonts {
    fn load() -> Result<Self> {
        let db = crate::render::font_db();
        let first = db.faces().next().ok_or_else(|| anyhow!("no fonts found"))?;
        let text = entry_for(&db, first.id).ok_or_else(|| anyhow!("could not load a font"))?;
        let emoji_id = db.faces().find(|f| f.families.iter().any(|(name, _)| name.to_ascii_lowercase().contains("emoji"))).map(|f| f.id);
        let emoji = emoji_id.and_then(|id| entry_for(&db, id));
        let face = Face::parse(&text.data, text.index)?;
        let upem = face.units_per_em() as f32;
        let ascent = face.ascender() as f32 / upem;
        let descent = -(face.descender() as f32) / upem;
        Ok(Self { text, emoji, ascent, descent, advances: Mutex::new(HashMap::new()) })
    }

    fn entry(&self, kind: FontKind) -> Option<&FontEntry> {
        match kind {
            FontKind::Text => Some(&self.text),
            FontKind::Emoji => self.emoji.as_ref(),
        }
    }

    /// Advance of `c` in em units; `None` when the font has no glyph for it.
    fn em_advance(&self, kind: FontKind, c: char) -> Option<f32> {
        if let Some(v) = self.advances.lock().expect("font cache poisoned").get(&(kind, c)) {
            return *v;
        }
        let v = self.entry(kind).and_then(|e| {
            let face = Face::parse(&e.data, e.index).ok()?;
            let gid = face.glyph_index(c)?;
            let adv = face.glyph_hor_advance(gid)?;
            let upem = face.units_per_em() as f32;
            (upem > 0.0).then_some(adv as f32 / upem)
        });
        self.advances.lock().expect("font cache poisoned").insert((kind, c), v);
        v
    }

    fn has_glyph(&self, kind: FontKind, c: char) -> bool {
        self.em_advance(kind, c).is_some()
    }

    fn kind_for(&self, c: char, keycap: bool) -> FontKind {
        if self.emoji.is_some() {
            if is_emoji_joiner(c) {
                return FontKind::Emoji;
            }
            if (is_emoji(c) || keycap) && self.has_glyph(FontKind::Emoji, c) {
                return FontKind::Emoji;
            }
        }
        if self.has_glyph(FontKind::Text, c) {
            return FontKind::Text;
        }
        if self.emoji.is_some() && self.has_glyph(FontKind::Emoji, c) {
            return FontKind::Emoji;
        }
        FontKind::Text
    }

    fn width(&self, kind: FontKind, c: char, size: f32) -> f32 {
        if matches!(c, '\u{200d}' | '\u{fe0f}' | '\u{fe0e}' | '\u{20e3}') {
            return 0.0;
        }
        match self.em_advance(kind, c) {
            Some(em) => em * size,
            None if c.is_ascii() => size * 0.5,
            None => size,
        }
    }

    fn baseline(&self, size: f32, line_h: f32) -> f32 {
        let height = (self.ascent + self.descent) * size;
        (line_h - height).max(0.0) / 2.0 + self.ascent * size
    }
}

fn fonts() -> Result<&'static PdfFonts> {
    static FONTS: OnceLock<Result<PdfFonts, String>> = OnceLock::new();
    FONTS.get_or_init(|| PdfFonts::load().map_err(|e| format!("{e}"))).as_ref().map_err(|e| anyhow!("{e}"))
}

fn is_emoji(c: char) -> bool {
    matches!(c, '\u{2300}'..='\u{23ff}' | '\u{2600}'..='\u{27bf}' | '\u{2b00}'..='\u{2bff}' | '\u{1f000}'..)
}

fn is_emoji_joiner(c: char) -> bool {
    matches!(c, '\u{200d}' | '\u{fe0f}' | '\u{fe0e}' | '\u{1f3fb}'..='\u{1f3ff}' | '\u{20e3}')
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3000..=0x30ff | 0x3400..=0x9fff | 0xf900..=0xfaff | 0xff00..=0xffef)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Style {
    bold: bool,
    italic: bool,
    code: bool,
    link: bool,
    strike: bool,
}

#[derive(Clone, Debug)]
struct Span {
    text: String,
    style: Style,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Align {
    Start,
    Center,
    End,
}

#[derive(Clone, Debug)]
enum Block {
    Heading(u8, Vec<Span>),
    Paragraph(Vec<Span>),
    List { ordered: bool, start: u64, items: Vec<Vec<Block>> },
    Code(String),
    Quote(Vec<Block>),
    Table { align: Vec<Align>, rows: Vec<Vec<Vec<Span>>> },
    Rule,
}

#[derive(Default)]
struct Inline {
    spans: Vec<Span>,
    bold: usize,
    italic: usize,
    strike: usize,
    links: Vec<(String, usize)>,
    pending_space: bool,
}

impl Inline {
    fn style(&self) -> Style {
        Style { bold: self.bold > 0, italic: self.italic > 0, code: false, link: !self.links.is_empty(), strike: self.strike > 0 }
    }

    fn push(&mut self, text: &str, style: Style) {
        if text.is_empty() {
            return;
        }
        if let Some(last) = self.spans.last_mut() {
            if last.style == style {
                last.text.push_str(text);
                return;
            }
        }
        self.spans.push(Span { text: text.to_string(), style });
    }

    /// Turns a pending soft break into a space, except next to Japanese text.
    fn space_before(&mut self, next: Option<char>) {
        if std::mem::take(&mut self.pending_space) {
            let prev = self.spans.last().and_then(|s| s.text.chars().last());
            if let (Some(p), Some(n)) = (prev, next) {
                if !is_cjk(p) && !is_cjk(n) {
                    let st = Style { link: false, ..self.style() };
                    self.push(" ", st);
                }
            }
        }
    }

    fn text(&mut self, s: &str) {
        self.space_before(s.chars().next());
        let st = self.style();
        self.push(s, st);
    }

    fn code(&mut self, s: &str) {
        self.space_before(s.chars().next());
        let mut st = self.style();
        st.code = true;
        self.push(s, st);
    }

    fn soft_break(&mut self) {
        self.pending_space = true;
    }

    fn hard_break(&mut self) {
        self.pending_space = false;
        let st = self.style();
        self.push("\n", st);
    }

    fn start_link(&mut self, dest: &str) {
        self.links.push((dest.to_string(), self.spans.len()));
    }

    fn end_link(&mut self) {
        let Some((dest, start)) = self.links.pop() else { return };
        if dest.is_empty() {
            return;
        }
        let shown: String = self.spans[start..].iter().map(|s| s.text.as_str()).collect();
        if shown.trim() != dest {
            let st = self.style();
            self.push(&format!(" ({dest})"), st);
        }
    }

    fn finish(self) -> Vec<Span> {
        self.spans
    }
}

enum Frame {
    Doc(Vec<Block>),
    Item(Vec<Block>),
    Quote(Vec<Block>),
    List { ordered: bool, start: u64, items: Vec<Vec<Block>> },
}

struct TableBuilder {
    align: Vec<Align>,
    rows: Vec<Vec<Vec<Span>>>,
    row: Vec<Vec<Span>>,
}

fn push_block(frames: &mut [Frame], block: Block) {
    match frames.last_mut() {
        Some(Frame::Doc(blocks)) | Some(Frame::Item(blocks)) | Some(Frame::Quote(blocks)) => blocks.push(block),
        _ => {}
    }
}

fn is_br(s: &str) -> bool {
    matches!(s.trim().to_ascii_lowercase().as_str(), "<br>" | "<br/>" | "<br />")
}

/// An HTML block is shown as the text it is (`Vec<String>`, `<div>`), minus comments and `<br>`.
fn html_text(mut html: &str) -> String {
    let mut out = String::new();
    while let Some((before, rest)) = html.split_once("<!--") {
        out.push_str(before);
        html = rest.split_once("-->").map_or("", |(_, after)| after);
    }
    out.push_str(html);
    out.lines().filter(|l| !is_br(l)).collect::<Vec<_>>().join("\n").trim().to_string()
}

/// Ends an inline run (a tight list item has no Paragraph events around its text).
fn flush_inline(inline: &mut Option<Inline>, frames: &mut [Frame]) {
    if let Some(inl) = inline.take() {
        let spans = inl.finish();
        if !spans.is_empty() {
            push_block(frames, Block::Paragraph(spans));
        }
    }
}

fn inline_for<'a>(inline: &'a mut Option<Inline>, frames: &[Frame]) -> Option<&'a mut Inline> {
    if inline.is_none() && matches!(frames.last(), Some(Frame::Item(_))) {
        *inline = Some(Inline::default());
    }
    inline.as_mut()
}

fn level_num(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

fn plain_text(spans: &[Span]) -> String {
    let raw: String = spans.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("");
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_markdown(src: &str) -> Result<(Vec<Block>, Option<String>)> {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_TABLES);
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    let parser = Parser::new_ext(src, opts);
    let mut frames = vec![Frame::Doc(Vec::new())];
    let mut inline: Option<Inline> = None;
    let mut heading: Option<u8> = None;
    let mut in_code: Option<String> = None;
    let mut table: Option<TableBuilder> = None;
    let mut title: Option<String> = None;
    let mut html: Option<String> = None;

    for event in parser {
        if frames.len() > MAX_DEPTH {
            bail!("markdown is nested too deeply (max {MAX_DEPTH} levels)");
        }
        match event {
            Event::Start(Tag::HtmlBlock) => {
                flush_inline(&mut inline, &mut frames);
                html = Some(String::new());
            }
            Event::End(TagEnd::HtmlBlock) => {
                let text = html_text(&html.take().unwrap_or_default());
                if !text.is_empty() {
                    push_block(&mut frames, Block::Paragraph(vec![Span { text, style: Style::default() }]));
                }
            }
            Event::Html(s) => {
                if let Some(h) = html.as_mut() {
                    h.push_str(&s);
                }
            }
            Event::Start(Tag::Paragraph) => {
                flush_inline(&mut inline, &mut frames);
                inline = Some(Inline::default());
            }
            Event::End(TagEnd::Paragraph) => {
                if let Some(inl) = inline.take() {
                    let spans = inl.finish();
                    if !spans.is_empty() {
                        push_block(&mut frames, Block::Paragraph(spans));
                    }
                }
            }
            Event::Start(Tag::Heading { level, .. }) => {
                flush_inline(&mut inline, &mut frames);
                heading = Some(level_num(level));
                inline = Some(Inline::default());
            }
            Event::End(TagEnd::Heading(_)) => {
                if let (Some(level), Some(inl)) = (heading.take(), inline.take()) {
                    let spans = inl.finish();
                    if level == 1 && title.is_none() {
                        let t = plain_text(&spans);
                        if !t.is_empty() {
                            title = Some(t);
                        }
                    }
                    push_block(&mut frames, Block::Heading(level, spans));
                }
            }
            Event::Start(Tag::CodeBlock(_)) => {
                flush_inline(&mut inline, &mut frames);
                in_code = Some(String::new());
            }
            Event::End(TagEnd::CodeBlock) => {
                if let Some(mut code) = in_code.take() {
                    if code.ends_with('\n') {
                        code.pop();
                    }
                    push_block(&mut frames, Block::Code(code));
                }
            }
            Event::Start(Tag::BlockQuote(_)) => {
                flush_inline(&mut inline, &mut frames);
                frames.push(Frame::Quote(Vec::new()));
            }
            Event::End(TagEnd::BlockQuote(_)) => {
                if let Some(Frame::Quote(blocks)) = frames.pop() {
                    push_block(&mut frames, Block::Quote(blocks));
                }
            }
            Event::Start(Tag::List(start)) => {
                flush_inline(&mut inline, &mut frames);
                frames.push(Frame::List { ordered: start.is_some(), start: start.unwrap_or(1), items: Vec::new() })
            }
            Event::End(TagEnd::List(_)) => {
                if let Some(Frame::List { ordered, start, items }) = frames.pop() {
                    push_block(&mut frames, Block::List { ordered, start, items });
                }
            }
            Event::Start(Tag::Item) => frames.push(Frame::Item(Vec::new())),
            Event::End(TagEnd::Item) => {
                flush_inline(&mut inline, &mut frames);
                if let Some(Frame::Item(blocks)) = frames.pop() {
                    if let Some(Frame::List { items, .. }) = frames.last_mut() {
                        items.push(blocks);
                    }
                }
            }
            Event::Start(Tag::Table(aligns)) => {
                flush_inline(&mut inline, &mut frames);
                table = Some(TableBuilder {
                    align: aligns
                        .into_iter()
                        .map(|a| match a {
                            Alignment::Center => Align::Center,
                            Alignment::Right => Align::End,
                            _ => Align::Start,
                        })
                        .collect(),
                    rows: Vec::new(),
                    row: Vec::new(),
                });
            }
            Event::Start(Tag::TableHead) => {}
            Event::End(TagEnd::TableHead) => {
                if let Some(t) = table.as_mut() {
                    if !t.row.is_empty() {
                        let row = std::mem::take(&mut t.row);
                        t.rows.push(row);
                    }
                }
            }
            Event::Start(Tag::TableRow) => {
                if let Some(t) = table.as_mut() {
                    t.row.clear();
                }
            }
            Event::End(TagEnd::TableRow) => {
                if let Some(t) = table.as_mut() {
                    let row = std::mem::take(&mut t.row);
                    t.rows.push(row);
                }
            }
            Event::Start(Tag::TableCell) => inline = Some(Inline::default()),
            Event::End(TagEnd::TableCell) => {
                if let (Some(inl), Some(t)) = (inline.take(), table.as_mut()) {
                    t.row.push(inl.finish());
                }
            }
            Event::End(TagEnd::Table) => {
                if let Some(t) = table.take() {
                    if !t.rows.is_empty() {
                        push_block(&mut frames, Block::Table { align: t.align, rows: t.rows });
                    }
                }
            }
            Event::Rule => {
                flush_inline(&mut inline, &mut frames);
                push_block(&mut frames, Block::Rule);
            }
            Event::Text(s) => {
                if let Some(code) = in_code.as_mut() {
                    code.push_str(&s);
                } else if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.text(&s);
                }
            }
            Event::Code(s) | Event::InlineMath(s) | Event::DisplayMath(s) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.code(&s);
                }
            }
            Event::InlineHtml(s) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    if is_br(&s) {
                        inl.hard_break();
                    } else if !s.starts_with("<!--") {
                        inl.text(&s);
                    }
                }
            }
            Event::SoftBreak => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.soft_break();
                }
            }
            Event::HardBreak => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.hard_break();
                }
            }
            Event::Start(Tag::Emphasis) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.italic += 1;
                }
            }
            Event::End(TagEnd::Emphasis) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.italic = inl.italic.saturating_sub(1);
                }
            }
            Event::Start(Tag::Strong) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.bold += 1;
                }
            }
            Event::End(TagEnd::Strong) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.bold = inl.bold.saturating_sub(1);
                }
            }
            Event::Start(Tag::Strikethrough) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.strike += 1;
                }
            }
            Event::End(TagEnd::Strikethrough) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.strike = inl.strike.saturating_sub(1);
                }
            }
            Event::Start(Tag::Link { dest_url, .. }) | Event::Start(Tag::Image { dest_url, .. }) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.start_link(&dest_url);
                }
            }
            Event::End(TagEnd::Link) | Event::End(TagEnd::Image) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.end_link();
                }
            }
            Event::TaskListMarker(checked) => {
                if let Some(inl) = inline_for(&mut inline, &frames) {
                    inl.text(if checked { "[x] " } else { "[ ] " });
                }
            }
            _ => {}
        }
    }
    let blocks = match frames.pop() {
        Some(Frame::Doc(blocks)) => blocks,
        _ => Vec::new(),
    };
    Ok((blocks, title))
}

#[derive(Clone, Debug)]
struct Token {
    ch: char,
    style: Style,
    kind: FontKind,
    w: f32,
}

fn tokenize(spans: &[Span], size: f32, bold_all: bool, fonts: &PdfFonts) -> Vec<Token> {
    let mut out = Vec::new();
    for span in spans {
        let mut style = span.style;
        style.bold |= bold_all;
        let chars: Vec<char> = span.text.chars().collect();
        for (i, &c) in chars.iter().enumerate() {
            if matches!(c, '\u{fe0f}' | '\u{fe0e}') {
                continue;
            }
            if c != '\n' && c.is_control() && c != '\t' {
                continue;
            }
            let c = if c == '\t' { ' ' } else { c };
            let next = chars.get(i + 1).copied();
            let keycap = matches!(next, Some('\u{fe0f}') | Some('\u{20e3}'));
            let kind = fonts.kind_for(c, keycap);
            let w = if c == '\n' { 0.0 } else { fonts.width(kind, c, size) };
            out.push(Token { ch: c, style, kind, w });
        }
    }
    out
}

fn can_break_between(a: char, b: char) -> bool {
    const NO_START: &str = "、。，．・：；？！）］｝〉》」』】〕〗〙〟’”｠»ー〜…‥,.;:!?)]}%";
    const NO_END: &str = "（［｛〈《「『【〔〖〘〝‘“｟«([{";
    if NO_START.contains(b) || NO_END.contains(a) {
        return false;
    }
    if is_emoji_joiner(a) || is_emoji_joiner(b) {
        return false;
    }
    // keep Latin words and URLs together; they only break when alone on a line
    if a.is_ascii() && b.is_ascii() && a != ' ' && b != ' ' {
        return false;
    }
    true
}

fn trim_range(toks: &[Token], mut a: usize, mut b: usize, code: bool) -> (usize, usize) {
    if !code {
        while a < b && toks[a].ch == ' ' {
            a += 1;
        }
        while b > a && toks[b - 1].ch == ' ' {
            b -= 1;
        }
    }
    (a, b)
}

fn wrap(toks: &[Token], max_w: f32, code: bool) -> Vec<(usize, usize)> {
    let mut lines = Vec::new();
    let n = toks.len();
    let mut i = 0;
    while i < n {
        if !code {
            while i < n && toks[i].ch == ' ' {
                i += 1;
            }
        }
        if i >= n {
            break;
        }
        if toks[i].ch == '\n' {
            lines.push((i, i));
            i += 1;
            continue;
        }
        let start = i;
        let mut w = 0.0;
        let mut last_break: Option<usize> = None;
        let mut j = i;
        while j < n {
            let t = &toks[j];
            if t.ch == '\n' {
                break;
            }
            if j > start && w + t.w > max_w {
                break;
            }
            w += t.w;
            if !code {
                let next = toks.get(j + 1).map(|t| t.ch);
                if t.ch == ' ' {
                    last_break = Some(j + 1);
                } else if let Some(nc) = next {
                    if nc != ' ' && nc != '\n' && can_break_between(t.ch, nc) {
                        last_break = Some(j + 1);
                    }
                }
            }
            j += 1;
        }
        if j < n && toks[j].ch != '\n' {
            let end = if code { j } else { last_break.filter(|&b| b > start).unwrap_or(j) };
            lines.push((start, end));
            i = end.max(start + 1);
            if !code {
                while i < n && toks[i].ch == ' ' {
                    i += 1;
                }
            }
        } else {
            let (a, b) = trim_range(toks, start, j, code);
            lines.push((a, b));
            i = if j < n && toks[j].ch == '\n' { j + 1 } else { j };
        }
    }
    lines
}

#[derive(Clone, Copy, Debug)]
struct Rgb(u8, u8, u8);

#[derive(Clone, Debug)]
enum Op {
    Text { x: f32, y: f32, size: f32, text: String, kind: FontKind, bold: bool, color: Rgb },
    Rect { x: f32, y: f32, w: f32, h: f32, fill: Option<Rgb>, stroke: Option<(Rgb, f32)> },
    Line { x1: f32, y1: f32, x2: f32, y2: f32, color: Rgb, width: f32 },
}

#[derive(Clone, Copy, Debug)]
struct Ctx {
    indent: f32,
    quote_bar: Option<f32>,
    quote: bool,
}

#[allow(clippy::too_many_arguments)]
fn emit_line(
    ops: &mut Vec<Op>,
    toks: &[Token],
    mut a: usize,
    mut b: usize,
    x: f32,
    baseline: f32,
    size: f32,
    top: f32,
    lh: f32,
    ctx: &Ctx,
    trim: bool,
) {
    if trim {
        (a, b) = trim_range(toks, a, b, false);
    }
    if let Some(bx) = ctx.quote_bar {
        ops.push(Op::Rect { x: bx, y: top, w: 1.6, h: lh, fill: Some(Rgb(205, 205, 205)), stroke: None });
    }
    let mut cur = a;
    let mut cx = x;
    while cur < b {
        let st = toks[cur].style;
        let kind = toks[cur].kind;
        let mut end = cur + 1;
        while end < b && toks[end].style == st && toks[end].kind == kind {
            end += 1;
        }
        let width: f32 = toks[cur..end].iter().map(|t| t.w).sum();
        let text: String = toks[cur..end].iter().map(|t| t.ch).collect();
        let color = if st.link {
            Rgb(26, 95, 180)
        } else if st.code {
            Rgb(31, 35, 40)
        } else if ctx.quote {
            Rgb(85, 85, 85)
        } else {
            Rgb(26, 26, 26)
        };
        if st.code {
            ops.push(Op::Rect { x: cx, y: top + 1.0, w: width, h: (lh - 2.0).max(1.0), fill: Some(Rgb(241, 241, 241)), stroke: None });
        }
        if !text.trim().is_empty() {
            ops.push(Op::Text { x: cx, y: baseline, size, text, kind, bold: st.bold, color });
        }
        if st.link {
            ops.push(Op::Line { x1: cx, y1: baseline + 1.5, x2: cx + width, y2: baseline + 1.5, color, width: 0.5 });
        }
        if st.strike {
            let y = baseline - size * 0.28;
            ops.push(Op::Line { x1: cx, y1: y, x2: cx + width, y2: y, color, width: 0.5 });
        }
        cx += width;
        cur = end;
    }
}

struct Layout<'a> {
    fonts: &'a PdfFonts,
    pages: Vec<Vec<Op>>,
    y: f32,
}

impl<'a> Layout<'a> {
    fn new(fonts: &'a PdfFonts) -> Self {
        Self { fonts, pages: vec![Vec::new()], y: MARGIN_TOP }
    }

    fn bottom(&self) -> f32 {
        PAGE_H - MARGIN_BOTTOM
    }

    fn ensure(&mut self, h: f32) -> Result<()> {
        if self.y + h > self.bottom() && self.y > MARGIN_TOP + 0.05 {
            self.new_page()?;
        }
        Ok(())
    }

    fn new_page(&mut self) -> Result<()> {
        if self.pages.len() >= MAX_PAGES {
            bail!("document is too long (max {MAX_PAGES} pages)");
        }
        self.pages.push(Vec::new());
        self.y = MARGIN_TOP;
        Ok(())
    }

    fn push(&mut self, op: Op) {
        self.pages.last_mut().expect("a page").push(op);
    }

    fn gap(&mut self, g: f32) {
        self.y += g;
    }

    fn space_before(&mut self, g: f32) {
        if self.y > MARGIN_TOP + 0.05 {
            self.y += g;
        }
    }

    fn text_width(&self, s: &str, size: f32) -> f32 {
        let spans = [Span { text: s.to_string(), style: Style::default() }];
        tokenize(&spans, size, false, self.fonts).iter().map(|t| t.w).sum()
    }

    fn blocks(&mut self, blocks: &[Block], ctx: &Ctx) -> Result<()> {
        for b in blocks {
            self.block(b, ctx)?;
        }
        Ok(())
    }

    fn paragraph(&mut self, spans: &[Span], ctx: &Ctx, size: f32, factor: f32, bold_all: bool) -> Result<()> {
        let toks = tokenize(spans, size, bold_all, self.fonts);
        if toks.is_empty() {
            return Ok(());
        }
        let x = MARGIN_X + ctx.indent;
        let max_w = PAGE_W - MARGIN_X - x;
        let lh = size * factor;
        for (a, b) in wrap(&toks, max_w, false) {
            self.ensure(lh)?;
            let top = self.y;
            let baseline = top + self.fonts.baseline(size, lh);
            let ops = self.pages.last_mut().expect("a page");
            emit_line(ops, &toks, a, b, x, baseline, size, top, lh, ctx, true);
            self.y += lh;
        }
        Ok(())
    }

    fn block(&mut self, block: &Block, ctx: &Ctx) -> Result<()> {
        match block {
            Block::Paragraph(spans) => {
                self.paragraph(spans, ctx, BODY, LINE, false)?;
                self.gap(8.0);
            }
            Block::Heading(level, spans) => {
                let size = match level {
                    1 => 21.0,
                    2 => 16.5,
                    3 => 14.0,
                    4 => 12.0,
                    5 => 11.0,
                    _ => BODY,
                };
                let lh = size * 1.35;
                let x = MARGIN_X + ctx.indent;
                let max_w = PAGE_W - MARGIN_X - x;
                let toks = tokenize(spans, size, true, self.fonts);
                let lines = wrap(&toks, max_w, false);
                let count = lines.len().max(1) as f32;
                self.space_before(if *level <= 2 { 12.0 } else { 8.0 });
                self.ensure(count * lh + BODY * LINE)?;
                for (a, b) in lines {
                    let top = self.y;
                    let baseline = top + self.fonts.baseline(size, lh);
                    let ops = self.pages.last_mut().expect("a page");
                    emit_line(ops, &toks, a, b, x, baseline, size, top, lh, ctx, true);
                    self.y += lh;
                }
                self.gap(if *level == 1 { 8.0 } else { 6.0 });
            }
            Block::List { ordered, start, items } => {
                self.space_before(4.0);
                let lh = BODY * LINE;
                let bullet = if self.fonts.has_glyph(FontKind::Text, '•') { "•" } else { "・" };
                for (i, item) in items.iter().enumerate() {
                    let marker = if *ordered { format!("{}.", start + i as u64) } else { bullet.to_string() };
                    let mw = self.text_width(&marker, BODY);
                    let indent = if *ordered { mw + 9.0 } else { 16.0 };
                    let sub = Ctx { indent: ctx.indent + indent, ..*ctx };
                    self.ensure(lh)?;
                    let top = self.y;
                    let baseline = top + self.fonts.baseline(BODY, lh);
                    let mx = MARGIN_X + ctx.indent + indent - 6.0 - mw;
                    let mtoks = tokenize(&[Span { text: marker, style: Style::default() }], BODY, false, self.fonts);
                    let ops = self.pages.last_mut().expect("a page");
                    emit_line(ops, &mtoks, 0, mtoks.len(), mx, baseline, BODY, top, lh, ctx, true);
                    let before = self.y;
                    self.blocks(item, &sub)?;
                    if self.y <= before + 0.05 {
                        self.y += lh;
                    }
                    self.gap(3.0);
                }
                self.gap(2.0);
            }
            Block::Code(src) => {
                let size = 9.5;
                let lh = size * 1.45;
                let pad = 6.0;
                let x = MARGIN_X + ctx.indent;
                let avail = PAGE_W - MARGIN_X - x;
                let inner = (avail - 2.0 * pad).max(40.0);
                self.space_before(2.0);
                for raw in src.split('\n') {
                    let expanded = raw.replace('\t', "    ");
                    let spans = [Span { text: expanded, style: Style::default() }];
                    let toks = tokenize(&spans, size, false, self.fonts);
                    let wrapped = wrap(&toks, inner, true);
                    let wrapped = if wrapped.is_empty() { vec![(0, 0)] } else { wrapped };
                    for (a, b) in wrapped {
                        self.ensure(lh)?;
                        let top = self.y;
                        self.push(Op::Rect { x, y: top, w: avail, h: lh, fill: Some(Rgb(244, 244, 244)), stroke: None });
                        let baseline = top + self.fonts.baseline(size, lh);
                        let ops = self.pages.last_mut().expect("a page");
                        emit_line(ops, &toks, a, b, x + pad, baseline, size, top, lh, ctx, false);
                        self.y += lh;
                    }
                }
                self.gap(10.0);
            }
            Block::Quote(children) => {
                self.space_before(4.0);
                let bar = ctx.quote_bar.or(Some(MARGIN_X + ctx.indent + 4.0));
                let sub = Ctx { indent: ctx.indent + 16.0, quote_bar: bar, quote: true };
                self.blocks(children, &sub)?;
                self.gap(4.0);
            }
            Block::Table { align, rows } => self.table(align, rows, ctx)?,
            Block::Rule => {
                self.space_before(4.0);
                self.ensure(12.0)?;
                let x = MARGIN_X + ctx.indent;
                let w = PAGE_W - MARGIN_X - x;
                let y = self.y + 5.0;
                self.push(Op::Line { x1: x, y1: y, x2: x + w, y2: y, color: Rgb(180, 180, 180), width: 0.75 });
                self.gap(12.0);
            }
        }
        Ok(())
    }

    fn table(&mut self, align: &[Align], rows: &[Vec<Vec<Span>>], ctx: &Ctx) -> Result<()> {
        let cols = align.len();
        if cols == 0 || rows.is_empty() {
            return Ok(());
        }
        let size = 9.0;
        let lh = size * 1.45;
        let padx = 5.0;
        let pady = 4.0;
        let x0 = MARGIN_X + ctx.indent;
        let avail = PAGE_W - MARGIN_X - x0;

        let mut raw: Vec<Vec<Vec<Token>>> = Vec::with_capacity(rows.len());
        for (r, row) in rows.iter().enumerate() {
            let mut cells = Vec::with_capacity(cols);
            for c in 0..cols {
                let spans: &[Span] = row.get(c).map(|v| v.as_slice()).unwrap_or(&[]);
                cells.push(tokenize(spans, size, r == 0, self.fonts));
            }
            raw.push(cells);
        }
        let mut natural = vec![0f32; cols];
        for cells in &raw {
            for (c, toks) in cells.iter().enumerate() {
                let w: f32 = toks.iter().map(|t| t.w).sum();
                natural[c] = natural[c].max(w + 2.0 * padx);
            }
        }
        let cap = if cols > 1 { avail * 0.6 } else { avail };
        for n in natural.iter_mut() {
            *n = n.min(cap).max(24.0);
        }
        let sum: f32 = natural.iter().sum();
        let widths: Vec<f32> = if sum <= avail {
            natural.iter().map(|n| if sum > 0.0 { n * avail / sum } else { avail / cols as f32 }).collect()
        } else {
            let min = (24.0f32).min(avail / cols as f32);
            let rem = (avail - min * cols as f32).max(0.0);
            natural.iter().map(|n| min + if sum > 0.0 { rem * n / sum } else { 0.0 }).collect()
        };

        let mut wrapped: Vec<Vec<Vec<Vec<Token>>>> = Vec::with_capacity(raw.len());
        for cells in raw {
            let mut out = Vec::with_capacity(cols);
            for (c, toks) in cells.into_iter().enumerate() {
                let inner = (widths[c] - 2.0 * padx).max(12.0);
                let ranges = wrap(&toks, inner, false);
                let mut lines: Vec<Vec<Token>> = ranges.into_iter().map(|(a, b)| toks[a..b].to_vec()).collect();
                if lines.is_empty() {
                    lines.push(Vec::new());
                }
                out.push(lines);
            }
            wrapped.push(out);
        }

        let row_lines = |row: &Vec<Vec<Vec<Token>>>| -> usize { row.iter().map(|c| c.len()).max().unwrap_or(1).max(1) };
        let header_h = row_lines(&wrapped[0]) as f32 * lh + 2.0 * pady;
        if header_h + lh + 2.0 * pady > self.bottom() - MARGIN_TOP {
            bail!("table header is too tall");
        }
        self.space_before(4.0);
        self.ensure(header_h + lh + 2.0 * pady)?;

        let params = TableDraw { x0, widths: &widths, align, size, lh, padx, pady, ctx: *ctx };
        self.draw_table_row(&wrapped[0], 0, row_lines(&wrapped[0]), header_h, true, &params);

        for row in wrapped.iter().skip(1) {
            let total = row_lines(row);
            let mut done = 0;
            while done < total {
                let fit = ((self.bottom() - self.y - 2.0 * pady) / lh).floor();
                if fit < 1.0 {
                    self.new_page()?;
                    let hh = row_lines(&wrapped[0]) as f32 * lh + 2.0 * pady;
                    self.draw_table_row(&wrapped[0], 0, row_lines(&wrapped[0]), hh, true, &params);
                    continue;
                }
                let take = ((total - done) as f32).min(fit) as usize;
                let row_h = take as f32 * lh + 2.0 * pady;
                self.draw_table_row(row, done, take, row_h, false, &params);
                done += take;
                if done < total {
                    self.new_page()?;
                    let hh = row_lines(&wrapped[0]) as f32 * lh + 2.0 * pady;
                    self.draw_table_row(&wrapped[0], 0, row_lines(&wrapped[0]), hh, true, &params);
                }
            }
        }
        self.gap(10.0);
        Ok(())
    }

    fn draw_table_row(&mut self, row: &[Vec<Vec<Token>>], start: usize, take: usize, row_h: f32, header: bool, p: &TableDraw) {
        let total_w: f32 = p.widths.iter().sum();
        let top = self.y;
        let bg = if header { Rgb(238, 238, 238) } else { Rgb(255, 255, 255) };
        self.push(Op::Rect { x: p.x0, y: top, w: total_w, h: row_h, fill: Some(bg), stroke: None });
        let mut cx = p.x0;
        for (c, w) in p.widths.iter().enumerate() {
            let lines = row.get(c);
            for n in 0..take {
                let toks: &[Token] = lines.and_then(|l| l.get(start + n)).map(|v| v.as_slice()).unwrap_or(&[]);
                let (a, b) = trim_range(toks, 0, toks.len(), false);
                let line_w: f32 = toks[a..b].iter().map(|t| t.w).sum();
                let tx = match p.align.get(c).copied().unwrap_or(Align::Start) {
                    Align::Start => cx + p.padx,
                    Align::Center => cx + ((*w - line_w) / 2.0).max(p.padx),
                    Align::End => cx + (*w - p.padx - line_w).max(p.padx),
                };
                let line_top = top + p.pady + n as f32 * p.lh;
                let baseline = line_top + self.fonts.baseline(p.size, p.lh);
                let cell_ctx = Ctx { indent: 0.0, quote_bar: None, quote: p.ctx.quote };
                let ops = self.pages.last_mut().expect("a page");
                emit_line(ops, toks, a, b, tx, baseline, p.size, line_top, p.lh, &cell_ctx, true);
            }
            cx += w;
        }
        let border = Rgb(176, 176, 176);
        self.push(Op::Line { x1: p.x0, y1: top, x2: p.x0 + total_w, y2: top, color: border, width: 0.5 });
        self.push(Op::Line { x1: p.x0, y1: top + row_h, x2: p.x0 + total_w, y2: top + row_h, color: border, width: 0.5 });
        let mut bx = p.x0;
        for w in p.widths {
            self.push(Op::Line { x1: bx, y1: top, x2: bx, y2: top + row_h, color: border, width: 0.5 });
            bx += w;
        }
        self.push(Op::Line { x1: bx, y1: top, x2: bx, y2: top + row_h, color: border, width: 0.5 });
        self.y = top + row_h;
    }

    fn add_footers(&mut self) {
        let total = self.pages.len();
        let size = 9.0;
        let lh = 12.0;
        let top = PAGE_H - 36.0;
        for (i, ops) in self.pages.iter_mut().enumerate() {
            let label = format!("{} / {}", i + 1, total);
            let spans = [Span { text: label, style: Style::default() }];
            let toks = tokenize(&spans, size, false, self.fonts);
            let w: f32 = toks.iter().map(|t| t.w).sum();
            let x = (PAGE_W - w) / 2.0;
            let baseline = top + self.fonts.baseline(size, lh);
            let ctx = Ctx { indent: 0.0, quote_bar: None, quote: false };
            emit_line(ops, &toks, 0, toks.len(), x, baseline, size, top, lh, &ctx, true);
        }
    }
}

struct TableDraw<'a> {
    x0: f32,
    widths: &'a [f32],
    align: &'a [Align],
    size: f32,
    lh: f32,
    padx: f32,
    pady: f32,
    ctx: Ctx,
}

fn write_pdf(pages: Vec<Vec<Op>>, title: &str, fonts: &PdfFonts) -> Result<Vec<u8>> {
    let mut doc = Document::new();
    doc.set_metadata(Metadata::new().title(title.to_string()).creator("kiki".to_string()).producer("kiki".to_string()));
    for ops in pages {
        let mut page = doc.start_page_with(PageSettings::from_wh(PAGE_W, PAGE_H).expect("nonzero page size"));
        let mut surface = page.surface();
        for op in ops {
            match op {
                Op::Text { x, y, size, text, kind, bold, color } => {
                    let entry = match kind {
                        FontKind::Text => &fonts.text,
                        FontKind::Emoji => fonts.emoji.as_ref().unwrap_or(&fonts.text),
                    };
                    let paint = rgb::Color::new(color.0, color.1, color.2).into();
                    surface.set_fill(Some(Fill { paint, opacity: NormalizedF32::ONE, rule: Default::default() }));
                    if bold {
                        surface.set_stroke(Some(Stroke {
                            paint: rgb::Color::new(color.0, color.1, color.2).into(),
                            width: (size * 0.03).max(0.15),
                            ..Default::default()
                        }));
                    } else {
                        surface.set_stroke(None);
                    }
                    surface.draw_text(Point::from_xy(x, y), entry.krilla.clone(), size, &text, false, TextDirection::Auto);
                    surface.set_stroke(None);
                }
                Op::Rect { x, y, w, h, fill, stroke } => {
                    let Some(rect) = KRect::from_xywh(x, y, w, h) else { continue };
                    let mut pb = PathBuilder::new();
                    pb.push_rect(rect);
                    let Some(path) = pb.finish() else { continue };
                    surface.set_fill(fill.map(|c| Fill {
                        paint: rgb::Color::new(c.0, c.1, c.2).into(),
                        opacity: NormalizedF32::ONE,
                        rule: Default::default(),
                    }));
                    surface.set_stroke(stroke.map(|(c, width)| Stroke {
                        paint: rgb::Color::new(c.0, c.1, c.2).into(),
                        width,
                        ..Default::default()
                    }));
                    surface.draw_path(&path);
                }
                Op::Line { x1, y1, x2, y2, color, width } => {
                    let mut pb = PathBuilder::new();
                    pb.move_to(x1, y1);
                    pb.line_to(x2, y2);
                    let Some(path) = pb.finish() else { continue };
                    surface.set_fill(None);
                    surface.set_stroke(Some(Stroke {
                        paint: rgb::Color::new(color.0, color.1, color.2).into(),
                        width,
                        ..Default::default()
                    }));
                    surface.draw_path(&path);
                }
            }
        }
        surface.finish();
        page.finish();
    }
    doc.finish().map_err(|e| anyhow!("pdf error: {e:?}"))
}

fn build_pages(blocks: &[Block], fonts: &PdfFonts) -> Result<Vec<Vec<Op>>> {
    let mut layout = Layout::new(fonts);
    let ctx = Ctx { indent: 0.0, quote_bar: None, quote: false };
    layout.blocks(blocks, &ctx)?;
    if layout.pages.iter().all(|p| p.is_empty()) {
        bail!("markdown has no content");
    }
    layout.add_footers();
    Ok(layout.pages)
}

/// Renders a Markdown document as an A4 PDF.
pub fn pdf(markdown: &str) -> Result<Vec<u8>> {
    if markdown.len() > MAX_BYTES {
        bail!("markdown is too large (max {} KiB)", MAX_BYTES >> 10);
    }
    let fonts = fonts()?;
    let (blocks, title) = parse_markdown(markdown)?;
    if blocks.is_empty() {
        bail!("markdown has no content");
    }
    let pages = build_pages(&blocks, fonts)?;
    write_pdf(pages, title.as_deref().unwrap_or("Document"), fonts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_makes_a_pdf() {
        let src = "# 見出し\n\nこんにちは、**世界**。\n\n| 項目 | 値 |\n|:---|---:|\n| あ | 1 |\n| い | 2 |\n\n- ひとつ\n- ふたつ\n\n> 引用\n\n```rust\nfn main() { println!(\"hi\"); }\n```\n\n---\n\n絵文字 🎉 も。";
        let out = pdf(src).unwrap();
        assert!(out.starts_with(b"%PDF"), "not a PDF");
        assert!(out.len() > 2000);
    }

    #[test]
    fn tight_list_items_keep_their_text() {
        let (blocks, _) = parse_markdown("- 一つ目\n- 二つ目\n\n1. 最初\n2. 次\n").unwrap();
        let text = |item: &Vec<Block>| -> String {
            item.iter()
                .filter_map(|b| match b {
                    Block::Paragraph(spans) => Some(plain_text(spans)),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        match &blocks[0] {
            Block::List { ordered: false, items, .. } => {
                assert_eq!(text(&items[0]), "一つ目");
                assert_eq!(text(&items[1]), "二つ目");
            }
            other => panic!("unexpected block: {other:?}"),
        }
        match &blocks[1] {
            Block::List { ordered: true, start: 1, items, .. } => {
                assert_eq!(text(&items[0]), "最初");
                assert_eq!(text(&items[1]), "次");
            }
            other => panic!("unexpected block: {other:?}"),
        }
    }

    #[test]
    fn empty_markdown_is_an_error() {
        assert!(pdf("  \n").is_err());
        assert!(pdf("<!-- only a comment -->").is_err());
    }

    fn texts(src: &str) -> Vec<String> {
        let (blocks, _) = parse_markdown(src).unwrap();
        blocks
            .iter()
            .filter_map(|b| match b {
                Block::Paragraph(spans) => Some(spans.iter().map(|s| s.text.as_str()).collect()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn deep_nesting_is_an_error() {
        for mark in ["> ", "- "] {
            assert!(pdf(&format!("{}x", mark.repeat(10_000))).is_err());
            assert!(pdf(&format!("{}x", mark.repeat(10))).is_ok());
        }
    }

    #[test]
    fn angle_brackets_stay_in_the_text() {
        assert_eq!(texts("returns Vec<String> and <T> here"), ["returns Vec<String> and <T> here"]);
        assert_eq!(texts("<div>\nimportant\n</div>"), ["<div>\nimportant\n</div>"]);
        assert_eq!(texts("a<!-- no --> b<br>c\n\n<!--\nhidden\n-->\n\nend"), ["a b\nc", "end"]);
    }

    #[test]
    fn soft_breaks_space_code_and_links() {
        assert_eq!(texts("Use\n`cargo` now"), ["Use cargo now"]);
        assert_eq!(texts("see\n[docs](https://a.b) ok"), ["see docs (https://a.b) ok"]);
        assert_eq!(texts("これは\n`code`"), ["これはcode"]);
    }

    #[test]
    fn long_document_paginates() {
        let fonts = fonts().unwrap();
        let src = (0..80).map(|i| format!("段落 {i}。これは長い文書のテストです。")).collect::<Vec<_>>().join("\n\n");
        let (blocks, _) = parse_markdown(&src).unwrap();
        let pages = build_pages(&blocks, fonts).unwrap();
        assert!(pages.len() > 1, "expected several pages, got {}", pages.len());
    }

    #[test]
    fn japanese_lines_avoid_leading_punctuation() {
        let fonts = fonts().unwrap();
        let spans = [Span { text: "あいうえおかきくけこ、さしすせそ".to_string(), style: Style::default() }];
        let toks = tokenize(&spans, BODY, false, fonts);
        let lines = wrap(&toks, BODY * 6.5, false);
        assert!(lines.len() > 1);
        for (a, _) in &lines {
            let first = toks[*a].ch;
            assert!(!"、。".contains(first), "line starts with {first}");
        }
    }

    #[test]
    fn table_header_repeats_across_pages() {
        let fonts = fonts().unwrap();
        let mut src = String::from("| 見出し | 値 |\n|---|---|\n");
        for i in 0..80 {
            src.push_str(&format!("| 行 {i} | a |\n"));
        }
        let (blocks, _) = parse_markdown(&src).unwrap();
        let pages = build_pages(&blocks, fonts).unwrap();
        assert!(pages.len() > 1);
        for page in &pages {
            let headers = page
                .iter()
                .filter(|op| matches!(op, Op::Text { text, bold: true, .. } if text == "見出し"))
                .count();
            assert!(headers >= 1, "header missing on a page");
        }
    }
}
