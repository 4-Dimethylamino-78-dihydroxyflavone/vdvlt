//! Just enough JSON to read what the engine and the bricks write, and to
//! write numbers back so that they read as the same f64.

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub fn num(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    /// An array of exactly `n` numbers.
    pub fn nums(&self, n: usize) -> Option<Vec<f64>> {
        let a = self.arr()?;
        if a.len() != n {
            return None;
        }
        a.iter().map(Json::num).collect()
    }
}

/// Nesting deeper than this is not something any of our files do; refusing it
/// keeps a hostile or corrupt file from overflowing the stack.
const MAX_DEPTH: usize = 64;

pub fn parse(text: &str) -> Result<Json, String> {
    let mut p = P { b: text.trim_start_matches('\u{feff}').as_bytes(), i: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.i != p.b.len() {
        return Err(p.err("text after the end of the document"));
    }
    Ok(v)
}

struct P<'a> {
    b: &'a [u8],
    i: usize,
}

impl P<'_> {
    fn err(&self, what: &str) -> String {
        format!("JSON: {what} at byte {}", self.i)
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn eat(&mut self, lit: &str) -> bool {
        if self.b[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            return true;
        }
        false
    }
    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err(self.err("nested too deeply"));
        }
        self.ws();
        match self.b.get(self.i).copied() {
            None => Err(self.err("unexpected end")),
            Some(b'{') => {
                self.i += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.eat("}") {
                        break;
                    }
                    if !v.is_empty() && !self.eat(",") {
                        return Err(self.err("expected , or }"));
                    }
                    self.ws();
                    let k = self.string()?;
                    self.ws();
                    if !self.eat(":") {
                        return Err(self.err("expected :"));
                    }
                    v.push((k, self.value(depth + 1)?));
                }
                Ok(Json::Obj(v))
            }
            Some(b'[') => {
                self.i += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.eat("]") {
                        break;
                    }
                    if !v.is_empty() && !self.eat(",") {
                        return Err(self.err("expected , or ]"));
                    }
                    v.push(self.value(depth + 1)?);
                }
                Ok(Json::Arr(v))
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(_) if self.eat("true") => Ok(Json::Bool(true)),
            Some(_) if self.eat("false") => Ok(Json::Bool(false)),
            Some(_) if self.eat("null") => Ok(Json::Null),
            // Python writes these; they are not JSON but they are what a
            // diverged run looks like, so read them and let the caller refuse.
            Some(_) if self.eat("NaN") => Ok(Json::Num(f64::NAN)),
            Some(_) if self.eat("Infinity") => Ok(Json::Num(f64::INFINITY)),
            Some(_) if self.eat("-Infinity") => Ok(Json::Num(f64::NEG_INFINITY)),
            Some(_) => {
                let s = self.i;
                while self.i < self.b.len() && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                // The slice is ASCII by construction.
                let t = std::str::from_utf8(&self.b[s..self.i]).unwrap_or("");
                t.parse::<f64>().map(Json::Num).map_err(|_| {
                    self.i = s;
                    self.err("not a value")
                })
            }
        }
    }
    fn string(&mut self) -> Result<String, String> {
        if !self.eat("\"") {
            return Err(self.err("expected a string"));
        }
        let mut out = Vec::new();
        loop {
            let c = *self.b.get(self.i).ok_or_else(|| self.err("unterminated string"))?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or_else(|| self.err("unterminated string"))?;
                    self.i += 1;
                    let ch = match e {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'u' => {
                            let hi = self.hex4()?;
                            // A surrogate pair is two \u escapes.
                            let cp = if (0xD800..0xDC00).contains(&hi) && self.eat("\\u") {
                                let lo = self.hex4()?;
                                0x10000 + ((hi - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF)
                            } else {
                                hi
                            };
                            char::from_u32(cp).unwrap_or('\u{fffd}')
                        }
                        other => other as char, // \" \\ \/
                    };
                    out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                }
                _ => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|_| self.err("string is not UTF-8"))
    }
    fn hex4(&mut self) -> Result<u32, String> {
        let h = self.b.get(self.i..self.i + 4).and_then(|h| std::str::from_utf8(h).ok());
        let v = h.and_then(|h| u32::from_str_radix(h, 16).ok()).ok_or_else(|| self.err("bad \\u escape"))?;
        self.i += 4;
        Ok(v)
    }
}

/// A string as a JSON literal.
pub fn quote(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A finite number, shortest form that reads back as the same f64. Whole
/// numbers keep a ".0" so readers that care see a float.
pub fn num(v: f64) -> String {
    debug_assert!(v.is_finite());
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_the_engine_writes() {
        let j = parse("{\n \"frames\": [ {\"extrinsics_c2w\": [1.000000, -0.5, 2e-3], \"n\": null, \"ok\": true} ]\n}").unwrap();
        let f = &j.get("frames").unwrap().arr().unwrap()[0];
        assert_eq!(f.get("extrinsics_c2w").unwrap().nums(3).unwrap(), vec![1.0, -0.5, 0.002]);
        assert_eq!(f.get("n"), Some(&Json::Null));
        assert!(f.get("extrinsics_c2w").unwrap().nums(4).is_none());
    }

    #[test]
    fn strings_escapes_and_garbage() {
        assert_eq!(parse(r#""a\"b\\c\u00e9\ud83d\ude00""#).unwrap(), Json::Str("a\"b\\c\u{e9}\u{1f600}".into()));
        assert_eq!(parse(&quote("tab\there \"q\" \\ \u{1}")).unwrap(), Json::Str("tab\there \"q\" \\ \u{1}".into()));
        for bad in ["", "{", "[1,", "{\"a\" 1}", "[1] x", "\"open", "tru", "[1 2]"] {
            assert!(parse(bad).is_err(), "{bad:?} should not parse");
        }
        assert!(parse(&"[".repeat(100_000)).is_err());
        assert!(parse("NaN").unwrap().num().unwrap().is_nan());
    }

    #[test]
    fn numbers_round_trip() {
        for v in [0.0, 1.0, -3.0, 0.1, 1e-7, 123456.789, 2.5e20, -0.999997] {
            assert_eq!(num(v).parse::<f64>().unwrap(), v, "{v}");
        }
        assert_eq!(num(1.0), "1.0");
    }
}
