//! Lightweight training-time morphological pre-segmentation for `MorphBPE` merge constraints.
//!
//! Used **only** during BPE vocabulary training so statistical merges never slice across
//! productive roots, suffixes, or particles in agglutinative/fusional languages (Turkish,
//! English, Russian, Korean). Inference uses standard Byte-Level BPE merge ranks with
//! zero runtime morphological overhead.

/// Turkish productive agglutinative suffixes ordered longest-first.
const TR_SUFFIXES: &[&str] = &[
    "cesine", "çesine", "lerden", "lardan", "lerimiz", "larımız", "lerinden", "larından",
    "iyoruz", "ıyoruz", "uyorum", "üyorum", "iyorum", "ıyorum", "ecekler", "acaklar",
    "meden", "madan", "erek", "arak", "iyor", "ıyor", "uyor", "üyor", "ecek", "acak",
    "imiz", "ımız", "umuz", "ümüz", "leri", "ları", "ler", "lar", "den", "dan", "ten",
    "tan", "miz", "mız", "muz", "müz", "siz", "sız", "suz", "süz", "lik", "lık", "luk",
    "lük", "miş", "mış", "muş", "müş", "dir", "dır", "tir", "tır", "dur", "dür", "tur",
    "tür", "ken", "ince", "ınca", "unca", "ünce", "tim", "tım", "dim", "dım", "dum",
    "düm", "da", "de", "ta", "te", "ip", "ıp", "up", "üp", "ki", "ci", "cı", "cu", "cü",
    "di", "dı", "ti", "tı", "du", "dü", "tu", "tü", "im", "ım", "um", "üm", "in", "ın",
    "un", "ün", "ya", "ye", "yu", "yü",
];

/// English productive prefixes & suffixes.
const EN_PREFIXES: &[&str] = &["inter", "trans", "under", "over", "anti", "pre", "dis", "mis", "non", "sub", "un", "re"];
const EN_SUFFIXES: &[&str] = &[
    "ation", "ition", "ment", "ness", "able", "ible", "less", "tion", "sion", "ing", "ful",
    "ous", "ive", "ize", "ise", "est", "ity", "ed", "er", "es", "ly",
];

/// Russian productive derivational/case suffixes.
const RU_SUFFIXES: &[&str] = &[
    "ование", "ение", "ость", "ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими",
    "ать", "ять", "ить", "ный", "ная", "ное", "ные", "ов", "ев", "ей", "ой", "ом", "ем",
];

/// Korean Hangul productive particles and polite endings.
const KO_SUFFIXES: &[&str] = &[
    "습니다", "입니다", "에서", "에게", "으로", "부터", "까지", "하고", "지만", "해서",
    "어요", "아요", "니다", "은", "는", "이", "가", "을", "를", "의", "도", "로",
];

/// Splits a word (which may include a single leading space `' '` from GPT-style pre-tokenization)
/// into morpheme-respecting segments during `MorphBPE` training.
///
/// Guarantees lossless concatenation: `split_morpheme_boundaries(w).concat() == w`.
#[must_use]
pub fn split_morpheme_boundaries(word: &str) -> Vec<String> {
    if word.is_empty() {
        return Vec::new();
    }

    let (leading_space, core) = if let Some(rest) = word.strip_prefix(' ') {
        (" ", rest)
    } else {
        ("", word)
    };

    if core.chars().count() < 4 || !core.chars().all(char::is_alphabetic) {
        return vec![word.to_string()];
    }

    let mut prefixes: Vec<String> = Vec::new();
    let mut suffixes: Vec<String> = Vec::new();
    let mut stem = core.to_string();

    if has_hangul(&stem) {
        strip_suffix_chain(&mut stem, &mut suffixes, KO_SUFFIXES, 1, 2);
    } else if has_cyrillic(&stem) {
        strip_suffix_chain(&mut stem, &mut suffixes, RU_SUFFIXES, 2, 2);
    } else {
        // Latin script: apply Turkish agglutinative peeling first if Turkish characters or
        // productive Turkish suffix chains match; otherwise apply English affixes.
        let lower = stem.to_lowercase();
        let looks_turkish = has_turkish_specific_char(&lower)
            || TR_SUFFIXES.iter().any(|s| {
                s.chars().count() >= 3
                    && lower.ends_with(s)
                    && lower.chars().count() > s.chars().count() + 2
            });

        if looks_turkish {
            strip_suffix_chain(&mut stem, &mut suffixes, TR_SUFFIXES, 2, 4);
        } else {
            strip_prefix_once(&mut stem, &mut prefixes, EN_PREFIXES, 3);
            strip_suffix_chain(&mut stem, &mut suffixes, EN_SUFFIXES, 3, 2);
        }
    }

    let mut pieces = Vec::with_capacity(prefixes.len() + 1 + suffixes.len());
    for p in prefixes {
        pieces.push(p);
    }
    pieces.push(stem);
    for s in suffixes.into_iter().rev() {
        pieces.push(s);
    }

    if !leading_space.is_empty() && !pieces.is_empty() {
        pieces[0] = format!("{leading_space}{}", pieces[0]);
    }
    pieces
}

fn strip_prefix_once(
    stem: &mut String,
    out_prefixes: &mut Vec<String>,
    table: &[&str],
    min_stem_chars: usize,
) {
    let lower = stem.to_lowercase();
    for &pref in table {
        let p_chars = pref.chars().count();
        if lower.starts_with(pref) && stem.chars().count() >= p_chars + min_stem_chars {
            let split_byte = nth_char_byte_idx(stem, p_chars);
            let orig_pref = stem[..split_byte].to_string();
            *stem = stem[split_byte..].to_string();
            out_prefixes.push(orig_pref);
            break;
        }
    }
}

fn strip_suffix_chain(
    stem: &mut String,
    out_suffixes: &mut Vec<String>,
    table: &[&str],
    min_stem_chars: usize,
    max_layers: usize,
) {
    for _ in 0..max_layers {
        let lower = stem.to_lowercase();
        let total_chars = stem.chars().count();
        let mut matched = false;
        for &suf in table {
            let s_chars = suf.chars().count();
            if lower.ends_with(suf) && total_chars >= s_chars + min_stem_chars {
                let split_byte = nth_char_byte_idx(stem, total_chars - s_chars);
                let orig_suf = stem[split_byte..].to_string();
                stem.truncate(split_byte);
                out_suffixes.push(orig_suf);
                matched = true;
                break;
            }
        }
        if !matched {
            break;
        }
    }
}

fn nth_char_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

fn has_turkish_specific_char(s: &str) -> bool {
    s.chars()
        .any(|c| matches!(c, 'ç' | 'ğ' | 'ı' | 'ö' | 'ş' | 'ü' | 'İ'))
}

fn has_cyrillic(s: &str) -> bool {
    s.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

fn has_hangul(s: &str) -> bool {
    s.chars().any(|c| ('\u{AC00}'..='\u{D7AF}').contains(&c))
}
