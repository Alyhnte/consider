use cognitive_tokenizer::{
    MorphBpeConfig, MorphBpeTokenizer, SpecialTokens, Tokenizer, split_morpheme_boundaries,
};

const MULTILINGUAL_CORPUS: &[&str] = &[
    // Turkish (primary)
    "Bence şu kırmızı kabloyu kesip kontrol etmeliyiz, evlerimizden geliyorum ve görüyorum.",
    "Kabloları dikkatlice inceleyerek tehlikeden kaçınmalıyız, güvenlik kurallarımız değişmez.",
    "Evlerimizden uzaklaşmadan sistemlerimizdeki hataları hızlıca çözümleyebiliyoruz.",
    "Kullanıcılarımızla doğal biçimde konuşuyoruz, dinliyoruz ve gerektiğinde anında uyarıyoruz.",
    "Evlerimizden evlerden evlerinizden kabloları kabloyu kesip keserek kesiyorum.",
    // English (primary)
    "Building a real-time full-duplex cognitive foundation model with native speech and memory.",
    "Unbreakable constitutional safeguards prevent irreversible actions without cryptographic approval.",
    "Understanding morphological boundaries improves multilingual convergence and compression.",
    "Learning continuously from experience while consolidating durable knowledge during sleep.",
    // Russian, French, Korean, Chinese, Arabic (multilingual coverage)
    "Токенизация русского языка и программирование нейросетевых кодеков реального времени.",
    "Le modèle conversationnel temps réel écoute et parle simultanément sans latence.",
    "한국어 멀티모달 음성 언어 모델은 추임새와 전이중 대화를 자연스럽게 처리합니다.",
    "端到端全双工多模态语音大模型直接处理音频和文本流。",
    "النماذج اللغوية متعددة اللغات تدعم الفهم والتوليد الفوري.",
];

#[test]
fn morphbpe_lossless_roundtrip_across_seven_scripts_and_special_tokens() {
    let tok = MorphBpeTokenizer::train(
        MULTILINGUAL_CORPUS,
        MorphBpeConfig {
            vocab_size: 640,
            min_frequency: 2,
            use_morph_constraints: true,
            ..MorphBpeConfig::default()
        },
    )
    .expect("train morphbpe");

    assert!(tok.vocab_size() > SpecialTokens::MERGE_OFFSET as usize);
    assert!(tok.num_merges() > 20);

    let samples = [
        "Merhaba dünya! Evlerimizden kırmızı kabloyu kesip geliyorum.",
        "Full-duplex 80ms native speech-to-speech core: 2x2=4, 347x82=28454.",
        "Программирование и морфологическая токенизация русского языка.",
        "Bonjour! L'architecture temps réel fonctionne sans latence.",
        "안녕하세요, 한국어 추임새와 전이중 대화 테스트입니다.",
        "全双工语音大模型直接输出音频编码。",
        "مرحبا بالعالم في النموذج المعرفي 🚀🧠",
    ];

    for sample in samples {
        let ids = tok.encode(sample);
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids).expect("decode utf8");
        assert_eq!(decoded, sample, "lossless roundtrip failed for: {sample}");
    }

    // Inline full-duplex special control tokens
    let tagged = "<|lang:tr|><|user|>Kabloyu kesip<|backchannel|><|emergency|>DUR!<|eos|>";
    let ids = tok.encode_with_special(tagged);
    assert_eq!(ids[0], SpecialTokens::LANG_TR);
    assert_eq!(ids[1], SpecialTokens::USER);
    assert!(ids.contains(&SpecialTokens::BACKCHANNEL));
    assert!(ids.contains(&SpecialTokens::EMERGENCY));
    assert_eq!(*ids.last().unwrap(), SpecialTokens::EOS);
    assert_eq!(tok.decode(&ids).expect("decode tagged"), tagged);
}

#[test]
fn morphbpe_preserves_turkish_and_english_morpheme_boundaries_better_than_vanilla_bpe() {
    // Verify lossless morpheme boundary splitter on Turkish agglutinative words
    let tr_parts = split_morpheme_boundaries("evlerimizden");
    assert_eq!(tr_parts.concat(), "evlerimizden");
    assert!(
        tr_parts.len() >= 3,
        "expected multi-morpheme Turkish split, got {tr_parts:?}"
    );

    // Build an agglutinative training set where standard BPE greedily merges across root+suffix
    let morph_corpus = [
        "evlerimizden evlerimizden evlerimizden evlerimizden evlerimizden",
        "evlerden evlerden evlerden kablolardan kablolardan kablolardan",
        "sistemlerimizden sistemlerimizden sistemlerden sistemlerden",
        "kesiyorum kesiyorum kesiyorum geliyorum geliyorum geliyorum",
        "understanding understanding understanding unbreakable unbreakable",
        "rebuilding rebuilding rebuilding carefully carefully carefully",
    ];

    let morph_tok = MorphBpeTokenizer::train(
        &morph_corpus,
        MorphBpeConfig {
            vocab_size: 400,
            min_frequency: 2,
            use_morph_constraints: true,
            ..MorphBpeConfig::default()
        },
    )
    .expect("morph bpe");

    let vanilla_tok = MorphBpeTokenizer::train(
        &morph_corpus,
        MorphBpeConfig {
            vocab_size: 400,
            min_frequency: 2,
            use_morph_constraints: false,
            ..MorphBpeConfig::default()
        },
    )
    .expect("vanilla bpe");

    let eval_set: &[(&str, &[&str])] = &[
        ("evlerimizden", &["ev", "ler", "imiz", "den"]),
        ("evlerden", &["ev", "ler", "den"]),
        ("kablolardan", &["kablo", "lar", "dan"]),
        ("sistemlerden", &["sistem", "ler", "den"]),
        ("kesiyorum", &["kes", "iyorum"]),
        ("unbreakable", &["un", "break", "able"]),
    ];

    let m_metrics = morph_tok.evaluate_morph_metrics(eval_set);
    let v_metrics = vanilla_tok.evaluate_morph_metrics(eval_set);
    eprintln!(
        "MorphBPE boundary_f1={:.3} fertility={:.2} | Vanilla BPE boundary_f1={:.3} fertility={:.2}",
        m_metrics.boundary_f1, m_metrics.fertility, v_metrics.boundary_f1, v_metrics.fertility
    );
    assert!(
        m_metrics.boundary_f1 > v_metrics.boundary_f1,
        "MorphBPE must preserve morpheme boundaries strictly better than unconstrained BPE: morph={:.3} vs vanilla={:.3}",
        m_metrics.boundary_f1,
        v_metrics.boundary_f1
    );
}

#[test]
fn tokenizer_json_blake3_persistence_and_tamper_rejection() {
    let tok = MorphBpeTokenizer::train(
        MULTILINGUAL_CORPUS,
        MorphBpeConfig {
            vocab_size: 420,
            min_frequency: 2,
            use_morph_constraints: true,
            ..MorphBpeConfig::default()
        },
    )
    .expect("train");

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tokenizer.json");
    tok.save_json(&path).expect("save json");

    let loaded = MorphBpeTokenizer::load_json(&path).expect("load json");
    let text = "Türkçe ve English çok dilli MorphBPE testi! 🚀";
    assert_eq!(tok.encode(text), loaded.encode(text));

    // Tamper with JSON file -> BLAKE3 check MUST fail
    let mut raw = std::fs::read_to_string(&path).expect("read");
    raw = raw.replacen("true", "false", 1);
    std::fs::write(&path, raw).expect("write tampered");
    assert!(MorphBpeTokenizer::load_json(&path).is_err());
}

#[test]
fn single_digit_numbers_isolates_digits_and_roundtrips_losslessly() {
    let math_corpus = [
        "345 + 789 = 1134 and 345 + 789 = 1134 and 345 + 789 = 1134",
        "Janet has 16 eggs and 16 eggs and 16 eggs minus 3 equals 13.",
        "Solve 3x + 4 = 19 -> 3x = 15 -> x = 5. #### 5",
        "2026 2026 2026 1000 1000 1000 999 999 999",
    ];
    let tok = MorphBpeTokenizer::train(
        &math_corpus,
        MorphBpeConfig {
            vocab_size: 420,
            min_frequency: 2,
            use_morph_constraints: true,
            single_digit_numbers: true,
        },
    )
    .expect("train single-digit morphbpe");
    assert!(tok.single_digit_numbers());

    // Every digit in "345 + 789 = 1134" must be its exact raw ASCII byte token (never merged!)
    let ids = tok.encode("345 + 789 = 1134");
    let pieces: Vec<String> = ids.iter().map(|&i| tok.decode(&[i]).unwrap()).collect();
    assert_eq!(
        pieces,
        vec!["3", "4", "5", " ", "+", " ", "7", "8", "9", " ", "=", " ", "1", "1", "3", "4"]
    );
    assert_eq!(tok.decode(&ids).unwrap(), "345 + 789 = 1134");

    // Algebra: "3x" and " 16" must NEVER fuse letters or spaces onto digits
    let alg = tok.encode("3x + 16");
    let alg_p: Vec<String> = alg.iter().map(|&i| tok.decode(&[i]).unwrap()).collect();
    assert_eq!(alg_p, vec!["3", "x", " ", "+", " ", "1", "6"]);

    // Persistence roundtrip preserves single_digit_numbers=true and BLAKE3 integrity
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tokenizer_sd.json");
    tok.save_json(&path).expect("save sd json");
    let loaded = MorphBpeTokenizer::load_json(&path).expect("load sd json");
    assert!(loaded.single_digit_numbers());
    assert_eq!(loaded.encode("345 + 789 = 1134"), ids);
}
