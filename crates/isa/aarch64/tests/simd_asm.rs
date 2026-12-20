//! Advanced SIMD / Crypto encodings from the textual assembler, checked against
//! the words Apple's `as` produces for the same lines.

use obsidian_isa_aarch64::asm::assemble;

const CASES: &[(&str, u32)] = &[
    ("ldr q0, [x1]", 0x3DC00020),
    ("ldr q17, [x0, #32]", 0x3DC00811),
    ("ldr q30, [x0, #224]", 0x3DC0381E),
    ("str q5, [x2, #16]", 0x3D800445),
    ("ldr q3, [x1], #16", 0x3CC10423),
    ("str q3, [x2], #16", 0x3C810443),
    ("ldr q4, [x1, #-16]", 0x3CDF0024),
    ("ldr q6, [x1, #32]!", 0x3CC20C26),
    ("aese v0.16b, v16.16b", 0x4E284A00),
    ("aesmc v0.16b, v0.16b", 0x4E286800),
    ("aesd v1.16b, v17.16b", 0x4E285A21),
    ("aesimc v1.16b, v1.16b", 0x4E287821),
    ("pmull v2.1q, v3.1d, v4.1d", 0x0EE4E062),
    ("pmull2 v5.1q, v6.2d, v7.2d", 0x4EE7E0C5),
    ("eor v0.16b, v1.16b, v2.16b", 0x6E221C20),
    ("and v3.16b, v4.16b, v5.16b", 0x4E251C83),
    ("orr v6.16b, v7.16b, v16.16b", 0x4EB01CE6),
    ("bic v1.16b, v2.16b, v3.16b", 0x4E631C41),
    ("ext v0.16b, v1.16b, v2.16b, #8", 0x6E024020),
    ("ext v3.16b, v3.16b, v3.16b, #4", 0x6E032063),
    ("rev64 v0.16b, v1.16b", 0x4E200820),
    ("rev32 v2.16b, v3.16b", 0x6E200862),
    ("rbit v4.16b, v5.16b", 0x6E6058A4),
    ("add v0.4s, v1.4s, v2.4s", 0x4EA28420),
    ("add v3.2d, v4.2d, v5.2d", 0x4EE58483),
    ("sub v3.2d, v4.2d, v5.2d", 0x6EE58483),
    ("shl v0.2d, v1.2d, #1", 0x4F415420),
    ("ushr v2.2d, v3.2d, #63", 0x6F410462),
    ("sshr v4.4s, v5.4s, #31", 0x4F2104A4),
    ("dup v0.2d, x1", 0x4E080C20),
    ("dup v1.4s, w2", 0x4E040C41),
    ("dup v2.2d, v3.d[1]", 0x4E180462),
    ("movi v0.16b, #0x87", 0x4F04E4E0),
    ("movi v1.16b, #0xe1", 0x4F07E421),
    ("movi v2.2d, #0", 0x6F00E402),
    ("mov v0.16b, v1.16b", 0x4EA11C20),
    ("mov v0.d[1], x3", 0x4E181C60),
    ("mov v1.s[3], w4", 0x4E1C1C81),
    ("mov x5, v2.d[0]", 0x4E083C45),
    ("mov x6, v2.d[1]", 0x4E183C46),
    ("umov w7, v3.s[2]", 0x0E143C67),
    ("mov v4.d[0], v5.d[1]", 0x6E0844A4),
    ("ins v4.d[1], v5.d[0]", 0x6E1804A4),
    // SHA-2, SHA-3 and d-register forms (checked against Apple's assembler).
    ("sha256h q0, q1, v2.4s", 0x5E024020),
    ("sha256h2 q3, q4, v5.4s", 0x5E055083),
    ("sha256su0 v6.4s, v7.4s", 0x5E2828E6),
    ("sha256su1 v8.4s, v9.4s, v10.4s", 0x5E0A6128),
    ("sha512h q11, q12, v13.2d", 0xCE6D818B),
    ("sha512h2 q14, q15, v16.2d", 0xCE7085EE),
    ("sha512su0 v17.2d, v18.2d", 0xCEC08251),
    ("sha512su1 v19.2d, v20.2d, v21.2d", 0xCE758A93),
    ("eor3 v22.16b, v23.16b, v24.16b, v25.16b", 0xCE1866F6),
    ("bcax v26.16b, v27.16b, v28.16b, v29.16b", 0xCE3C777A),
    ("rax1 v30.2d, v31.2d, v0.2d", 0xCE608FFE),
    ("xar v1.2d, v2.2d, v3.2d, #63", 0xCE83FC41),
    ("xar v4.2d, v5.2d, v6.2d, #1", 0xCE8604A4),
    ("ldr d7, [x0]", 0xFD400007),
    ("ldr d8, [x1, #192]", 0xFD406028),
    ("str d9, [x2, #8]", 0xFD000449),
    ("ldr d10, [x3], #8", 0xFC40846A),
    ("str d11, [x4], #-8", 0xFC1F848B),
    ("ldr d12, [x5, #-8]", 0xFC5F80AC),
    ("ldr q13, [x6], #16", 0x3CC104CD),
];

#[test]
fn simd_and_crypto_encodings_match_reference_assembler() {
    for &(text, want) in CASES {
        let out = assemble(text).unwrap_or_else(|e| panic!("`{text}` failed: {}", e.message));
        assert_eq!(out.bytes.len(), 4, "`{text}`");
        let got = u32::from_le_bytes(out.bytes[..4].try_into().unwrap());
        assert_eq!(got, want, "`{text}`: got {got:#010x}, want {want:#010x}");
    }
}

#[test]
fn scalar_forms_still_use_scalar_encoder() {
    // `eor`/`ldr`/`mov` with general registers must not be taken by the vector matcher.
    let out = assemble("eor x0, x1, x2\nldr x3, [x4, #8]\nmov x5, x6").unwrap();
    let words: Vec<u32> = out.bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(words, vec![0xCA020020, 0xF9400483, 0xAA0603E5]);
}
