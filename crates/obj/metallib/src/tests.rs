extern crate std;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::*;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| std::format!("{x:02x}")).collect()
}

#[test]
fn sha256_known_answers() {
    assert_eq!(hex(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(
        hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    let million = vec![b'a'; 1_000_000];
    assert_eq!(hex(&sha256(&million)), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    // Every tail length around the 56-byte padding boundary.
    for n in 50..70 {
        let d: Vec<u8> = (0..n as u8).collect();
        assert_eq!(sha256(&d).len(), 32);
    }
}

#[test]
fn write_then_read_round_trips() {
    let bc1 = vec![0xDE, 0xC0, 0x17, 0x0B, 1, 2, 3, 4];
    let bc2 = vec![9u8; 40];
    let bytes = build_macos((13, 0), (2, 5), (3, 0), vec![(String::from("a"), bc1.clone()), (String::from("bb"), bc2.clone())]);
    assert_eq!(&bytes[..4], b"MTLB");
    assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), bytes.len() as u64);

    let lib = read(&bytes).unwrap();
    assert_eq!((lib.platform, lib.file_major, lib.file_minor, lib.target_os), (0x8001, 2, 7, 0x81));
    assert_eq!((lib.os_major, lib.os_minor), (13, 0));
    assert_eq!(lib.functions.len(), 2);
    assert_eq!(lib.functions[0].name, "a");
    assert_eq!(lib.functions[0].ty, FunctionType::Kernel as u8);
    assert_eq!(lib.functions[0].bitcode, bc1);
    assert_eq!(lib.functions[1].bitcode, bc2);
    let hash = lib.functions[1].tags.iter().find(|t| &t.name == b"HASH").unwrap();
    assert_eq!(hash.data, sha256(&bc2).to_vec());
    let vers = lib.functions[1].tags.iter().find(|t| &t.name == b"VERS").unwrap();
    assert_eq!(vers.data, vec![2, 0, 5, 0, 3, 0, 0, 0]);
    let names: Vec<&[u8; 4]> = lib.functions[0].tags.iter().map(|t| &t.name).collect();
    assert_eq!(names, vec![b"NAME", b"TYPE", b"HASH", b"MDSZ", b"OFFT", b"VERS"]);

    // Read and written unchanged: byte for byte the same.
    assert_eq!(write(&lib), bytes);
}

#[test]
fn file_versions_follow_the_os() {
    assert_eq!(file_version(13), (2, 7));
    assert_eq!(file_version(14), (2, 7));
    assert_eq!(file_version(15), (2, 8));
    assert_eq!(file_version(26), (2, 9));
}
